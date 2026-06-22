"""Build a non-destructive plain baseline from the corrected Vogelinsel release.

The plain baseline deliberately keeps the corrected recording split and
multi-window ground truth, while removing training-time offline audio copies
and LLM-expanded training queries. Validation/test queries stay identical to
the corrected release so experiments share one evaluation protocol.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Mapping


AUGMENTED_AUDIO_PREFIXES = ("pitch_up__", "pitch_down__", "snr15__")
SPLIT_NAMES = ("train", "val", "test")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_audio(record: Mapping) -> str:
    return str(record.get("meta", {}).get("source_audio") or record.get("vid", ""))


def _is_augmented(record: Mapping) -> bool:
    name = Path(_source_audio(record)).name
    return name.startswith(AUGMENTED_AUDIO_PREFIXES)


def _plain_training_query(record: Mapping) -> str:
    meta = record.get("meta", {})
    query = str(
        meta.get("original_query")
        or meta.get("base_query")
        or record.get("query", "")
    ).strip()
    if not query:
        raise ValueError(f"Empty original query for qid={record.get('qid')}")
    return query


def _build_split(records: list[dict], split_name: str) -> tuple[list[dict], dict]:
    output_records = []
    removed_augmented = 0
    changed_queries = 0

    for source_record in records:
        if _is_augmented(source_record):
            removed_augmented += 1
            continue

        record = copy.deepcopy(source_record)
        original_active_query = str(record.get("query", ""))
        if split_name == "train":
            record["query"] = _plain_training_query(record)
            if record["query"] != original_active_query:
                changed_queries += 1

        meta = record.setdefault("meta", {})
        meta.update(
            {
                "split": split_name,
                "plain_baseline_version": "v1",
                "plain_baseline_source_variant": "vogelinsel-corrected-v1-llmexp",
                "plain_baseline_audio_policy": "original_audio_only_all_splits",
                "plain_baseline_query_policy": "train_original_prompt_eval_original_name",
                "query_split_policy": "train_original_prompt_eval_original",
            }
        )
        if split_name == "train":
            meta["query_source"] = "OriginalPrompt"

        output_records.append(record)

    return output_records, {
        "source_samples": len(records),
        "output_samples": len(output_records),
        "removed_augmented_samples": removed_augmented,
        "changed_active_queries": changed_queries,
        "multi_window_samples": sum(
            len(record.get("relevant_windows", [])) > 1 for record in output_records
        ),
    }


def _valid_npz(path: Path, required_key: str) -> bool:
    try:
        import numpy as np

        with np.load(path) as data:
            return required_key in data.files and data[required_key].size > 0
    except Exception:
        return False


def _extract_text_features(
    records: list[dict],
    output_dir: Path,
    batch_size: int,
) -> dict:
    """Extract resumable MS-CLAP token features for the active plain queries."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import numpy as np
    import torch
    from msclap import CLAP

    output_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        record
        for record in records
        if not _valid_npz(output_dir / f"qid{record['qid']}.npz", "last_hidden_state")
    ]
    if not pending:
        return {"computed": 0, "skipped": len(records), "failed": 0}

    use_cuda = torch.cuda.is_available()
    wrapper = CLAP(use_cuda=use_cuda, version="2023")
    text_encoder = wrapper.clap.caption_encoder
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        text_encoder = text_encoder.cuda()
    text_encoder.eval()

    computed = 0
    for offset in range(0, len(pending), batch_size):
        batch_records = pending[offset : offset + batch_size]
        texts = [str(record["query"]).strip() for record in batch_records]
        if "gpt" in wrapper.args.text_model:
            texts = [text + " <|endoftext|>" for text in texts]

        tokenized = wrapper.tokenizer.batch_encode_plus(
            texts,
            add_special_tokens=True,
            max_length=wrapper.args.text_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        model_inputs = {
            key: tokenized[key].to(device)
            for key in wrapper.token_keys
        }
        with torch.no_grad():
            hidden_states = text_encoder.base(**model_inputs)[0]
        token_counts = model_inputs["attention_mask"].sum(dim=-1).tolist()

        for index, record in enumerate(batch_records):
            feature = hidden_states[index, : int(token_counts[index])].detach().cpu().numpy()
            feature_path = output_dir / f"qid{record['qid']}.npz"
            temporary_path = feature_path.with_suffix(".npz.tmp")
            with temporary_path.open("wb") as handle:
                np.savez(handle, last_hidden_state=feature)
            temporary_path.replace(feature_path)
            computed += 1

        print(f"Extracted plain CLAP text features: {computed}/{len(pending)}")

    return {
        "computed": computed,
        "skipped": len(records) - len(pending),
        "failed": 0,
    }


def _validate(
    records_by_split: Mapping[str, list[dict]],
    source_by_split: Mapping[str, list[dict]],
    audio_feature_dir: Path,
    text_feature_dir: Path,
) -> dict:
    all_records = [record for records in records_by_split.values() for record in records]
    if any(_is_augmented(record) for record in all_records):
        raise AssertionError("Plain baseline contains augmented audio records.")

    qids = [record["qid"] for record in all_records]
    vids = [record["vid"] for record in all_records]
    if len(qids) != len(set(qids)):
        raise AssertionError("Plain baseline contains duplicate qids across splits.")
    if len(vids) != len(set(vids)):
        raise AssertionError("Plain baseline contains duplicate vids across splits.")

    for split_name, records in records_by_split.items():
        source_originals = {
            record["qid"]: record
            for record in source_by_split[split_name]
            if not _is_augmented(record)
        }
        if set(source_originals) != {record["qid"] for record in records}:
            raise AssertionError(f"Original-record identity changed in {split_name}.")
        for record in records:
            source = source_originals[record["qid"]]
            for field in ("qid", "vid", "duration", "relevant_windows"):
                if record.get(field) != source.get(field):
                    raise AssertionError(
                        f"Unexpected {field} change in {split_name}, qid={record['qid']}"
                    )
            if split_name == "train":
                if record["query"] != _plain_training_query(source):
                    raise AssertionError(f"Train query is not original for qid={record['qid']}")
            elif record["query"] != source["query"]:
                raise AssertionError(f"Evaluation query changed for qid={record['qid']}")

    expected_audio = {f"{record['vid']}.npz" for record in all_records}
    expected_text = {f"qid{record['qid']}.npz" for record in all_records}
    actual_audio = {path.name for path in audio_feature_dir.glob("*.npz")}
    actual_text = {
        path.name
        for path in text_feature_dir.glob("*.npz")
        if _valid_npz(path, "last_hidden_state")
    }
    missing_audio = sorted(expected_audio - actual_audio)
    missing_text = sorted(expected_text - actual_text)
    if missing_audio:
        raise AssertionError(f"Missing plain-baseline audio features: {missing_audio[:10]}")

    recording_ids = {
        split_name: {Path(_source_audio(record)).name for record in records}
        for split_name, records in records_by_split.items()
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = recording_ids[left] & recording_ids[right]
        if overlap:
            raise AssertionError(f"Recording leakage between {left}/{right}: {sorted(overlap)}")

    return {
        "output_samples": len(all_records),
        "recordings_by_split": {
            split_name: len(recording_ids[split_name]) for split_name in SPLIT_NAMES
        },
        "max_relevant_windows": max(
            (len(record.get("relevant_windows", [])) for record in all_records),
            default=0,
        ),
        "required_audio_features": len(expected_audio),
        "missing_audio_features": 0,
        "required_text_features": len(expected_text),
        "missing_text_features": len(missing_text),
        "missing_text_feature_examples": missing_text[:10],
    }


def build_plain_baseline(
    opencodes_root: str | Path,
    source_variant: str = "vogelinsel-corrected-v1-llmexp",
    output_variant: str = "vogelinsel-corrected-v1-plain",
    audio_feature_variant: str = "vogelinsel-aug-normLglb",
    extract_text_features: bool = False,
    text_batch_size: int = 64,
    overwrite: bool = False,
) -> dict:
    opencodes_root = Path(opencodes_root).resolve()
    lighthouse_dir = opencodes_root / "lighthouse"
    variants_dir = lighthouse_dir / "data" / "vogelinsel" / "variants"
    feature_variants_dir = lighthouse_dir / "features" / "vogelinsel" / "variants"
    source_dir = variants_dir / source_variant
    output_dir = variants_dir / output_variant
    text_feature_dir = feature_variants_dir / output_variant / "clap_text"
    audio_feature_dir = feature_variants_dir / audio_feature_variant / "clap"
    manifest_path = output_dir / "plain_baseline_manifest.json"

    source_paths = {
        split_name: source_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    output_paths = {
        split_name: output_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    missing_sources = [str(path) for path in source_paths.values() if not path.exists()]
    if missing_sources:
        raise FileNotFoundError(f"Missing corrected source releases: {missing_sources}")

    source_by_split = {
        split_name: _load_jsonl(path) for split_name, path in source_paths.items()
    }

    existing_outputs = [path for path in output_paths.values() if path.exists()]
    if existing_outputs and not overwrite:
        if len(existing_outputs) != len(output_paths):
            raise RuntimeError(
                f"Partial plain baseline exists in {output_dir}; refusing to modify it."
            )
        records_by_split = {
            split_name: _load_jsonl(path) for split_name, path in output_paths.items()
        }
        split_stats = {}
        for split_name in SPLIT_NAMES:
            source_originals = {
                source["qid"]: source
                for source in source_by_split[split_name]
                if not _is_augmented(source)
            }
            split_stats[split_name] = {
                "source_samples": len(source_by_split[split_name]),
                "output_samples": len(records_by_split[split_name]),
                "removed_augmented_samples": sum(
                    _is_augmented(record) for record in source_by_split[split_name]
                ),
                "changed_active_queries": sum(
                    record["query"] != source_originals[record["qid"]]["query"]
                    for record in records_by_split[split_name]
                ),
                "multi_window_samples": sum(
                    len(record.get("relevant_windows", [])) > 1
                    for record in records_by_split[split_name]
                ),
            }
        print(f"Keeping fixed plain baseline snapshot: {output_dir}")
    else:
        if existing_outputs and overwrite:
            raise RuntimeError(
                "This builder intentionally does not overwrite an existing baseline. "
                "Choose a new output variant name instead."
            )
        records_by_split = {}
        split_stats = {}
        for split_name in SPLIT_NAMES:
            records_by_split[split_name], split_stats[split_name] = _build_split(
                source_by_split[split_name], split_name
            )
        output_dir.mkdir(parents=True, exist_ok=False)
        for split_name, records in records_by_split.items():
            _write_jsonl(output_paths[split_name], records)

    all_records = [record for records in records_by_split.values() for record in records]
    extraction_stats = None
    if manifest_path.exists():
        try:
            extraction_stats = json.loads(
                manifest_path.read_text(encoding="utf-8")
            ).get("text_extraction")
        except (OSError, json.JSONDecodeError):
            extraction_stats = None
    if extract_text_features:
        extraction_stats = _extract_text_features(
            all_records,
            text_feature_dir,
            batch_size=text_batch_size,
        )

    validation = _validate(
        records_by_split,
        source_by_split,
        audio_feature_dir,
        text_feature_dir,
    )
    manifest = {
        "summary": {
            "plain_baseline_version": "v1",
            "source_variant": source_variant,
            "output_variant": output_variant,
            "audio_feature_variant": audio_feature_variant,
            "text_feature_variant": output_variant,
            "split_stats": split_stats,
            **validation,
        },
        "policies": {
            "split": "preserve_corrected_recording_level_split",
            "audio": "original_audio_only_all_splits",
            "train_query": "original_clap_prompt_from_meta_original_query",
            "eval_query": "preserve_corrected_original_name_query",
            "ground_truth": "preserve_corrected_multi_window_ground_truth",
            "snapshot": "never_overwrite_existing_output_variant",
        },
        "source_release_sha256": {
            split_name: _sha256(path) for split_name, path in source_paths.items()
        },
        "output_release_sha256": {
            split_name: _sha256(path) for split_name, path in output_paths.items()
        },
        "text_extraction": extraction_stats,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False))
    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opencodes-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--source-variant", default="vogelinsel-corrected-v1-llmexp"
    )
    parser.add_argument("--output-variant", default="vogelinsel-corrected-v1-plain")
    parser.add_argument("--audio-feature-variant", default="vogelinsel-aug-normLglb")
    parser.add_argument("--extract-text-features", action="store_true")
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_plain_baseline(
        opencodes_root=args.opencodes_root,
        source_variant=args.source_variant,
        output_variant=args.output_variant,
        audio_feature_variant=args.audio_feature_variant,
        extract_text_features=args.extract_text_features,
        text_batch_size=args.text_batch_size,
        overwrite=args.overwrite,
    )
