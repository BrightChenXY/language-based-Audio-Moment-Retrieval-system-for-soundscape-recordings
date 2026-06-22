"""Build a non-destructive LLM-only query ablation for Vogelinsel.

This variant is paired with ``vogelinsel-corrected-v1-plain``. It preserves
the plain audio records, qid/vid identity, corrected windows, split, and
evaluation queries. The only active training-data change is replacing every
OriginalPrompt query with its matching LLMExpandedName query.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping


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


def _build_records(
    plain_by_split: Mapping[str, list[dict]],
    llm_by_split: Mapping[str, list[dict]],
) -> tuple[dict[str, list[dict]], dict]:
    llm_train_by_qid = {record["qid"]: record for record in llm_by_split["train"]}
    output_by_split = {}
    split_stats = {}

    for split_name in SPLIT_NAMES:
        output_records = []
        changed_queries = 0
        for plain_record in plain_by_split[split_name]:
            record = copy.deepcopy(plain_record)
            if split_name == "train":
                llm_record = llm_train_by_qid.get(record["qid"])
                if llm_record is None:
                    raise KeyError(f"Missing LLM query for qid={record['qid']}")
                if any(
                    record.get(field) != llm_record.get(field)
                    for field in ("vid", "duration", "relevant_windows")
                ):
                    raise AssertionError(
                        f"Plain/LLM core mismatch for qid={record['qid']}"
                    )
                previous_query = record["query"]
                record["query"] = llm_record["query"]
                changed_queries += record["query"] != previous_query
                record.setdefault("meta", {})["query_source"] = "LLMExpandedName"

            record.setdefault("meta", {}).update(
                {
                    "llm_only_ablation_version": "v1",
                    "llm_only_query_policy": "train_all_llmexp_eval_original_name",
                    "query_split_policy": "train_all_llmexp_eval_original",
                }
            )
            output_records.append(record)

        output_by_split[split_name] = output_records
        split_stats[split_name] = {
            "source_samples": len(plain_by_split[split_name]),
            "output_samples": len(output_records),
            "changed_active_queries": changed_queries,
            "multi_window_samples": sum(
                len(record.get("relevant_windows", [])) > 1
                for record in output_records
            ),
        }

    return output_by_split, split_stats


def _validate(
    output_by_split: Mapping[str, list[dict]],
    plain_by_split: Mapping[str, list[dict]],
    llm_by_split: Mapping[str, list[dict]],
    audio_feature_dir: Path,
    text_feature_dir: Path,
) -> dict:
    llm_train_by_qid = {record["qid"]: record for record in llm_by_split["train"]}
    all_records = [record for records in output_by_split.values() for record in records]

    for split_name in SPLIT_NAMES:
        plain_by_qid = {
            record["qid"]: record for record in plain_by_split[split_name]
        }
        records = output_by_split[split_name]
        if set(plain_by_qid) != {record["qid"] for record in records}:
            raise AssertionError(f"LLM-only identity changed in {split_name}.")
        for record in records:
            plain = plain_by_qid[record["qid"]]
            for field in ("qid", "vid", "duration", "relevant_windows"):
                if record.get(field) != plain.get(field):
                    raise AssertionError(
                        f"Unexpected LLM-only {field} change at qid={record['qid']}"
                    )
            if split_name == "train":
                if record["query"] != llm_train_by_qid[record["qid"]]["query"]:
                    raise AssertionError(f"Wrong LLM-only query at qid={record['qid']}")
                if record["query"] == plain["query"]:
                    raise AssertionError(
                        f"LLM-only query did not change at qid={record['qid']}"
                    )
            elif record["query"] != plain["query"]:
                raise AssertionError(
                    f"LLM-only evaluation query changed at qid={record['qid']}"
                )

    qids = [record["qid"] for record in all_records]
    vids = [record["vid"] for record in all_records]
    if len(qids) != len(set(qids)) or len(vids) != len(set(vids)):
        raise AssertionError("LLM-only qid/vid identity is not unique across splits.")

    expected_audio = {f"{record['vid']}.npz" for record in all_records}
    expected_text = {f"qid{record['qid']}.npz" for record in all_records}
    actual_audio = {path.name for path in audio_feature_dir.glob("*.npz")}
    actual_text = {path.name for path in text_feature_dir.glob("*.npz")}
    missing_audio = sorted(expected_audio - actual_audio)
    missing_text = sorted(expected_text - actual_text)
    if missing_audio:
        raise AssertionError(f"Missing LLM-only audio features: {missing_audio[:10]}")
    if missing_text:
        raise AssertionError(f"Missing LLM-only text features: {missing_text[:10]}")

    return {
        "output_samples": len(all_records),
        "train_samples": len(output_by_split["train"]),
        "val_samples": len(output_by_split["val"]),
        "test_samples": len(output_by_split["test"]),
        "train_llm_query_samples": len(output_by_split["train"]),
        "required_audio_features": len(expected_audio),
        "missing_audio_features": 0,
        "required_text_features": len(expected_text),
        "missing_text_features": 0,
    }


def build_llm_only_variant(
    opencodes_root: str | Path,
    plain_variant: str = "vogelinsel-corrected-v1-plain",
    llm_variant: str = "vogelinsel-corrected-v1-llmexp",
    output_variant: str = "vogelinsel-corrected-v1-llmonly",
    audio_feature_variant: str = "vogelinsel-aug-normLglb",
    text_feature_variant: str = "vogelinsel-aug-llmexp",
) -> dict:
    opencodes_root = Path(opencodes_root).resolve()
    lighthouse_dir = opencodes_root / "lighthouse"
    variants_dir = lighthouse_dir / "data" / "vogelinsel" / "variants"
    feature_variants_dir = lighthouse_dir / "features" / "vogelinsel" / "variants"
    plain_dir = variants_dir / plain_variant
    llm_dir = variants_dir / llm_variant
    output_dir = variants_dir / output_variant
    audio_feature_dir = feature_variants_dir / audio_feature_variant / "clap"
    text_feature_dir = feature_variants_dir / text_feature_variant / "clap_text"
    manifest_path = output_dir / "llm_only_manifest.json"

    plain_paths = {
        split_name: plain_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    llm_paths = {
        split_name: llm_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    output_paths = {
        split_name: output_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    missing_sources = [
        str(path)
        for path in [*plain_paths.values(), *llm_paths.values()]
        if not path.exists()
    ]
    if missing_sources:
        raise FileNotFoundError(f"Missing LLM-only source releases: {missing_sources}")

    plain_by_split = {
        split_name: _load_jsonl(path) for split_name, path in plain_paths.items()
    }
    llm_by_split = {
        split_name: _load_jsonl(path) for split_name, path in llm_paths.items()
    }
    expected_by_split, split_stats = _build_records(plain_by_split, llm_by_split)

    existing_outputs = [path for path in output_paths.values() if path.exists()]
    if existing_outputs:
        if len(existing_outputs) != len(output_paths):
            raise RuntimeError(f"Partial LLM-only snapshot exists in {output_dir}.")
        output_by_split = {
            split_name: _load_jsonl(path) for split_name, path in output_paths.items()
        }
        for split_name in SPLIT_NAMES:
            if output_by_split[split_name] != expected_by_split[split_name]:
                raise RuntimeError(
                    f"Existing immutable LLM-only {split_name} snapshot differs from the builder."
                )
        print(f"Keeping fixed LLM-only snapshot: {output_dir}")
    else:
        output_by_split = expected_by_split
        output_dir.mkdir(parents=True, exist_ok=False)
        for split_name, records in output_by_split.items():
            _write_jsonl(output_paths[split_name], records)

    validation = _validate(
        output_by_split,
        plain_by_split,
        llm_by_split,
        audio_feature_dir,
        text_feature_dir,
    )
    manifest = {
        "summary": {
            "llm_only_ablation_version": "v1",
            "plain_source_variant": plain_variant,
            "llm_source_variant": llm_variant,
            "output_variant": output_variant,
            "audio_feature_variant": audio_feature_variant,
            "text_feature_variant": text_feature_variant,
            "split_stats": split_stats,
            **validation,
        },
        "policies": {
            "train_audio_split_windows": "preserve_plain_baseline_exactly",
            "train_query": "replace_all_original_prompts_with_matching_llm_expansion",
            "eval": "preserve_plain_baseline_active_fields",
            "multi_window_saliency": "disabled_baseline_behavior",
            "random_augmentation": "disabled_baseline_behavior",
            "snapshot": "immutable_output_variant",
        },
        "source_release_sha256": {
            "plain": {
                split_name: _sha256(path) for split_name, path in plain_paths.items()
            },
            "llm": {
                split_name: _sha256(path) for split_name, path in llm_paths.items()
            },
        },
        "output_release_sha256": {
            split_name: _sha256(path) for split_name, path in output_paths.items()
        },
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
    parser.add_argument("--plain-variant", default="vogelinsel-corrected-v1-plain")
    parser.add_argument("--llm-variant", default="vogelinsel-corrected-v1-llmexp")
    parser.add_argument("--output-variant", default="vogelinsel-corrected-v1-llmonly")
    parser.add_argument("--audio-feature-variant", default="vogelinsel-aug-normLglb")
    parser.add_argument("--text-feature-variant", default="vogelinsel-aug-llmexp")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_llm_only_variant(
        opencodes_root=args.opencodes_root,
        plain_variant=args.plain_variant,
        llm_variant=args.llm_variant,
        output_variant=args.output_variant,
        audio_feature_variant=args.audio_feature_variant,
        text_feature_variant=args.text_feature_variant,
    )
