"""Build the non-destructive E2 Original/LLM query-mix Vogelinsel variant.

E2 keeps the plain baseline audio, recording split, qid/vid identity, and
corrected multi-window labels. Its only data change is a deterministic 50/50
mix of original CLAP prompts and LLM-expanded queries in the training split.
Validation/test queries remain byte-for-byte identical to the plain baseline.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

from build_vogelinsel_plain_baseline import _extract_text_features, _valid_npz


SPLIT_NAMES = ("train", "val", "test")
DEFAULT_MIX_SEED = "vogelinsel-corrected-querymix-v1"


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


def _assignment_rank(qid, mix_seed: str) -> bytes:
    return hashlib.sha256(f"{mix_seed}\t{qid}".encode("utf-8")).digest()


def _select_llm_qids(records: Iterable[Mapping], mix_seed: str) -> set:
    qids = [record["qid"] for record in records]
    llm_count = len(qids) // 2
    ranked_qids = sorted(qids, key=lambda qid: (_assignment_rank(qid, mix_seed), str(qid)))
    return set(ranked_qids[:llm_count])


def _build_records(
    plain_by_split: Mapping[str, list[dict]],
    llm_by_split: Mapping[str, list[dict]],
    mix_seed: str,
) -> tuple[dict[str, list[dict]], set, dict]:
    llm_train_by_qid = {record["qid"]: record for record in llm_by_split["train"]}
    llm_qids = _select_llm_qids(plain_by_split["train"], mix_seed)
    output_by_split = {}
    split_stats = {}

    for split_name in SPLIT_NAMES:
        output_records = []
        for source_record in plain_by_split[split_name]:
            record = copy.deepcopy(source_record)
            meta = record.setdefault("meta", {})
            if split_name == "train" and record["qid"] in llm_qids:
                llm_record = llm_train_by_qid.get(record["qid"])
                if llm_record is None:
                    raise KeyError(f"Missing LLM source query for qid={record['qid']}")
                record["query"] = llm_record["query"]
                query_assignment = "llm_expanded"
                meta["query_source"] = "LLMExpandedName"
            elif split_name == "train":
                query_assignment = "original_prompt"
                meta["query_source"] = "OriginalPrompt"
            else:
                query_assignment = "evaluation_original_name"

            meta.update(
                {
                    "query_mix_version": "v1",
                    "query_mix_seed": mix_seed,
                    "query_mix_assignment": query_assignment,
                    "query_split_policy": "train_half_original_prompt_half_llmexp_eval_original",
                }
            )
            output_records.append(record)

        assignments = Counter(
            record.get("meta", {}).get("query_mix_assignment")
            for record in output_records
        )
        output_by_split[split_name] = output_records
        split_stats[split_name] = {
            "source_samples": len(plain_by_split[split_name]),
            "output_samples": len(output_records),
            "query_assignments": dict(sorted(assignments.items())),
            "multi_window_samples": sum(
                len(record.get("relevant_windows", [])) > 1
                for record in output_records
            ),
        }

    return output_by_split, llm_qids, split_stats


def _validate(
    output_by_split: Mapping[str, list[dict]],
    plain_by_split: Mapping[str, list[dict]],
    llm_by_split: Mapping[str, list[dict]],
    expected_llm_qids: set,
    audio_feature_dir: Path,
    text_feature_dir: Path,
) -> dict:
    llm_train_by_qid = {record["qid"]: record for record in llm_by_split["train"]}
    all_records = [record for records in output_by_split.values() for record in records]
    qids = [record["qid"] for record in all_records]
    vids = [record["vid"] for record in all_records]
    if len(qids) != len(set(qids)):
        raise AssertionError("E2 contains duplicate qids across splits.")
    if len(vids) != len(set(vids)):
        raise AssertionError("E2 contains duplicate vids across splits.")

    for split_name in SPLIT_NAMES:
        source_by_qid = {
            record["qid"]: record for record in plain_by_split[split_name]
        }
        records = output_by_split[split_name]
        if set(source_by_qid) != {record["qid"] for record in records}:
            raise AssertionError(f"E2 identity changed in {split_name}.")
        for record in records:
            source = source_by_qid[record["qid"]]
            for field in ("qid", "vid", "duration", "relevant_windows"):
                if record.get(field) != source.get(field):
                    raise AssertionError(
                        f"Unexpected E2 {field} change in {split_name}, qid={record['qid']}"
                    )
            if split_name != "train":
                if record["query"] != source["query"]:
                    raise AssertionError(f"E2 evaluation query changed at qid={record['qid']}")
            elif record["qid"] in expected_llm_qids:
                if record["query"] != llm_train_by_qid[record["qid"]]["query"]:
                    raise AssertionError(f"Wrong E2 LLM query at qid={record['qid']}")
            elif record["query"] != source["query"]:
                raise AssertionError(f"Wrong E2 original query at qid={record['qid']}")

    active_llm_qids = {
        record["qid"]
        for record in output_by_split["train"]
        if record.get("meta", {}).get("query_mix_assignment") == "llm_expanded"
    }
    if active_llm_qids != expected_llm_qids:
        raise AssertionError("E2 deterministic query assignment changed.")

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
        raise AssertionError(f"Missing E2 audio features: {missing_audio[:10]}")

    assignment_digest = hashlib.sha256()
    for qid in sorted(expected_llm_qids, key=str):
        assignment_digest.update(f"{qid}\n".encode("utf-8"))

    return {
        "output_samples": len(all_records),
        "train_original_query_samples": len(output_by_split["train"]) - len(expected_llm_qids),
        "train_llm_query_samples": len(expected_llm_qids),
        "llm_assignment_sha256": assignment_digest.hexdigest(),
        "required_audio_features": len(expected_audio),
        "missing_audio_features": 0,
        "required_text_features": len(expected_text),
        "missing_text_features": len(missing_text),
        "missing_text_feature_examples": missing_text[:10],
    }


def build_query_mix(
    opencodes_root: str | Path,
    plain_variant: str = "vogelinsel-corrected-v1-plain",
    llm_variant: str = "vogelinsel-corrected-v1-llmexp",
    output_variant: str = "vogelinsel-corrected-v1-querymix",
    audio_feature_variant: str = "vogelinsel-aug-normLglb",
    mix_seed: str = DEFAULT_MIX_SEED,
    extract_text_features: bool = False,
    text_batch_size: int = 64,
) -> dict:
    opencodes_root = Path(opencodes_root).resolve()
    lighthouse_dir = opencodes_root / "lighthouse"
    variants_dir = lighthouse_dir / "data" / "vogelinsel" / "variants"
    feature_variants_dir = lighthouse_dir / "features" / "vogelinsel" / "variants"
    plain_dir = variants_dir / plain_variant
    llm_dir = variants_dir / llm_variant
    output_dir = variants_dir / output_variant
    audio_feature_dir = feature_variants_dir / audio_feature_variant / "clap"
    text_feature_dir = feature_variants_dir / output_variant / "clap_text"
    manifest_path = output_dir / "query_mix_manifest.json"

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
        raise FileNotFoundError(f"Missing E2 source releases: {missing_sources}")

    plain_by_split = {
        split_name: _load_jsonl(path) for split_name, path in plain_paths.items()
    }
    llm_by_split = {
        split_name: _load_jsonl(path) for split_name, path in llm_paths.items()
    }
    expected_by_split, expected_llm_qids, split_stats = _build_records(
        plain_by_split,
        llm_by_split,
        mix_seed,
    )

    existing_outputs = [path for path in output_paths.values() if path.exists()]
    if existing_outputs:
        if len(existing_outputs) != len(output_paths):
            raise RuntimeError(f"Partial E2 snapshot exists in {output_dir}.")
        output_by_split = {
            split_name: _load_jsonl(path) for split_name, path in output_paths.items()
        }
        for split_name in SPLIT_NAMES:
            if output_by_split[split_name] != expected_by_split[split_name]:
                raise RuntimeError(
                    f"Existing immutable E2 {split_name} snapshot does not match "
                    "the deterministic builder. Choose a new output variant name."
                )
        print(f"Keeping fixed E2 query-mix snapshot: {output_dir}")
    else:
        output_by_split = expected_by_split
        output_dir.mkdir(parents=True, exist_ok=False)
        for split_name, records in output_by_split.items():
            _write_jsonl(output_paths[split_name], records)

    all_records = [record for records in output_by_split.values() for record in records]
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
        output_by_split,
        plain_by_split,
        llm_by_split,
        expected_llm_qids,
        audio_feature_dir,
        text_feature_dir,
    )
    manifest = {
        "summary": {
            "query_mix_version": "v1",
            "plain_source_variant": plain_variant,
            "llm_source_variant": llm_variant,
            "output_variant": output_variant,
            "audio_feature_variant": audio_feature_variant,
            "text_feature_variant": output_variant,
            "mix_seed": mix_seed,
            "split_stats": split_stats,
            **validation,
        },
        "policies": {
            "split_audio_windows": "preserve_plain_baseline_exactly",
            "train_query": "deterministic_exact_half_original_prompt_half_llm_expanded",
            "eval_query": "preserve_plain_baseline_exactly",
            "multi_window_saliency": "disabled_baseline_behavior",
            "snapshot": "immutable_deterministic_output",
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
    parser.add_argument("--plain-variant", default="vogelinsel-corrected-v1-plain")
    parser.add_argument("--llm-variant", default="vogelinsel-corrected-v1-llmexp")
    parser.add_argument("--output-variant", default="vogelinsel-corrected-v1-querymix")
    parser.add_argument("--audio-feature-variant", default="vogelinsel-aug-normLglb")
    parser.add_argument("--mix-seed", default=DEFAULT_MIX_SEED)
    parser.add_argument("--extract-text-features", action="store_true")
    parser.add_argument("--text-batch-size", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_query_mix(
        opencodes_root=args.opencodes_root,
        plain_variant=args.plain_variant,
        llm_variant=args.llm_variant,
        output_variant=args.output_variant,
        audio_feature_variant=args.audio_feature_variant,
        mix_seed=args.mix_seed,
        extract_text_features=args.extract_text_features,
        text_batch_size=args.text_batch_size,
    )
