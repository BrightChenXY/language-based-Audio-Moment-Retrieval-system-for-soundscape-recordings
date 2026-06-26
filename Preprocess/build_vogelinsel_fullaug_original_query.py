"""Build full offline-audio augmentation with original training queries.

This ablation isolates the source of the high corrected LLMexp+fullaug score:
it keeps the corrected multi-window labels and the full 4x offline audio
augmentation pool, but replaces every training query with the original CLAP
prompt. Evaluation stays on the corrected original-audio/original-name protocol.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping

from build_vogelinsel_plain_baseline import _valid_npz


AUGMENTED_AUDIO_PREFIXES = ("pitch_up__", "pitch_down__", "snr15__")
EXPECTED_VARIANTS = {"original", "pitch_up", "pitch_down", "snr15"}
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


def _strip_augmentation_prefix(name: str) -> str:
    name = Path(str(name)).name
    for prefix in AUGMENTED_AUDIO_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _augmentation_variant(record: Mapping) -> str:
    name = Path(_source_audio(record)).name
    for prefix in AUGMENTED_AUDIO_PREFIXES:
        if name.startswith(prefix):
            return prefix[:-2]
    return "original"


def _chunk_index(record: Mapping) -> int:
    match = re.search(r"__c(\d+)__", str(record.get("vid", "")))
    if match is None:
        raise ValueError(f"Cannot derive chunk index from vid={record.get('vid')}")
    return int(match.group(1))


def _group_key(record: Mapping) -> tuple:
    meta = record.get("meta", {})
    return (
        _strip_augmentation_prefix(_source_audio(record)),
        str(meta.get("source_marker_id", "")),
        round(float(meta["source_event_start"]), 3),
        round(float(meta["source_event_end"]), 3),
        _chunk_index(record),
        str(meta.get("canonical_event_label") or meta.get("original_query") or ""),
    )


def _group_id(key: tuple) -> str:
    serialized = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:24]


def _build_train_pool(corrected_train: list[dict]) -> tuple[list[dict], dict, dict]:
    grouped = defaultdict(list)
    for record in corrected_train:
        grouped[_group_key(record)].append(record)

    variant_counts = Counter()
    original_qid_by_group = {}
    output_records = []
    for key in sorted(grouped, key=lambda value: json.dumps(value, ensure_ascii=False)):
        records = grouped[key]
        variants = {_augmentation_variant(record) for record in records}
        if len(records) != 4 or variants != EXPECTED_VARIANTS:
            raise AssertionError(
                f"Incomplete fullaug-originalquery group {key}: "
                f"count={len(records)}, variants={sorted(variants)}"
            )
        group_id = _group_id(key)
        original_record = next(
            record for record in records if _augmentation_variant(record) == "original"
        )
        original_query = str(
            original_record.get("meta", {}).get("original_query")
            or original_record.get("meta", {}).get("base_query")
            or ""
        ).strip()
        if not original_query:
            raise ValueError(f"Empty original query in group {group_id}")
        original_qid_by_group[group_id] = original_record["qid"]

        for source_record in sorted(records, key=lambda record: str(record["qid"])):
            record = copy.deepcopy(source_record)
            variant = _augmentation_variant(record)
            record["query"] = original_query
            meta = record.setdefault("meta", {})
            meta.update(
                {
                    "query_source": "OriginalPrompt",
                    "query_split_policy": "train_original_prompt_eval_original",
                    "fullaug_originalquery_version": "v1",
                    "augmentation_group_id": group_id,
                    "augmentation_variant": variant,
                    "augmentation_sampling_policy": "use_all_offline_variants_each_epoch",
                }
            )
            output_records.append(record)
            variant_counts[variant] += 1

    return output_records, original_qid_by_group, dict(sorted(variant_counts.items()))


def _build_eval_records(records: list[dict]) -> list[dict]:
    output = []
    for source_record in records:
        record = copy.deepcopy(source_record)
        record.setdefault("meta", {}).update(
            {
                "fullaug_originalquery_version": "v1",
                "augmentation_sampling_policy": "original_audio_only_evaluation",
            }
        )
        output.append(record)
    return output


def _materialize_text_features(
    output_by_split: Mapping[str, list[dict]],
    original_qid_by_group: Mapping[str, int],
    plain_text_dir: Path,
    output_text_dir: Path,
) -> dict:
    output_text_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped = 0
    mappings = []
    for record in output_by_split["train"]:
        group_id = record["meta"]["augmentation_group_id"]
        mappings.append((record["qid"], original_qid_by_group[group_id]))
    for split_name in ("val", "test"):
        mappings.extend(
            (record["qid"], record["qid"]) for record in output_by_split[split_name]
        )

    for output_qid, source_qid in mappings:
        source_path = plain_text_dir / f"qid{source_qid}.npz"
        output_path = output_text_dir / f"qid{output_qid}.npz"
        if _valid_npz(output_path, "last_hidden_state"):
            skipped += 1
            continue
        if not _valid_npz(source_path, "last_hidden_state"):
            raise FileNotFoundError(f"Missing plain text feature: {source_path}")
        temporary_path = output_path.with_suffix(".npz.tmp")
        shutil.copy2(source_path, temporary_path)
        temporary_path.replace(output_path)
        copied += 1
        if copied % 1000 == 0:
            print(f"Materialized fullaug-originalquery text features: {copied}/{len(mappings)}")
    return {"copied": copied, "skipped": skipped, "failed": 0}


def _validate(
    output_by_split: Mapping[str, list[dict]],
    plain_by_split: Mapping[str, list[dict]],
    audio_feature_dir: Path,
    text_feature_dir: Path,
) -> dict:
    train_records = output_by_split["train"]
    groups = defaultdict(list)
    for record in train_records:
        groups[record.get("meta", {}).get("augmentation_group_id")].append(record)
    if None in groups:
        raise AssertionError("Train record is missing augmentation_group_id.")
    for group_id, records in groups.items():
        variants = {record["meta"]["augmentation_variant"] for record in records}
        if len(records) != 4 or variants != EXPECTED_VARIANTS:
            raise AssertionError(f"Invalid fullaug-originalquery group {group_id}")
        if len({record["query"] for record in records}) != 1:
            raise AssertionError(f"Group has mixed active queries: {group_id}")
        if {record["meta"]["query_source"] for record in records} != {"OriginalPrompt"}:
            raise AssertionError(f"Group has non-original training query: {group_id}")

    for split_name in ("val", "test"):
        source_by_qid = {record["qid"]: record for record in plain_by_split[split_name]}
        for record in output_by_split[split_name]:
            source = source_by_qid[record["qid"]]
            for field in ("qid", "vid", "query", "duration", "relevant_windows"):
                if record.get(field) != source.get(field):
                    raise AssertionError(
                        f"Evaluation {field} changed at qid={record['qid']}"
                    )

    all_records = [record for records in output_by_split.values() for record in records]
    qids = [record["qid"] for record in all_records]
    vids = [record["vid"] for record in all_records]
    if len(qids) != len(set(qids)) or len(vids) != len(set(vids)):
        raise AssertionError("qid/vid identity is not unique across splits.")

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
        raise AssertionError(f"Missing audio features: {missing_audio[:10]}")

    return {
        "train_samples": len(train_records),
        "train_effective_samples_per_epoch": len(train_records),
        "augmentation_groups": len(groups),
        "variants_per_group": 4,
        "val_samples": len(output_by_split["val"]),
        "test_samples": len(output_by_split["test"]),
        "required_audio_features": len(expected_audio),
        "missing_audio_features": 0,
        "required_text_features": len(expected_text),
        "missing_text_features": len(missing_text),
        "missing_text_feature_examples": missing_text[:10],
    }


def build_fullaug_originalquery_variant(
    opencodes_root: str | Path,
    corrected_variant: str = "vogelinsel-corrected-v1-llmexp",
    plain_variant: str = "vogelinsel-corrected-v1-plain",
    output_variant: str = "vogelinsel-corrected-v1-fullaug-originalquery",
    audio_feature_variant: str = "vogelinsel-aug-normLglb",
    materialize_text_features: bool = False,
) -> dict:
    opencodes_root = Path(opencodes_root).resolve()
    lighthouse_dir = opencodes_root / "lighthouse"
    variants_dir = lighthouse_dir / "data" / "vogelinsel" / "variants"
    feature_variants_dir = lighthouse_dir / "features" / "vogelinsel" / "variants"
    corrected_dir = variants_dir / corrected_variant
    plain_dir = variants_dir / plain_variant
    output_dir = variants_dir / output_variant
    audio_feature_dir = feature_variants_dir / audio_feature_variant / "clap"
    plain_text_dir = feature_variants_dir / plain_variant / "clap_text"
    output_text_dir = feature_variants_dir / output_variant / "clap_text"
    manifest_path = output_dir / "fullaug_originalquery_manifest.json"

    corrected_train_path = corrected_dir / "vogelinsel_train_release.jsonl"
    plain_paths = {
        split_name: plain_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    output_paths = {
        split_name: output_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    source_paths = [corrected_train_path, *plain_paths.values()]
    missing_sources = [str(path) for path in source_paths if not path.exists()]
    if missing_sources:
        raise FileNotFoundError(f"Missing source releases: {missing_sources}")

    corrected_train = _load_jsonl(corrected_train_path)
    plain_by_split = {
        split_name: _load_jsonl(path) for split_name, path in plain_paths.items()
    }
    expected_train, original_qid_by_group, variant_counts = _build_train_pool(
        corrected_train
    )
    expected_by_split = {
        "train": expected_train,
        "val": _build_eval_records(plain_by_split["val"]),
        "test": _build_eval_records(plain_by_split["test"]),
    }

    existing_outputs = [path for path in output_paths.values() if path.exists()]
    if existing_outputs:
        if len(existing_outputs) != len(output_paths):
            raise RuntimeError(f"Partial snapshot exists in {output_dir}.")
        output_by_split = {
            split_name: _load_jsonl(path) for split_name, path in output_paths.items()
        }
        for split_name in SPLIT_NAMES:
            if output_by_split[split_name] != expected_by_split[split_name]:
                raise RuntimeError(
                    f"Existing immutable {split_name} snapshot differs from the builder."
                )
        print(f"Keeping fixed fullaug-originalquery snapshot: {output_dir}")
    else:
        output_by_split = expected_by_split
        output_dir.mkdir(parents=True, exist_ok=False)
        for split_name, records in output_by_split.items():
            _write_jsonl(output_paths[split_name], records)

    materialization_stats = None
    if manifest_path.exists():
        try:
            materialization_stats = json.loads(
                manifest_path.read_text(encoding="utf-8")
            ).get("text_feature_materialization")
        except (OSError, json.JSONDecodeError):
            materialization_stats = None
    if materialize_text_features:
        materialization_stats = _materialize_text_features(
            output_by_split,
            original_qid_by_group,
            plain_text_dir,
            output_text_dir,
        )

    validation = _validate(
        output_by_split,
        plain_by_split,
        audio_feature_dir,
        output_text_dir,
    )
    manifest = {
        "summary": {
            "fullaug_originalquery_version": "v1",
            "corrected_source_variant": corrected_variant,
            "plain_source_variant": plain_variant,
            "output_variant": output_variant,
            "audio_feature_variant": audio_feature_variant,
            "text_feature_variant": output_variant,
            "train_variant_counts": variant_counts,
            "train_multi_window_samples": sum(
                len(record.get("relevant_windows", [])) > 1
                for record in output_by_split["train"]
            ),
            "val_multi_window_samples": sum(
                len(record.get("relevant_windows", [])) > 1
                for record in output_by_split["val"]
            ),
            **validation,
        },
        "policies": {
            "train_audio": "use_all_four_offline_audio_variants_each_epoch",
            "train_query": "original_clap_prompt_all_variants",
            "eval": "preserve_plain_baseline_active_fields",
            "multi_window_saliency": "disabled_baseline_behavior",
            "snapshot": "immutable_output_variant",
        },
        "source_release_sha256": {
            "corrected_train": _sha256(corrected_train_path),
            "plain": {
                split_name: _sha256(path) for split_name, path in plain_paths.items()
            },
        },
        "output_release_sha256": {
            split_name: _sha256(path) for split_name, path in output_paths.items()
        },
        "text_feature_materialization": materialization_stats,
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
    parser.add_argument("--corrected-variant", default="vogelinsel-corrected-v1-llmexp")
    parser.add_argument("--plain-variant", default="vogelinsel-corrected-v1-plain")
    parser.add_argument(
        "--output-variant", default="vogelinsel-corrected-v1-fullaug-originalquery"
    )
    parser.add_argument("--audio-feature-variant", default="vogelinsel-aug-normLglb")
    parser.add_argument("--materialize-text-features", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_fullaug_originalquery_variant(
        opencodes_root=args.opencodes_root,
        corrected_variant=args.corrected_variant,
        plain_variant=args.plain_variant,
        output_variant=args.output_variant,
        audio_feature_variant=args.audio_feature_variant,
        materialize_text_features=args.materialize_text_features,
    )
