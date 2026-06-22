"""Build a non-destructive, comparison-ready Vogelinsel release variant.

The corrected release keeps the existing qid/vid feature identity, while:
1. preserving the existing recording-level split;
2. keeping offline augmentation in train only;
3. collecting every same-label event inside a sample chunk as ground truth;
4. freezing the generated snapshot unless overwrite is explicitly requested.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import defaultdict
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


def _strip_augmentation_prefix(name: str) -> str:
    name = Path(str(name)).name
    changed = True
    while changed:
        changed = False
        for prefix in AUGMENTED_AUDIO_PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix) :]
                changed = True
                break
    return name


def _is_augmented(record: Mapping) -> bool:
    return Path(_source_audio(record)).name != _strip_augmentation_prefix(_source_audio(record))


def _canonical_label(record: Mapping, label_aliases: Mapping[str, str]) -> str:
    meta = record.get("meta", {})
    text = str(
        meta.get("base_query")
        or meta.get("original_query")
        or record.get("query", "")
    ).strip().lower()
    text = re.sub(r"^this\s+is\s+(?:a\s+)?sound\s+of\s+", "", text)
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return label_aliases.get(text, text)


def _merge_windows(windows: Iterable[Iterable[float]], merge_gap_seconds: float) -> list[list[float]]:
    normalized = sorted(
        {
            (round(float(window[0]), 3), round(float(window[1]), 3))
            for window in windows
            if float(window[1]) > float(window[0])
        }
    )
    merged: list[list[float]] = []
    for start, end in normalized:
        if merged and start <= merged[-1][1] + merge_gap_seconds:
            merged[-1][1] = round(max(merged[-1][1], end), 3)
        else:
            merged.append([start, end])
    return merged


def _event_index(records: Iterable[Mapping], label_aliases: Mapping[str, str]):
    events = defaultdict(set)
    for record in records:
        meta = record.get("meta", {})
        source_start = meta.get("source_event_start")
        source_end = meta.get("source_event_end")
        if source_start is None or source_end is None:
            continue
        key = (
            _strip_augmentation_prefix(_source_audio(record)),
            _canonical_label(record, label_aliases),
        )
        events[key].add((round(float(source_start), 3), round(float(source_end), 3)))
    return events


def _correct_split(
    records: list[dict],
    split_name: str,
    label_aliases: Mapping[str, str],
    merge_gap_seconds: float,
) -> tuple[list[dict], dict]:
    events = _event_index(records, label_aliases)
    output_records = []
    removed_augmented = 0
    expanded_samples = 0
    extra_windows = 0

    for source_record in records:
        if split_name in {"val", "test"} and _is_augmented(source_record):
            removed_augmented += 1
            continue

        record = copy.deepcopy(source_record)
        meta = record.setdefault("meta", {})
        chunk_start = float(meta.get("chunk_start_in_source", 0.0))
        chunk_end = float(meta.get("chunk_end_in_source", chunk_start + float(record["duration"])))
        key = (
            _strip_augmentation_prefix(_source_audio(record)),
            _canonical_label(record, label_aliases),
        )

        candidate_windows = [list(window) for window in record.get("relevant_windows", [])]
        for event_start, event_end in events.get(key, set()):
            overlap_start = max(event_start, chunk_start)
            overlap_end = min(event_end, chunk_end)
            if overlap_end > overlap_start:
                candidate_windows.append(
                    [overlap_start - chunk_start, overlap_end - chunk_start]
                )

        corrected_windows = _merge_windows(candidate_windows, merge_gap_seconds)
        original_count = len(record.get("relevant_windows", []))
        if len(corrected_windows) > original_count:
            expanded_samples += 1
            extra_windows += len(corrected_windows) - original_count

        record["relevant_windows"] = corrected_windows
        meta.update(
            {
                "split": split_name,
                "corrected_dataset_version": "v1",
                "relevant_windows_policy": "all_same_canonical_label_events_in_chunk",
                "canonical_event_label": key[1],
                "relevant_windows_before_correction": original_count,
                "relevant_windows_after_correction": len(corrected_windows),
            }
        )
        output_records.append(record)

    return output_records, {
        "source_samples": len(records),
        "output_samples": len(output_records),
        "removed_augmented_samples": removed_augmented,
        "expanded_multi_window_samples": expanded_samples,
        "additional_relevant_windows": extra_windows,
    }


def _recording_ids(records: Iterable[Mapping]) -> set[str]:
    return {_strip_augmentation_prefix(_source_audio(record)) for record in records}


def _event_fingerprints(records: Iterable[Mapping]) -> set[tuple]:
    fingerprints = set()
    for record in records:
        meta = record.get("meta", {})
        if meta.get("source_event_start") is None or meta.get("source_event_end") is None:
            continue
        fingerprints.add(
            (
                _strip_augmentation_prefix(_source_audio(record)),
                str(meta.get("source_marker_id", "")),
                round(float(meta["source_event_start"]), 3),
                round(float(meta["source_event_end"]), 3),
            )
        )
    return fingerprints


def _validate_corrected_records(
    corrected_by_split: Mapping[str, list[dict]],
    audio_feature_dir: Path,
    text_feature_dir: Path,
    training_max_windows: int,
) -> dict:
    for split_name in ("val", "test"):
        augmented = [record["vid"] for record in corrected_by_split[split_name] if _is_augmented(record)]
        if augmented:
            raise AssertionError(f"{split_name} still contains augmented samples: {augmented[:5]}")

    recording_ids = {
        split_name: _recording_ids(records)
        for split_name, records in corrected_by_split.items()
    }
    event_ids = {
        split_name: _event_fingerprints(records)
        for split_name, records in corrected_by_split.items()
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        recording_overlap = recording_ids[left] & recording_ids[right]
        event_overlap = event_ids[left] & event_ids[right]
        if recording_overlap:
            raise AssertionError(f"Recording leakage between {left}/{right}: {sorted(recording_overlap)}")
        if event_overlap:
            raise AssertionError(f"Event leakage between {left}/{right}: {list(event_overlap)[:5]}")

    all_records = [record for records in corrected_by_split.values() for record in records]
    qids = [record["qid"] for record in all_records]
    vids = [record["vid"] for record in all_records]
    if len(qids) != len(set(qids)):
        raise AssertionError("Corrected release contains duplicate qids across splits.")
    if len(vids) != len(set(vids)):
        raise AssertionError("Corrected release contains duplicate vids across splits.")

    expected_audio = {f"{record['vid']}.npz" for record in all_records}
    expected_text = {f"qid{record['qid']}.npz" for record in all_records}
    actual_audio = {path.name for path in audio_feature_dir.glob("*.npz")}
    actual_text = {path.name for path in text_feature_dir.glob("*.npz")}
    missing_audio = sorted(expected_audio - actual_audio)
    missing_text = sorted(expected_text - actual_text)
    if missing_audio:
        raise AssertionError(f"Missing corrected audio features: {missing_audio[:10]}")
    if missing_text:
        raise AssertionError(f"Missing corrected text features: {missing_text[:10]}")

    window_counts = [len(record.get("relevant_windows", [])) for record in all_records]
    over_training_limit = sum(count > training_max_windows for count in window_counts)
    return {
        "recordings_by_split": {
            split_name: sorted(recording_ids[split_name])
            for split_name in SPLIT_NAMES
        },
        "event_counts_by_split": {
            split_name: len(event_ids[split_name])
            for split_name in SPLIT_NAMES
        },
        "max_relevant_windows": max(window_counts, default=0),
        "samples_over_training_max_windows": over_training_limit,
        "training_max_windows": training_max_windows,
        "required_audio_features": len(expected_audio),
        "required_text_features": len(expected_text),
        "missing_audio_features": 0,
        "missing_text_features": 0,
    }


def build_corrected_vogelinsel_dataset(
    opencodes_root: str | Path,
    source_variant: str = "vogelinsel-aug-llmexp",
    output_variant: str = "vogelinsel-corrected-v1-llmexp",
    audio_feature_variant: str = "vogelinsel-aug-normLglb",
    text_feature_variant: str | None = None,
    label_aliases: Mapping[str, str] | None = None,
    merge_gap_seconds: float = 0.0,
    training_max_windows: int = 5,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict:
    """Build and validate a corrected dataset without modifying the source variant."""
    opencodes_root = Path(opencodes_root).resolve()
    lighthouse_dir = opencodes_root / "lighthouse"
    variants_dir = lighthouse_dir / "data" / "vogelinsel" / "variants"
    feature_variants_dir = lighthouse_dir / "features" / "vogelinsel" / "variants"
    source_dir = variants_dir / source_variant
    output_dir = variants_dir / output_variant
    manifest_path = output_dir / "corrected_dataset_manifest.json"
    text_feature_variant = text_feature_variant or source_variant
    label_aliases = {
        re.sub(r"\s+", " ", str(key).lower()).strip(): re.sub(
            r"\s+", " ", str(value).lower()
        ).strip()
        for key, value in (label_aliases or {}).items()
    }

    source_paths = {
        split_name: source_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    missing_source_files = [str(path) for path in source_paths.values() if not path.exists()]
    if missing_source_files:
        raise FileNotFoundError(f"Missing source release files: {missing_source_files}")

    output_paths = {
        split_name: output_dir / f"vogelinsel_{split_name}_release.jsonl"
        for split_name in SPLIT_NAMES
    }
    existing_outputs = [path for path in output_paths.values() if path.exists()]
    if existing_outputs and not overwrite and not dry_run:
        if len(existing_outputs) != len(output_paths) or not manifest_path.exists():
            raise RuntimeError(
                f"Partial corrected snapshot exists in {output_dir}. "
                "Set overwrite=True only if you intentionally want to rebuild it."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"Keeping fixed corrected snapshot: {output_dir}")
        print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False))
        return manifest

    source_by_split = {
        split_name: _load_jsonl(path)
        for split_name, path in source_paths.items()
    }
    corrected_by_split = {}
    correction_stats = {}
    for split_name in SPLIT_NAMES:
        corrected_by_split[split_name], correction_stats[split_name] = _correct_split(
            source_by_split[split_name],
            split_name,
            label_aliases,
            merge_gap_seconds,
        )

    audio_feature_dir = feature_variants_dir / audio_feature_variant / "clap"
    text_feature_dir = feature_variants_dir / text_feature_variant / "clap_text"
    validation = _validate_corrected_records(
        corrected_by_split,
        audio_feature_dir,
        text_feature_dir,
        training_max_windows,
    )
    source_hashes = {
        split_name: _sha256(path)
        for split_name, path in source_paths.items()
    }
    summary = {
        "corrected_dataset_version": "v1",
        "source_variant": source_variant,
        "output_variant": output_variant,
        "audio_feature_variant": audio_feature_variant,
        "text_feature_variant": text_feature_variant,
        "split_stats": correction_stats,
        **validation,
    }
    manifest = {
        "summary": summary,
        "source_release_sha256": source_hashes,
        "label_aliases": label_aliases,
        "merge_gap_seconds": merge_gap_seconds,
        "policies": {
            "split": "preserve_source_recording_level_split",
            "train_augmentation": "preserve_source_train_samples",
            "val_test_augmentation": "original_audio_only",
            "ground_truth": "all_same_canonical_label_events_intersecting_chunk",
            "snapshot": "immutable_unless_overwrite_true",
        },
    }

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        for split_name, records in corrected_by_split.items():
            _write_jsonl(output_paths[split_name], records)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Created corrected Vogelinsel snapshot: {output_dir}")
    else:
        print("Dry run only; no corrected files were written.")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if validation["samples_over_training_max_windows"]:
        print(
            "Warning: some samples exceed training max_windows. Increase max_windows "
            "or shorten chunks before training this comparison."
        )
    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opencodes-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--source-variant", default="vogelinsel-aug-llmexp")
    parser.add_argument("--output-variant", default="vogelinsel-corrected-v1-llmexp")
    parser.add_argument("--audio-feature-variant", default="vogelinsel-aug-normLglb")
    parser.add_argument("--text-feature-variant", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_corrected_vogelinsel_dataset(
        opencodes_root=args.opencodes_root,
        source_variant=args.source_variant,
        output_variant=args.output_variant,
        audio_feature_variant=args.audio_feature_variant,
        text_feature_variant=args.text_feature_variant,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
