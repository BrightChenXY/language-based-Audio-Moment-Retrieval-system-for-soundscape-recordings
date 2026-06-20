#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare Lighthouse / QD-DETR AMR dataset from multiple long audios + CSV marker files.

Input:
  - a manifest CSV listing multiple (audio, csv) rows
  - optional split column with train, val, or test to keep each recording in a
    fixed dataset split

Manifest example:
audio,csv,split
/data/audio1.flac,/data/markers1.csv,train
/data/audio2.flac,/data/markers2.csv,train
/data/audio3.flac,/data/markers3.csv,val
/data/audio4.flac,/data/markers4.csv,test

Output:
  - output_dir/
      audio_chunks/
      <dataset_name>_train.jsonl
      <dataset_name>_val.jsonl
      <dataset_name>_test.jsonl   (if any)

Each generated sample gets a globally unique qid.
"""

import argparse
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import soundfile as sf


def parse_hms_to_seconds(x) -> float:
    if pd.isna(x):
        raise ValueError("Time value is NaN")
    s = str(x).strip()

    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)

    parts = s.split(":")
    if len(parts) == 2:
        mm, ss = parts
        return int(mm) * 60 + float(ss)
    if len(parts) == 3:
        hh, mm, ss = parts
        return int(hh) * 3600 + int(mm) * 60 + float(ss)

    raise ValueError(f"Unsupported time format: {x}")


def sanitize_text(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def sanitize_filename(text: str, max_len: int = 80) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"[^a-zA-Z0-9_\-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len] if text else "event"


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def snap_to_bucket(x: float, buckets: List[int]) -> int:
    for b in buckets:
        if x <= b:
            return b
    return buckets[-1]


@dataclass
class Event:
    marker_id: str
    query: str
    start: float
    end: float
    duration: float


DEFAULT_BUCKETS = [30, 45, 60, 90, 120, 180, 240, 300]
DEFAULT_TRAIN_CENTER_RATIOS = [0.2, 0.35, 0.5, 0.65, 0.8]
DEFAULT_EVAL_CENTER_RATIOS = [0.5]
DEFAULT_SPLIT_RATIOS = {"train": 0.8, "val": 0.2, "test": 0.0}
VALID_SPLITS = {"train", "val", "test"}


def load_events_from_csv(
    csv_path: str,
    name_col: str = "Name",
    start_col: str = "Start",
    end_col: str = "End",
    id_col: str = "#",
    drop_description: bool = True,
) -> List[Event]:
    df = pd.read_csv(csv_path)

    for c in [name_col, start_col, end_col]:
        if c not in df.columns:
            raise KeyError(
                f"Required column '{c}' not found in {csv_path}. Columns={list(df.columns)}"
            )

    events: List[Event] = []
    for idx, row in df.iterrows():
        query = sanitize_text(row[name_col])

        if not query:
            continue
        if drop_description and query.lower() == "description":
            continue

        try:
            start = parse_hms_to_seconds(row[start_col])
            end = parse_hms_to_seconds(row[end_col])
        except Exception:
            continue

        if end <= start:
            continue

        marker_id = (
            str(row[id_col]).strip()
            if id_col in df.columns and not pd.isna(row[id_col])
            else f"row{idx}"
        )
        duration = end - start

        events.append(
            Event(
                marker_id=marker_id,
                query=query,
                start=start,
                end=end,
                duration=duration,
            )
        )

    return events


def choose_chunk_length(
    event_duration: float,
    margin: float = 15.0,
    buckets: Optional[List[int]] = None,
    max_len: int = 300,
) -> int:
    return choose_chunk_lengths(
        event_duration=event_duration,
        margin=margin,
        buckets=buckets,
        max_len=max_len,
        max_variants=1,
    )[0]


def choose_chunk_lengths(
    event_duration: float,
    margin: float = 15.0,
    buckets: Optional[List[int]] = None,
    max_len: int = 300,
    max_variants: int = 3,
) -> List[int]:
    if buckets is None:
        buckets = DEFAULT_BUCKETS

    if max_variants <= 0:
        return []

    min_context = max(2.0, min(margin / 2.0, event_duration * 0.15))
    raw_candidates = [
        event_duration + 2.0 * min_context,
        event_duration + margin,
        event_duration + 2.0 * margin,
    ]

    chunk_lengths: List[int] = []
    for raw in raw_candidates:
        snapped = int(snap_to_bucket(clamp(raw, buckets[0], max_len), buckets))
        if snapped not in chunk_lengths:
            chunk_lengths.append(snapped)

    if not chunk_lengths:
        chunk_lengths.append(int(buckets[0]))

    while len(chunk_lengths) < max_variants:
        chunk_lengths.append(chunk_lengths[-1])

    return chunk_lengths[:max_variants]


def parse_center_ratios(raw: Optional[str], fallback: List[float]) -> List[float]:
    if raw is None:
        return fallback[:]

    ratios: List[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        value = clamp(value, 0.05, 0.95)
        if value not in ratios:
            ratios.append(value)

    return ratios if ratios else fallback[:]


def select_center_ratios(center_ratios: List[float], max_variants: int) -> List[float]:
    ratios = sorted(set(center_ratios))
    if max_variants <= 0 or not ratios:
        return []
    if len(ratios) <= max_variants:
        return ratios
    if max_variants == 1:
        if 0.5 in ratios:
            return [0.5]
        return [ratios[len(ratios) // 2]]

    selected: List[float] = []
    last_idx = len(ratios) - 1
    for i in range(max_variants):
        idx = int(round(i * last_idx / (max_variants - 1)))
        ratio = ratios[idx]
        if ratio not in selected:
            selected.append(ratio)

    for ratio in ratios:
        if len(selected) >= max_variants:
            break
        if ratio not in selected:
            selected.append(ratio)

    return selected[:max_variants]


def normalize_split_ratios(
    train_ratio: float, val_ratio: float, test_ratio: float
) -> Dict[str, float]:
    ratios = {
        "train": max(0.0, float(train_ratio)),
        "val": max(0.0, float(val_ratio)),
        "test": max(0.0, float(test_ratio)),
    }
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("At least one split ratio must be positive.")
    return {k: v / total for k, v in ratios.items()}


def choose_split_for_key(
    group_key: str,
    random_seed: int,
    split_ratios: Dict[str, float],
) -> str:
    digest = hashlib.md5(f"{random_seed}:{group_key}".encode("utf-8")).hexdigest()
    value = int(digest, 16) / float(16 ** len(digest))

    cumulative = 0.0
    for split_name in ["train", "val", "test"]:
        cumulative += split_ratios.get(split_name, 0.0)
        if value < cumulative:
            return split_name
    return "test"


def build_single_chunk_for_event(
    event: Event,
    audio_duration: float,
    chunk_len: int,
    random_shift_ratio: float = 0.15,
    rng: Optional[random.Random] = None,
) -> Tuple[float, float]:
    return build_chunk_for_event_with_center_ratio(
        event=event,
        audio_duration=audio_duration,
        chunk_len=chunk_len,
        target_center_ratio=0.5,
        center_jitter_ratio=random_shift_ratio,
        rng=rng,
    )


def build_chunk_for_event_with_center_ratio(
    event: Event,
    audio_duration: float,
    chunk_len: int,
    target_center_ratio: float,
    center_jitter_ratio: float = 0.08,
    rng: Optional[random.Random] = None,
) -> Tuple[float, float]:
    if rng is None:
        rng = random.Random(42)

    if chunk_len < event.duration:
        raise ValueError(
            f"chunk_len={chunk_len} is shorter than event duration={event.duration:.3f}"
        )

    jitter = rng.uniform(-center_jitter_ratio, center_jitter_ratio)
    target_center_ratio = clamp(target_center_ratio + jitter, 0.1, 0.9)

    event_center = (event.start + event.end) / 2.0
    chunk_start = event_center - target_center_ratio * chunk_len

    min_start = event.end - chunk_len
    max_start = event.start
    if min_start <= max_start:
        chunk_start = clamp(chunk_start, min_start, max_start)
    else:
        chunk_start = min_start

    chunk_start = clamp(chunk_start, 0.0, max(0.0, audio_duration - chunk_len))
    chunk_end = min(audio_duration, chunk_start + chunk_len)

    return chunk_start, chunk_end


def build_overlap_chunks_for_long_event(
    event: Event, audio_duration: float, max_len: int = 300, stride: int = 150
) -> List[Tuple[float, float]]:
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if audio_duration <= 0:
        return []

    effective_start = clamp(event.start, 0.0, audio_duration)
    effective_end = clamp(event.end, 0.0, audio_duration)
    if effective_end <= effective_start:
        return []

    chunk_len = min(float(max_len), audio_duration)
    chunks = []
    cur = effective_start

    while cur < effective_end:
        chunk_start = cur
        chunk_end = chunk_start + chunk_len

        if chunk_end > audio_duration:
            chunk_end = audio_duration
            chunk_start = max(0.0, chunk_end - chunk_len)

        overlap_start = max(chunk_start, effective_start)
        overlap_end = min(chunk_end, effective_end)
        if overlap_end > overlap_start:
            chunks.append((chunk_start, chunk_end))

        if chunk_end >= effective_end:
            break

        cur += stride

    tail_start = max(0.0, min(effective_end - chunk_len, audio_duration - chunk_len))
    tail_chunk = (tail_start, min(audio_duration, tail_start + chunk_len))
    if tail_chunk not in chunks:
        overlap_start = max(tail_chunk[0], effective_start)
        overlap_end = min(tail_chunk[1], effective_end)
        if overlap_end > overlap_start:
            chunks.append(tail_chunk)

    dedup = []
    seen = set()
    for cs, ce in chunks:
        key = (round(cs, 3), round(ce, 3))
        if key not in seen:
            dedup.append((cs, ce))
            seen.add(key)

    return dedup


def build_diverse_chunks_for_event(
    event: Event,
    audio_duration: float,
    margin: float,
    max_len: int,
    center_ratios: List[float],
    max_variants: int,
    center_jitter_ratio: float,
    rng: random.Random,
) -> List[Dict[str, float]]:
    chunk_lengths = choose_chunk_lengths(
        event_duration=event.duration,
        margin=margin,
        buckets=DEFAULT_BUCKETS,
        max_len=max_len,
        max_variants=max_variants,
    )
    selected_ratios = select_center_ratios(center_ratios, max_variants)

    plans: List[Dict[str, float]] = []
    for idx in range(max_variants):
        chunk_len = chunk_lengths[idx % len(chunk_lengths)]
        target_center_ratio = selected_ratios[idx % len(selected_ratios)]
        chunk_start, chunk_end = build_chunk_for_event_with_center_ratio(
            event=event,
            audio_duration=audio_duration,
            chunk_len=chunk_len,
            target_center_ratio=target_center_ratio,
            center_jitter_ratio=center_jitter_ratio,
            rng=rng,
        )
        plans.append(
            {
                "chunk_start": chunk_start,
                "chunk_end": chunk_end,
                "target_center_ratio": target_center_ratio,
                "chunk_len": chunk_len,
                "strategy": f"ratio_{target_center_ratio:.2f}",
            }
        )

    deduped: List[Dict[str, float]] = []
    seen = set()
    for plan in plans:
        key = (round(plan["chunk_start"], 3), round(plan["chunk_end"], 3))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(plan)

    return deduped


def read_audio_info(audio_path: str):
    info = sf.info(audio_path)
    sr = info.samplerate
    frames = info.frames
    duration = frames / sr
    return sr, frames, duration


def cut_audio_segment(
    audio_path: str, out_path: str, start_sec: float, end_sec: float
) -> None:
    info = sf.info(audio_path)
    sr = info.samplerate
    start_frame = max(0, int(round(start_sec * sr)))
    end_frame = min(info.frames, int(round(end_sec * sr)))
    num_frames = max(0, end_frame - start_frame)

    if num_frames <= 0:
        raise ValueError(
            f"Invalid segment [{start_sec}, {end_sec}] for audio {audio_path}"
        )

    with sf.SoundFile(audio_path, "r") as f:
        f.seek(start_frame)
        data = f.read(frames=num_frames, dtype="float32")

    sf.write(out_path, data, sr)


def process_one_pair(
    audio_path: str,
    csv_path: str,
    chunks_dir: str,
    split_files: Dict[str, object],
    qid_counter: int,
    margin: float,
    max_len: int,
    overlap_stride: int,
    min_event_sec: float,
    split_ratios: Dict[str, float],
    split_seed: int,
    train_variants: int,
    eval_variants: int,
    train_center_ratios: List[float],
    eval_center_ratios: List[float],
    center_jitter_ratio: float,
    rng: random.Random,
    audio_ext: str,
    forced_split: Optional[str] = None,
    drop_description: bool = True,
) -> int:
    source_stem = os.path.splitext(os.path.basename(audio_path))[0]
    sr, total_frames, audio_duration = read_audio_info(audio_path)

    print(f"[INFO] Processing audio={audio_path}")
    print(f"[INFO] CSV={csv_path}")
    print(
        f"[INFO] Audio duration={audio_duration:.2f}s, sr={sr}, frames={total_frames}"
    )

    events = load_events_from_csv(csv_path=csv_path, drop_description=drop_description)
    print(f"[INFO] Loaded {len(events)} valid events")

    written = 0

    for event in events:
        if event.duration < min_event_sec:
            continue

        query_slug = sanitize_filename(event.query, max_len=50)
        if forced_split is not None:
            split_group_key = f"recording::{source_stem}"
            split = forced_split
        else:
            split_group_key = (
                f"{os.path.basename(csv_path)}::"
                f"{event.marker_id}::{event.start:.3f}::{event.end:.3f}::{event.query}"
            )
            split = choose_split_for_key(
                group_key=split_group_key,
                random_seed=split_seed,
                split_ratios=split_ratios,
            )

        variant_count = train_variants if split == "train" else eval_variants
        center_ratios = train_center_ratios if split == "train" else eval_center_ratios

        if event.duration <= max_len:
            planned_chunks = build_diverse_chunks_for_event(
                event=event,
                audio_duration=audio_duration,
                margin=margin,
                max_len=max_len,
                center_ratios=center_ratios,
                max_variants=variant_count,
                center_jitter_ratio=center_jitter_ratio,
                rng=rng,
            )
        else:
            overlap_chunks = build_overlap_chunks_for_long_event(
                event=event,
                audio_duration=audio_duration,
                max_len=max_len,
                stride=overlap_stride,
            )
            planned_chunks = [
                {
                    "chunk_start": chunk_start,
                    "chunk_end": chunk_end,
                    "target_center_ratio": 0.5,
                    "chunk_len": chunk_end - chunk_start,
                    "strategy": "overlap",
                }
                for chunk_start, chunk_end in overlap_chunks
            ]

        for chunk_idx, chunk_plan in enumerate(planned_chunks):
            chunk_start = chunk_plan["chunk_start"]
            chunk_end = chunk_plan["chunk_end"]
            rel_start = max(0.0, event.start - chunk_start)
            rel_end = min(chunk_end - chunk_start, event.end - chunk_start)

            if rel_end <= rel_start:
                continue

            qid_counter += 1
            chunk_duration = chunk_end - chunk_start

            vid = (
                f"{source_stem}"
                f"__{event.marker_id}"
                f"__q{qid_counter:06d}"
                f"__c{chunk_idx:02d}"
                f"__{query_slug}"
            )

            out_audio = os.path.join(chunks_dir, vid + audio_ext)
            cut_audio_segment(
                audio_path=audio_path,
                out_path=out_audio,
                start_sec=chunk_start,
                end_sec=chunk_end,
            )

            sample = {
                "qid": qid_counter,
                "query": event.query,
                "duration": round(chunk_duration, 3),
                "vid": vid,
                "relevant_windows": [[round(rel_start, 3), round(rel_end, 3)]],
                "meta": {
                    "split": split,
                    "source_audio": os.path.basename(audio_path),
                    "source_csv": os.path.basename(csv_path),
                    "source_marker_id": event.marker_id,
                    "source_event_start": round(event.start, 3),
                    "source_event_end": round(event.end, 3),
                    "chunk_start_in_source": round(chunk_start, 3),
                    "chunk_end_in_source": round(chunk_end, 3),
                    "source_event_duration": round(event.duration, 3),
                    "chunk_strategy": chunk_plan["strategy"],
                    "target_center_ratio": round(
                        float(chunk_plan["target_center_ratio"]), 3
                    ),
                    "planned_chunk_length": round(float(chunk_plan["chunk_len"]), 3),
                    "split_group_key": split_group_key,
                },
            }

            split_files[split].write(json.dumps(sample, ensure_ascii=False) + "\n")
            written += 1

    print(f"[DONE] Wrote {written} samples from this pair\n")
    return qid_counter


def generate_from_manifest(
    manifest_path: str,
    output_dir: str,
    dataset_name: str,
    audio_ext: str = ".flac",
    margin: float = 15.0,
    max_len: int = 300,
    overlap_stride: int = 150,
    random_seed: int = 42,
    train_ratio: float = DEFAULT_SPLIT_RATIOS["train"],
    val_ratio: float = DEFAULT_SPLIT_RATIOS["val"],
    test_ratio: float = DEFAULT_SPLIT_RATIOS["test"],
    min_event_sec: float = 0.1,
    train_variants: int = 3,
    eval_variants: int = 1,
    train_center_ratios: Optional[List[float]] = None,
    eval_center_ratios: Optional[List[float]] = None,
    center_jitter_ratio: float = 0.08,
    drop_description: bool = True,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    chunks_dir = os.path.join(output_dir, "audio_chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    manifest = pd.read_csv(manifest_path)
    required_cols = ["audio", "csv"]
    for c in required_cols:
        if c not in manifest.columns:
            raise KeyError(
                f"Manifest must contain columns {required_cols}, but got {list(manifest.columns)}"
            )

    has_explicit_splits = "split" in manifest.columns
    if has_explicit_splits:
        manifest["split"] = manifest["split"].fillna("").astype(str).str.strip().str.lower()
        invalid_split_rows = manifest.index[~manifest["split"].isin(VALID_SPLITS)].tolist()
        if invalid_split_rows:
            preview = [
                {"row": int(idx), "split": manifest.at[idx, "split"]}
                for idx in invalid_split_rows[:10]
            ]
            raise ValueError(
                "Manifest split values must be train, val, or test. "
                f"Invalid rows: {preview}"
            )
        split_counts = manifest["split"].value_counts().to_dict()
        print(f"[INFO] Using explicit recording-level manifest splits: {split_counts}")
    else:
        print("[INFO] Manifest has no split column; using event-level ratio assignment.")

    split_to_path: Dict[str, str] = {
        "train": os.path.join(output_dir, f"{dataset_name}_train.jsonl"),
        "val": os.path.join(output_dir, f"{dataset_name}_val.jsonl"),
        "test": os.path.join(output_dir, f"{dataset_name}_test.jsonl"),
    }

    split_files = {
        split: open(path, "w", encoding="utf-8")
        for split, path in split_to_path.items()
    }

    if train_center_ratios is None:
        train_center_ratios = DEFAULT_TRAIN_CENTER_RATIOS[:]
    if eval_center_ratios is None:
        eval_center_ratios = DEFAULT_EVAL_CENTER_RATIOS[:]
    split_ratios = normalize_split_ratios(train_ratio, val_ratio, test_ratio)

    rng = random.Random(random_seed)
    qid_counter = 0

    try:
        for _, row in manifest.iterrows():
            audio_path = str(row["audio"]).strip()
            csv_path = str(row["csv"]).strip()
            forced_split = str(row["split"]).strip() if has_explicit_splits else None

            qid_counter = process_one_pair(
                audio_path=audio_path,
                csv_path=csv_path,
                chunks_dir=chunks_dir,
                split_files=split_files,
                qid_counter=qid_counter,
                margin=margin,
                max_len=max_len,
                overlap_stride=overlap_stride,
                min_event_sec=min_event_sec,
                split_ratios=split_ratios,
                split_seed=random_seed,
                train_variants=train_variants,
                eval_variants=eval_variants,
                train_center_ratios=train_center_ratios,
                eval_center_ratios=eval_center_ratios,
                center_jitter_ratio=center_jitter_ratio,
                rng=rng,
                audio_ext=audio_ext,
                forced_split=forced_split,
                drop_description=drop_description,
            )
    finally:
        for f in split_files.values():
            f.close()

    print(f"[DONE] All processing complete.")
    print(f"[DONE] Global max qid = {qid_counter}")
    print(f"[DONE] Audio chunks dir: {chunks_dir}")
    for split, path in split_to_path.items():
        print(f"[DONE] {split}: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Lighthouse AMR dataset from multiple long audios + CSVs"
    )
    parser.add_argument(
        "--manifest", type=str, required=True, help="Path to manifest CSV"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Output directory"
    )
    parser.add_argument(
        "--dataset_name", type=str, default="custom_amr", help="Dataset prefix"
    )
    parser.add_argument(
        "--audio_ext",
        type=str,
        default=".flac",
        help="Extension for output chunk audio files",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=15.0,
        help="Extra seconds added before bucket snapping",
    )
    parser.add_argument("--max_len", type=int, default=300, help="Maximum chunk length")
    parser.add_argument(
        "--overlap_stride", type=int, default=150, help="Stride for > max_len events"
    )
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=DEFAULT_SPLIT_RATIOS["train"],
        help="Target ratio for the train split",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=DEFAULT_SPLIT_RATIOS["val"],
        help="Target ratio for the val split",
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=DEFAULT_SPLIT_RATIOS["test"],
        help="Target ratio for the test split",
    )
    parser.add_argument(
        "--min_event_sec", type=float, default=0.1, help="Drop events shorter than this"
    )
    parser.add_argument(
        "--train_variants",
        type=int,
        default=3,
        help="Number of chunk variants to generate for each train event",
    )
    parser.add_argument(
        "--eval_variants",
        type=int,
        default=1,
        help="Number of chunk variants to generate for each val/test event",
    )
    parser.add_argument(
        "--train_center_ratios",
        type=str,
        default="0.2,0.35,0.5,0.65,0.8",
        help="Comma-separated target event-center ratios for train chunks",
    )
    parser.add_argument(
        "--eval_center_ratios",
        type=str,
        default="0.5",
        help="Comma-separated target event-center ratios for val/test chunks",
    )
    parser.add_argument(
        "--center_jitter_ratio",
        type=float,
        default=0.08,
        help="Random jitter added to target event-center ratios",
    )
    parser.add_argument(
        "--keep_description",
        action="store_true",
        help="Keep rows whose Name == 'description'",
    )
    args = parser.parse_args()

    generate_from_manifest(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        audio_ext=args.audio_ext,
        margin=args.margin,
        max_len=args.max_len,
        overlap_stride=args.overlap_stride,
        random_seed=args.random_seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        min_event_sec=args.min_event_sec,
        train_variants=args.train_variants,
        eval_variants=args.eval_variants,
        train_center_ratios=parse_center_ratios(
            args.train_center_ratios, DEFAULT_TRAIN_CENTER_RATIOS
        ),
        eval_center_ratios=parse_center_ratios(
            args.eval_center_ratios, DEFAULT_EVAL_CENTER_RATIOS
        ),
        center_jitter_ratio=args.center_jitter_ratio,
        drop_description=not args.keep_description,
    )


if __name__ == "__main__":
    main()
