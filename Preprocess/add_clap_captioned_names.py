"""Add CLAPCap audio captions to Vogelinsel marker CSVs.

The script reads a manifest with ``audio`` and ``csv`` columns, slices each
marker's Start/End interval from the matching recording, runs MS-CLAP's
``clapcap`` caption generator, and writes a ``ClapCaptionedName`` column back
to the marker CSV. Captions are cached so interrupted or repeated runs can
resume without regenerating completed rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import soundfile as sf

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional for the CLI.
    def tqdm(iterable=None, **_: object):
        return iterable if iterable is not None else []


BASE_MARKER_COLUMNS = ["#", "Name", "Start", "End", "Length"]
DEFAULT_CAPTION_COLUMN = "ClapCaptionedName"
DEFAULT_CACHE_NAME = "clap_caption_cache.jsonl"
DEFAULT_SEGMENT_DIR_NAME = ".clap_caption_segments"


@dataclass(frozen=True)
class CaptionTask:
    audio_path: Path
    csv_path: Path
    row_index: int
    marker_id: str
    start: float
    end: float
    cache_key: str
    fallback_text: str


def normalize_spaces(text: object) -> str:
    text = "" if text is None or pd.isna(text) else str(text)
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return text


def normalize_caption(text: object) -> str:
    if isinstance(text, (list, tuple)):
        text = " ".join(str(part) for part in text)
    return normalize_spaces(text)


def parse_marker_timecode(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()
    if not text or text == "-":
        return None

    parts = text.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    return float(text)


def collapse_split_marker_name_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().fillna("")
    columns = [str(column).strip() for column in df.columns]
    df.columns = columns

    if "Name" not in columns or "Start" not in columns:
        return df

    name_idx = columns.index("Name")
    start_idx = columns.index("Start")
    if start_idx <= name_idx + 1:
        return df

    protected_columns = {
        "OriginalName",
        "UnnormClapName",
        "NormClapName",
        "LLMExpandedName",
        DEFAULT_CAPTION_COLUMN,
    }
    if set(columns[name_idx + 1 : start_idx]) & protected_columns:
        return df

    name_parts = df.iloc[:, name_idx:start_idx].astype(str)
    df.iloc[:, name_idx] = name_parts.apply(
        lambda row: normalize_spaces(" ".join(part for part in row if str(part).strip())),
        axis=1,
    )
    keep_indices = [
        idx for idx in range(len(columns)) if not (name_idx < idx < start_idx)
    ]
    df = df.iloc[:, keep_indices]
    df.columns = [columns[idx] for idx in keep_indices]
    return df


def read_marker_csv_with_header_fallback(csv_path: Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    df.columns = [str(column).strip() for column in df.columns]

    if len(df.columns) == 1 and ";" in df.columns[0]:
        df = pd.read_csv(csv_path, dtype=str, sep=";").fillna("")
        df.columns = [str(column).strip() for column in df.columns]

    if "Name" not in df.columns and len(df.columns) >= len(BASE_MARKER_COLUMNS):
        df = pd.read_csv(csv_path, dtype=str, header=None, names=BASE_MARKER_COLUMNS).fillna("")
        df.columns = [str(column).strip() for column in df.columns]

    if "Ende" in df.columns and "End" not in df.columns:
        df = df.rename(columns={"Ende": "End"})

    return collapse_split_marker_name_columns(df)


def resolve_manifest_path(raw_path: object, resources_dir: Path) -> Path:
    candidate = Path(str(raw_path).strip())
    if candidate.is_absolute():
        return candidate
    return (resources_dir / candidate).resolve()


def load_caption_cache(cache_path: Path | None) -> dict[str, str]:
    if cache_path is None or not Path(cache_path).exists():
        return {}

    cache: dict[str, str] = {}
    with Path(cache_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(item.get("key", "")).strip()
            caption = normalize_caption(item.get("caption", ""))
            if key and caption:
                cache[key] = caption
    return cache


def append_caption_cache_entries(cache_path: Path | None, entries: Iterable[dict]) -> None:
    if cache_path is None:
        return
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def caption_cache_key(audio_path: Path, marker_id: str, start: float, end: float) -> str:
    audio_path = Path(audio_path).resolve()
    stat = audio_path.stat()
    payload = {
        "audio": str(audio_path).lower(),
        "audio_size": stat.st_size,
        "audio_mtime_ns": stat.st_mtime_ns,
        "marker_id": str(marker_id),
        "start": round(float(start), 3),
        "end": round(float(end), 3),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def insert_or_update_caption_column(
    df: pd.DataFrame,
    values: list[str],
    caption_column: str,
    insert_after: str,
) -> pd.DataFrame:
    df = df.copy()
    if caption_column in df.columns:
        df = df.drop(columns=[caption_column])

    if insert_after in df.columns:
        insert_at = list(df.columns).index(insert_after) + 1
    elif "NormClapName" in df.columns:
        insert_at = list(df.columns).index("NormClapName") + 1
    elif "Name" in df.columns:
        insert_at = list(df.columns).index("Name") + 1
    else:
        insert_at = len(df.columns)

    df.insert(insert_at, caption_column, values)
    return df


def load_clap_caption_model(use_cuda: bool):
    from msclap import CLAP

    return CLAP(version="clapcap", use_cuda=use_cuda)


def load_audio_mono(audio_path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    return audio, int(sample_rate)


def write_segment_file(
    audio: np.ndarray,
    sample_rate: int,
    task: CaptionTask,
    output_path: Path,
    min_duration_sec: float,
) -> Path:
    start_frame = max(0, int(math.floor(task.start * sample_rate)))
    end_frame = min(len(audio), int(math.ceil(task.end * sample_rate)))
    if end_frame <= start_frame:
        raise ValueError(
            f"Invalid segment frames for {task.audio_path.name} row {task.row_index}: "
            f"{task.start:.3f}-{task.end:.3f}s"
        )

    segment = audio[start_frame:end_frame]
    min_samples = max(1, int(round(min_duration_sec * sample_rate)))
    if len(segment) < min_samples:
        segment = np.pad(segment, (0, min_samples - len(segment)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, segment, sample_rate)
    return output_path


def chunked(items: list[CaptionTask], size: int) -> Iterable[list[CaptionTask]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def add_clap_captioned_names_from_manifest(
    manifest_path: str | Path,
    resources_dir: str | Path,
    caption_column: str = DEFAULT_CAPTION_COLUMN,
    insert_after: str = "LLMExpandedName",
    use_cuda: bool = True,
    batch_size: int = 8,
    overwrite: bool = False,
    cache_path: str | Path | None = None,
    segment_dir: str | Path | None = None,
    min_segment_duration_sec: float = 1.0,
    limit_files: int | None = None,
) -> pd.DataFrame:
    manifest_path = Path(manifest_path)
    resources_dir = Path(resources_dir)
    cache_path = Path(cache_path) if cache_path is not None else manifest_path.with_name(DEFAULT_CACHE_NAME)
    segment_dir = Path(segment_dir) if segment_dir is not None else manifest_path.with_name(DEFAULT_SEGMENT_DIR_NAME)

    manifest = pd.read_csv(manifest_path, dtype=str).fillna("")
    required_columns = {"audio", "csv"}
    missing_columns = required_columns - set(manifest.columns)
    if missing_columns:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing_columns)}")

    caption_cache = load_caption_cache(cache_path)
    csv_records: dict[Path, dict] = {}
    pending_tasks: list[CaptionTask] = []
    stats_by_csv: dict[Path, dict[str, int | str]] = {}

    processed_csvs: set[Path] = set()
    for _, manifest_row in manifest.iterrows():
        audio_path = resolve_manifest_path(manifest_row["audio"], resources_dir)
        csv_path = resolve_manifest_path(manifest_row["csv"], resources_dir)
        if csv_path in processed_csvs:
            continue
        if limit_files is not None and len(processed_csvs) >= limit_files:
            break

        processed_csvs.add(csv_path)
        df = read_marker_csv_with_header_fallback(csv_path)
        if "Name" not in df.columns or "Start" not in df.columns or "End" not in df.columns:
            raise ValueError(f"{csv_path} must contain Name, Start and End columns.")

        existing_values = (
            df[caption_column].astype(str).map(normalize_caption).tolist()
            if caption_column in df.columns
            else [""] * len(df)
        )
        csv_records[csv_path] = {
            "audio_path": audio_path,
            "df": df,
            "captions": existing_values,
        }
        stats_by_csv[csv_path] = {
            "csv": str(csv_path),
            "rows": len(df),
            "existing": 0,
            "cached": 0,
            "queued": 0,
            "description": 0,
            "invalid_time": 0,
            "generated": 0,
            "failed": 0,
        }

        for row_index, marker_row in df.iterrows():
            original_name = normalize_spaces(marker_row.get("Name", ""))
            if original_name.lower() == "description":
                csv_records[csv_path]["captions"][row_index] = "description"
                stats_by_csv[csv_path]["description"] += 1
                continue

            existing_caption = csv_records[csv_path]["captions"][row_index]
            if existing_caption and not overwrite:
                stats_by_csv[csv_path]["existing"] += 1
                continue

            start = parse_marker_timecode(marker_row.get("Start", ""))
            end = parse_marker_timecode(marker_row.get("End", ""))
            if start is None or end is None or end <= start:
                stats_by_csv[csv_path]["invalid_time"] += 1
                continue

            marker_id = normalize_spaces(marker_row.get("#", row_index)) or str(row_index)
            key = caption_cache_key(audio_path, marker_id, start, end)
            cached_caption = caption_cache.get(key)
            if cached_caption and not overwrite:
                csv_records[csv_path]["captions"][row_index] = cached_caption
                stats_by_csv[csv_path]["cached"] += 1
                continue

            pending_tasks.append(
                CaptionTask(
                    audio_path=audio_path,
                    csv_path=csv_path,
                    row_index=int(row_index),
                    marker_id=marker_id,
                    start=float(start),
                    end=float(end),
                    cache_key=key,
                    fallback_text=original_name,
                )
            )
            stats_by_csv[csv_path]["queued"] += 1

    if pending_tasks:
        print(
            f"Generating {len(pending_tasks)} CLAP captions with "
            f"batch_size={batch_size}, use_cuda={use_cuda}"
        )
        model = load_clap_caption_model(use_cuda=use_cuda)
        tasks_by_audio: dict[Path, list[CaptionTask]] = defaultdict(list)
        for task in pending_tasks:
            tasks_by_audio[task.audio_path].append(task)

        cache_entries: list[dict] = []
        for audio_path, audio_tasks in tqdm(list(tasks_by_audio.items()), desc="Captioning recordings"):
            audio, sample_rate = load_audio_mono(audio_path)
            for task_batch in chunked(audio_tasks, max(1, int(batch_size))):
                segment_paths: list[Path] = []
                valid_tasks: list[CaptionTask] = []
                try:
                    for task in task_batch:
                        segment_path = (
                            Path(segment_dir)
                            / f"{audio_path.stem}__r{task.row_index:04d}__{task.cache_key[:12]}.wav"
                        )
                        write_segment_file(
                            audio,
                            sample_rate,
                            task,
                            segment_path,
                            min_duration_sec=min_segment_duration_sec,
                        )
                        segment_paths.append(segment_path)
                        valid_tasks.append(task)

                    captions = model.generate_caption(audio_files=[str(path) for path in segment_paths])
                    for task, raw_caption in zip(valid_tasks, captions):
                        caption = normalize_caption(raw_caption) or task.fallback_text
                        csv_records[task.csv_path]["captions"][task.row_index] = caption
                        stats_by_csv[task.csv_path]["generated"] += 1
                        cache_entries.append(
                            {
                                "key": task.cache_key,
                                "caption": caption,
                                "audio": str(task.audio_path),
                                "csv": str(task.csv_path),
                                "marker_id": task.marker_id,
                                "start": round(task.start, 3),
                                "end": round(task.end, 3),
                            }
                        )
                except Exception:
                    for task in valid_tasks or task_batch:
                        stats_by_csv[task.csv_path]["failed"] += 1
                    raise
                finally:
                    for segment_path in segment_paths:
                        segment_path.unlink(missing_ok=True)

                if cache_entries:
                    append_caption_cache_entries(cache_path, cache_entries)
                    cache_entries.clear()

        shutil.rmtree(segment_dir, ignore_errors=True)
    else:
        print("No CLAP captions need to be generated; existing/cache values cover all rows.")

    for csv_path, record in csv_records.items():
        captions = [normalize_caption(value) for value in record["captions"]]
        df_with_captions = insert_or_update_caption_column(
            record["df"],
            captions,
            caption_column=caption_column,
            insert_after=insert_after,
        )
        df_with_captions.to_csv(csv_path, index=False)

    summary_df = pd.DataFrame(list(stats_by_csv.values()))
    if not summary_df.empty:
        totals = summary_df.drop(columns=["csv"]).sum(numeric_only=True).to_dict()
        print(json.dumps({"files": len(summary_df), **totals}, indent=2))
    return summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--resources-dir", type=Path, required=True)
    parser.add_argument("--caption-column", default=DEFAULT_CAPTION_COLUMN)
    parser.add_argument("--insert-after", default="LLMExpandedName")
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--segment-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-segment-duration-sec", type=float, default=1.0)
    parser.add_argument("--use-cuda", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-files", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    add_clap_captioned_names_from_manifest(
        manifest_path=args.manifest,
        resources_dir=args.resources_dir,
        caption_column=args.caption_column,
        insert_after=args.insert_after,
        use_cuda=args.use_cuda,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        cache_path=args.cache_path,
        segment_dir=args.segment_dir,
        min_segment_duration_sec=args.min_segment_duration_sec,
        limit_files=args.limit_files,
    )


if __name__ == "__main__":
    main()
