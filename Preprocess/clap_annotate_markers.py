"""
Create CLAP-friendly marker CSVs without overwriting the original annotations.

The safest baseline follows the CLAP paper prompt template:
    "This is a sound of {annotation}."

The optional normalization pass only applies conservative typo and phrase fixes
that preserve the original sound entities.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path


BASE_COLUMNS = ["#", "Name", "Start", "End", "Length"]


TYPO_FIXES = [
    (r"\bbrds\b", "birds"),
    (r"\blitle\b", "little"),
    (r"\bgooses\b", "geese"),
    (r"\bsquaking\b", "squawking"),
    (r"\bsquacking\b", "squawking"),
    (r"\bflappig\b", "flapping"),
    (r"\brumblng\b", "rumbling"),
    (r"\brummble\b", "rumble"),
    (r"\bcukoo\b", "cuckoo"),
    (r"\bmotercycle\b", "motorcycle"),
    (r"\bhiting\b", "hitting"),
]


EXACT_REWRITES = {
    "water splash": "water splashing",
    "church bells": "church bells ringing",
    "distant church bells": "distant church bells ringing",
    "distant church bells ting": "distant church bells ringing",
    "distant bells ting": "distant bells ringing",
    "bells ting distant": "distant bells ringing",
    "crow caw": "a crow cawing",
    "crow croak": "a crow croaking",
    "dog bark": "a dog barking",
    "wild gooses": "wild geese",
    "footsteps human passing": "human footsteps passing",
    "footsteps human": "human footsteps",
    "human voices": "human voices",
    "human voice": "a human voice",
    "boom reverb muffled deep": "a deep, muffled reverberant boom",
}


def normalize_spaces(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return text


def conservative_normalize(text: str) -> str:
    text = normalize_spaces(text)
    lowered = text.lower()

    for pattern, replacement in TYPO_FIXES:
        lowered = re.sub(pattern, replacement, lowered, flags=re.IGNORECASE)

    lowered = normalize_spaces(lowered)
    if lowered in EXACT_REWRITES:
        return EXACT_REWRITES[lowered]

    lowered = re.sub(r"\bvehicle from road\b", "vehicle from the road", lowered)
    lowered = re.sub(r"\bvehicles from road\b", "vehicles from the road", lowered)
    lowered = re.sub(r"\bvehicles sounds\b", "vehicle sounds", lowered)
    lowered = re.sub(r"\bairplane deep\b", "a deep airplane sound", lowered)
    lowered = re.sub(r"\bdata speech recording\b", "speech data recording", lowered)
    lowered = re.sub(r"\bbells ting\b", "bells ringing", lowered)
    lowered = re.sub(r"\bchurch bells ting\b", "church bells ringing", lowered)
    return normalize_spaces(lowered)


def clap_prompt(annotation: str, normalize: bool) -> str:
    annotation = conservative_normalize(annotation) if normalize else normalize_spaces(annotation)
    if not annotation:
        return ""
    annotation = annotation.rstrip(".")
    return f"This is a sound of {annotation}."


def read_marker_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        return BASE_COLUMNS[:], []

    first = [cell.strip() for cell in rows[0]]
    has_header = len(first) >= 5 and first[:5] == BASE_COLUMNS
    fieldnames = first if has_header else BASE_COLUMNS[:]
    data_rows = rows[1:] if has_header else rows

    records: list[dict[str, str]] = []
    for raw in data_rows:
        if not raw or not any(cell.strip() for cell in raw):
            continue
        padded = raw + [""] * max(0, len(fieldnames) - len(raw))
        records.append(dict(zip(fieldnames, padded)))

    return fieldnames, records


def write_marker_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def convert_file(src: Path, dst: Path, normalize: bool) -> Counter:
    fieldnames, rows = read_marker_csv(src)
    if "OriginalName" not in fieldnames:
        fieldnames.append("OriginalName")

    stats = Counter(rows=0, changed=0, description=0)
    for row in rows:
        original = normalize_spaces(row.get("OriginalName") or row.get("Name", ""))
        if original.lower() == "description":
            new_name = original
            stats["description"] += 1
        else:
            new_name = clap_prompt(original, normalize=normalize)
        row["OriginalName"] = original
        row["Name"] = new_name
        stats["rows"] += 1
        if new_name != original:
            stats["changed"] += 1

    write_marker_csv(dst, fieldnames, rows)
    return stats


def write_mapping(input_dir: Path, output_path: Path, normalize: bool) -> None:
    names: Counter[str] = Counter()
    for src in sorted(input_dir.glob("*.csv")):
        _, rows = read_marker_csv(src)
        for row in rows:
            name = normalize_spaces(row.get("Name", ""))
            if name:
                names[name] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["count", "OriginalName", "ClapName"])
        for name, count in names.most_common():
            clap_name = name if name.lower() == "description" else clap_prompt(name, normalize=normalize)
            writer.writerow([count, name, clap_name])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Apply conservative spelling and phrase normalization before adding the CLAP prompt.",
    )
    parser.add_argument(
        "--mapping-csv",
        type=Path,
        help="Optional review table of unique original annotations and generated CLAP prompts.",
    )
    args = parser.parse_args()

    total = Counter()
    for src in sorted(args.input_dir.glob("*.csv")):
        dst = args.output_dir / src.name
        stats = convert_file(src, dst, normalize=args.normalize)
        total.update(stats)
        print(f"{src.name}: {stats['rows']} rows -> {dst}")

    if args.mapping_csv:
        write_mapping(args.input_dir, args.mapping_csv, normalize=args.normalize)
        print(f"mapping -> {args.mapping_csv}")

    print(
        "total: "
        f"{total['rows']} rows, {total['changed']} rewritten, "
        f"{total['description']} description rows"
    )


if __name__ == "__main__":
    main()
