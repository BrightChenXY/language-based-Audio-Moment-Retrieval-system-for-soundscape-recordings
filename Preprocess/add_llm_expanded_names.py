#!/usr/bin/env python3
"""Add conservative LLMExpandedName labels to Vogelinsel marker CSV files."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd


OPENCODES_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = OPENCODES_ROOT.parent
RESOURCES_DIR = PROJECT_ROOT / "Resources"
MANIFEST_PATH = OPENCODES_ROOT / "Preprocess" / "manifest.csv"
BACKUP_ROOT = OPENCODES_ROOT / "Preprocess" / "llm_expanded_name_backups"

TARGET_COLUMN = "LLMExpandedName"
SOURCE_COLUMN = "Name"
INSERT_AFTER_COLUMN = "NormClapName"

# These are recording-boundary annotations, not sound descriptions. Preserve
# their original wording so the text-only variant does not reinterpret them.
PROTECTED_BOUNDARY_LABELS = {
    "data recording speech",
    "data speech recording",
    "data speech recording and footsteps",
    "description",
    "end",
    "end human voice",
    "footsteps and data speech ending",
    "footsteps and final speech",
    "footsteps and speech stop data recording",
    "footsteps stop recordist speech",
    "hour of recording stop",
    "human voice, end",
    "recording cut",
    "speech data recording",
    "speech data recording and footsteps",
    "speech rec data",
    "speech recording data",
}

BANNED_NEW_WORDS = {
    "forest",
    "lake",
    "river",
    "park",
    "wetland",
    "city",
    "night",
    "morning",
    "outdoor",
    "peaceful",
    "beautiful",
    "natural",
    "busy",
    "dramatic",
    "background",
}

SOURCE_STARTERS = {
    "airplane",
    "airplanes",
    "animal",
    "bang",
    "bass",
    "bell",
    "bells",
    "bird",
    "birdcall",
    "birdcalls",
    "birds",
    "bump",
    "car",
    "chainsaw",
    "church",
    "clap",
    "claps",
    "click",
    "clicking",
    "crow",
    "dog",
    "duck",
    "ducks",
    "engine",
    "female",
    "footstep",
    "footsteps",
    "frog",
    "frogs",
    "geese",
    "goose",
    "helicopter",
    "human",
    "insect",
    "laughing",
    "male",
    "metal",
    "microphone",
    "motorbike",
    "motorcycle",
    "people",
    "plane",
    "pop",
    "road",
    "shot",
    "shots",
    "slam",
    "speech",
    "traffic",
    "train",
    "vehicle",
    "vehicles",
    "water",
    "wind",
    "wood",
}

PREFIX_MODIFIERS = {
    "aggressive",
    "background",
    "big",
    "bright",
    "close",
    "constant",
    "continuous",
    "deep",
    "distinct",
    "distant",
    "dull",
    "electronic",
    "faint",
    "female",
    "gentle",
    "group",
    "high",
    "low",
    "loud",
    "male",
    "muffled",
    "percussive",
    "pitch",
    "quiet",
    "raspy",
    "short",
    "soft",
    "strong",
    "sudden",
    "suddenly",
    "temporary",
    "unique",
    "wild",
}

PLURAL_HEADS = {
    "airplanes",
    "bells",
    "birds",
    "birdcalls",
    "claps",
    "ducks",
    "footsteps",
    "frogs",
    "geese",
    "noises",
    "people",
    "shots",
    "sounds",
    "vehicles",
    "voices",
}

ACTION_WORDS = {
    "barking",
    "beeping",
    "bubbling",
    "buzzing",
    "calling",
    "cawing",
    "chattering",
    "cheeping",
    "chirping",
    "clicking",
    "cooing",
    "coughing",
    "croaking",
    "crowing",
    "flapping",
    "fluttering",
    "honking",
    "knocking",
    "laughing",
    "moaning",
    "passing",
    "quacking",
    "recording",
    "ringing",
    "rumbling",
    "rustling",
    "screeching",
    "singing",
    "splashing",
    "squawking",
    "squeaking",
    "talking",
    "tweeting",
    "whistling",
}

REPLACEMENTS = [
    (r"\bAiprlane\b|\bAIrplane\b|\bAriplane\b|\bAiplane\b", "airplane"),
    (r"\brummble\b|\brumblng\b", "rumbling"),
    (r"\brumble\b", "rumbling"),
    (r"\bbrght\b", "bright"),
    (r"\bans\b", "and"),
    (r"\bwaer\b|\bwate\b", "water"),
    (r"\bsplahing\b|\bsplashi\b|\bsplashi\b", "splashing"),
    (r"\bwater splash\b|\bwaters splash\b", "water splashing"),
    (r"\bwater bubble\b", "water bubbling"),
    (r"\bsplash water\b", "splashing water"),
    (r"\bcaling\b", "calling"),
    (r"\bchriping\b|\bchipiing\b", "chirping"),
    (r"\bcontinuoslly\b|\bconstantlly\b", "continuously"),
    (r"\bcontiuous\b", "continuous"),
    (r"\bsuqawking\b|\bsquwaking\b|\bsquaking\b", "squawking"),
    (r"\bsqeuak\b", "squeak"),
    (r"\bskqueaking\b", "squeaking"),
    (r"\bscreecch\b|\bscrech\b", "screech"),
    (r"\bscreechs\b", "screeches"),
    (r"\bpasssimg\b", "passing"),
    (r"\bmufled\b", "muffled"),
    (r"\bcought\b", "coughing"),
    (r"\bcukoo\b", "cuckoo"),
    (r"\bcooind\b", "cooing"),
    (r"\bgooses\b", "geese"),
    (r"\bmotrobike\b", "motorbike"),
    (r"\bpercusive\b", "percussive"),
    (r"\bsyncopet\b", "syncopated"),
    (r"\bnoice\b", "noise"),
    (r"\bting\b", "ringing"),
    (r"\bclosing to microphone\b", "close to microphone"),
    (r"\bget close\b", "getting close"),
    (r"\bsounds from the road\b|\bsounds from road\b", "road sounds"),
    (r"\bData speech recording\b", "speech data recording"),
]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+", str(text).lower())


def normalize_spaces(text: str) -> str:
    text = str(text).replace(";", " ").strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+,", ",", text)
    return text


def apply_replacements(text: str) -> str:
    out = normalize_spaces(text)
    for pattern, replacement in REPLACEMENTS:
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    out = normalize_spaces(out)
    return out


def split_on_and(chunk: str) -> list[str]:
    parts = re.split(r"\s+and\s+", chunk, flags=re.IGNORECASE)
    if len(parts) <= 1:
        return [chunk]

    result = [parts[0]]
    for part in parts[1:]:
        head = words(part)[:1]
        if head and head[0] in SOURCE_STARTERS:
            result.append(part)
        else:
            result[-1] = f"{result[-1]} and {part}"
    return result


def split_source_boundaries(chunk: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9']+|[^A-Za-z0-9'\s]+", chunk)
    segments: list[list[str]] = []
    current: list[str] = []

    for token in tokens:
        if not re.match(r"[A-Za-z0-9']+$", token):
            if current:
                current[-1] = current[-1] + token
            continue

        token_l = token.lower()
        current_words = [w.lower().strip(".,") for w in current if re.search(r"[A-Za-z]", w)]
        prev_word = current_words[-1] if current_words else ""
        compound_continuation = (
            (prev_word == "church" and token_l in {"bell", "bells"})
            or (prev_word in {"human", "female", "male"} and token_l in {"voice", "voices"})
            or (prev_word == "water" and token_l in {"splash", "splashing"})
            or (prev_word == "splashing" and token_l == "water")
            or (prev_word in {"car", "engine", "bass", "wind"} and token_l == "rumbling")
        )
        connector_words = {"and", "from", "of", "the", "to", "with", "in"}
        can_start_new = (
            bool(current_words)
            and token_l in SOURCE_STARTERS
            and not compound_continuation
            and any(w not in PREFIX_MODIFIERS and w not in connector_words for w in current_words)
            and prev_word not in connector_words
        )
        if can_start_new:
            moved_prefix: list[str] = []
            movable_prefixes = {"background", "close", "distant", "faint", "loud", "muffled", "quiet", "soft"}
            while current:
                last = current[-1].lower().strip(".,")
                if last in connector_words:
                    current.pop()
                    continue
                if last in movable_prefixes:
                    moved_prefix.insert(0, current.pop())
                    continue
                break
            segments.append(current)
            current = [*moved_prefix, token]
        else:
            current.append(token)

    if current:
        segments.append(current)

    return [" ".join(seg).strip(" ,") for seg in segments if " ".join(seg).strip(" ,")]


def split_label(text: str) -> list[str]:
    chunks = [part.strip() for part in re.split(r"[,/]+", text) if part.strip()]
    segments: list[str] = []
    for chunk in chunks:
        for and_part in split_on_and(chunk):
            segments.extend(split_source_boundaries(and_part))
    return [naturalize_phrase(seg) for seg in segments if naturalize_phrase(seg)]


def naturalize_phrase(phrase: str) -> str:
    phrase = apply_replacements(phrase).lower().strip(" .")
    phrase = re.sub(r"\bchurch bells ringing distant\b", "distant church bells ringing", phrase)
    phrase = re.sub(r"\bbells ringing distant\b", "distant bells ringing", phrase)
    phrase = re.sub(r"\bbell distant\b", "distant bell", phrase)
    phrase = re.sub(r"\bengine distant\b", "distant engine", phrase)
    phrase = re.sub(r"\bbang distant\b", "distant bang", phrase)
    phrase = re.sub(r"\bshot distant\b", "distant shot", phrase)
    phrase = re.sub(r"\bcar rumbling\b", "car rumbling", phrase)
    phrase = re.sub(r"\bengine rumbling\b", "engine rumbling", phrase)
    phrase = re.sub(r"\bplane engine\b", "airplane engine", phrase)
    phrase = re.sub(r"\bairplanes turbines\b", "airplane turbines", phrase)
    phrase = re.sub(r"\bbirdcal\b", "birdcall", phrase)
    phrase = re.sub(r"\bchatterl\b", "chatter", phrase)
    phrase = re.sub(r"\bgoose caw\b", "goose cawing", phrase)
    phrase = re.sub(r"\bcrow caw\b", "crow cawing", phrase)
    phrase = re.sub(r"\bcar rumble\b", "car rumbling", phrase)
    phrase = re.sub(r"\bwind rumbling\b", "wind rumbling", phrase)
    phrase = normalize_spaces(phrase)
    return phrase


def with_indefinite_article(phrase: str) -> str:
    first = words(phrase)[:1]
    if not first:
        return phrase
    if first[0] in {"airplane", "animal", "engine", "insect"}:
        article = "an"
    else:
        article = "a"
    return f"{article} {phrase}"


def is_plural_phrase(phrase: str) -> bool:
    head = words(phrase)[:1]
    return bool(head and head[0] in PLURAL_HEADS)


def capitalize_sentence(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def format_list(items: Iterable[str]) -> str:
    items = list(items)
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def phrase_for_list(phrase: str) -> str:
    phrase_words = words(phrase)
    if not phrase_words:
        return phrase

    bare_singular_sources = {
        "airplane",
        "animal",
        "bird",
        "crow",
        "dog",
        "duck",
        "engine",
        "frog",
        "goose",
        "helicopter",
        "insect",
        "motorbike",
        "motorcycle",
        "plane",
        "shot",
        "train",
        "vehicle",
    }
    article_phrases = {"metal knock", "wood knock", "distant shot"}
    if phrase in article_phrases:
        return with_indefinite_article(phrase)
    if phrase_words[0] in bare_singular_sources and len(phrase_words) == 1:
        return with_indefinite_article(phrase)
    if phrase_words[0] == "distant" and len(phrase_words) >= 2 and phrase_words[1] in bare_singular_sources:
        return with_indefinite_article(phrase)
    return phrase


def expand_label(name: str) -> str:
    raw = normalize_spaces(name)
    if not raw or raw == ";":
        return "A sound is heard."
    if raw.casefold() in PROTECTED_BOUNDARY_LABELS:
        return raw

    corrected = apply_replacements(raw)
    segments = split_label(corrected)
    if not segments:
        return "A sound is heard."

    if len(segments) > 1:
        return f"The audio contains {format_list(phrase_for_list(seg) for seg in segments)}."

    phrase = segments[0]
    phrase_words = words(phrase)
    phrase_word_set = set(phrase_words)

    if phrase == "speech data recording":
        return "Speech data recording is heard."
    if phrase == "speech recording data":
        return "Speech recording data is heard."
    if phrase in {"road", "traffic noise"}:
        return f"{capitalize_sentence(phrase)} is heard."
    if phrase.startswith("distant church bells ringing"):
        return "Distant church bells are ringing."
    if phrase.startswith("distant bells ringing"):
        return "Distant bells are ringing."
    if phrase.startswith("church bells ringing"):
        return "Church bells are ringing."
    if phrase.startswith("bells ringing"):
        return "Bells are ringing."
    if phrase == "birds":
        return "Birds are heard."
    if phrase == "human voices":
        return "Human voices are heard."
    if phrase == "footsteps":
        return "Footsteps are heard."
    if phrase == "claps":
        return "Claps are heard."
    if phrase == "water splashing":
        return "Water splashing is heard."

    if ACTION_WORDS & phrase_word_set:
        if phrase.startswith("car honking"):
            return "A car is honking."
        if phrase.startswith("dog barking"):
            return "A dog is barking."
        if is_plural_phrase(phrase):
            return f"{capitalize_sentence(phrase)} can be heard."
        if phrase_words and phrase_words[0] in {"airplane", "helicopter", "motorbike", "motorcycle", "train", "vehicle"}:
            return f"{capitalize_sentence(with_indefinite_article(phrase))} can be heard."
        return f"{capitalize_sentence(phrase)} can be heard."

    if phrase.startswith("distant "):
        rest = phrase[len("distant ") :]
        if is_plural_phrase(rest):
            return f"Distant {rest} are heard."
        return f"{capitalize_sentence(with_indefinite_article(phrase))} is heard."

    if is_plural_phrase(phrase):
        return f"{capitalize_sentence(phrase)} are heard."

    return f"{capitalize_sentence(with_indefinite_article(phrase))} is heard."


def csv_paths_from_manifest() -> list[Path]:
    manifest = pd.read_csv(MANIFEST_PATH, dtype=str).fillna("")
    paths = []
    for rel_path in manifest["csv"]:
        path = Path(rel_path)
        if not path.is_absolute():
            path = RESOURCES_DIR / path
        paths.append(path.resolve())
    return list(dict.fromkeys(paths))


def backup_files(paths: list[Path]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = BACKUP_ROOT / stamp
    backup_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copy2(path, backup_dir / path.name)
    return backup_dir


def insert_or_replace_column(df: pd.DataFrame, values: list[str]) -> pd.DataFrame:
    out = df.copy()
    if TARGET_COLUMN in out.columns:
        out = out.drop(columns=[TARGET_COLUMN])
    if INSERT_AFTER_COLUMN in out.columns:
        insert_at = list(out.columns).index(INSERT_AFTER_COLUMN) + 1
    else:
        insert_at = list(out.columns).index(SOURCE_COLUMN) + 1
    out.insert(insert_at, TARGET_COLUMN, values)
    return out


def check_banned_words(mapping: dict[str, str]) -> list[tuple[str, str, str]]:
    violations = []
    for name, expanded in mapping.items():
        src_words = set(words(name))
        expanded_words = set(words(expanded))
        for word in sorted((expanded_words - src_words) & BANNED_NEW_WORDS):
            violations.append((name, expanded, word))
    return violations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Write CSV files. Without this flag, only preview.")
    args = parser.parse_args()

    paths = csv_paths_from_manifest()
    frames = []
    for path in paths:
        df = pd.read_csv(path, dtype=str).fillna("")
        if SOURCE_COLUMN not in df.columns:
            raise KeyError(f"{path} does not contain {SOURCE_COLUMN}")
        if INSERT_AFTER_COLUMN not in df.columns:
            raise KeyError(f"{path} does not contain {INSERT_AFTER_COLUMN}")
        frames.append((path, df))

    all_names = [name.strip() for _, df in frames for name in df[SOURCE_COLUMN].astype(str)]
    mapping = {name: expand_label(name) for name in sorted(set(all_names))}

    banned_violations = check_banned_words(mapping)
    if banned_violations:
        print("Banned-word violations:")
        for name, expanded, word in banned_violations[:50]:
            print(json.dumps({"word": word, "Name": name, TARGET_COLUMN: expanded}, ensure_ascii=False))
        raise SystemExit(f"Found {len(banned_violations)} banned-word violations.")

    if args.apply:
        backup_dir = backup_files(paths)
        print(f"Backed up {len(paths)} CSV files to: {backup_dir}")

    output_frames = []
    for path, df in frames:
        before = df.copy()
        values = [mapping[str(name).strip()] for name in df[SOURCE_COLUMN]]
        out = insert_or_replace_column(df, values)

        if args.apply:
            out.to_csv(path, index=False)
            reread = pd.read_csv(path, dtype=str).fillna("")
            compare_cols = [col for col in before.columns if col in reread.columns and col != TARGET_COLUMN]
            if not before[compare_cols].reset_index(drop=True).equals(reread[compare_cols].reset_index(drop=True)):
                raise RuntimeError(f"Non-target column values changed while writing {path}")
        output_frames.append(out[[SOURCE_COLUMN, INSERT_AFTER_COLUMN, TARGET_COLUMN]])

    combined = pd.concat(output_frames, ignore_index=True)

    consistency = combined.groupby(SOURCE_COLUMN)[TARGET_COLUMN].nunique()
    inconsistent = consistency[consistency > 1]
    if not inconsistent.empty:
        raise RuntimeError(f"Repeated Name values are inconsistent: {inconsistent.head().to_dict()}")

    print(json.dumps({
        "csv_files": len(paths),
        "rows": int(len(combined)),
        "unique_names": int(len(mapping)),
        "applied": bool(args.apply),
        "repeated_name_consistency": "ok",
        "banned_new_scene_words": "ok",
    }, indent=2))
    print(combined.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
