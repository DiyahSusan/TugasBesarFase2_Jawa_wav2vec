"""Apply the reviewed K3 spelling map to the transcript column of an annotation file.

Words are replaced one by one (koyo -> kaya, opo -> apa); everything else in the
file stays byte-for-byte the same: other columns, capitalisation of the first
letter (Suroboyo -> Surabaya), punctuation, quoting and line endings.

Every row is checked: normalising the new transcript must give exactly the same
text as normalising the old one and then applying the map, i.e. the same
transcript_norm that build_manifest.py --spelling-map produces.

    python utils/apply_spelling_map.py
    python utils/apply_spelling_map.py --input other/K3_annotation.csv --dry-run
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "utils"))

from build_manifest import apply_spelling_map, load_spelling_map
from normalize_text import APOSTROPHES, normalize_text


def split_words(text: str) -> list[str]:
    """Split into words and separators, using the same word boundaries as normalize_text."""
    parts, word = [], ""
    for char in text:
        if char.isspace() or (unicodedata.category(char).startswith("P") and char not in APOSTROPHES):
            if word:
                parts.append(word)
                word = ""
            parts.append(char)
        else:
            word += char
    if word:
        parts.append(word)
    return parts


def fix_transcript(text: str, mapping: dict[str, str]) -> str:
    output = []
    for part in split_words(text):
        new = mapping.get(part.lower())
        if new is None:
            output.append(part)
        else:
            output.append(new[:1].upper() + new[1:] if part[:1].isupper() else new)
    return "".join(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", default="annotation/K3_annotation.csv")
    parser.add_argument("--output", default=None, help="Default: overwrite --input.")
    parser.add_argument("--map", default="lexicon/k3_spelling_map.csv")
    parser.add_argument("--column", default="transcript_result")
    parser.add_argument("--dry-run", action="store_true", help="Check and report, do not write.")
    args = parser.parse_args()

    source = Path(args.input)
    raw = source.read_bytes().decode("utf-8")
    bom = "﻿" if raw.startswith("﻿") else ""
    newline = "\r\n" if "\r\n" in raw else "\n"
    rows = list(csv.reader(io.StringIO(raw[len(bom):], newline="")))
    header = rows[0]
    if args.column not in header:
        raise SystemExit(f"Column '{args.column}' not found. Columns: {header}")
    column = header.index(args.column)

    mapping = load_spelling_map(Path(args.map))
    changed = 0
    for row in rows[1:]:
        old = row[column]
        new = fix_transcript(old, mapping)
        if normalize_text(new) != apply_spelling_map(normalize_text(old), mapping):
            raise SystemExit(f"Check failed, file not written:\n  old: {old}\n  new: {new}")
        changed += new != old
        row[column] = new

    buffer = io.StringIO()
    csv.writer(buffer, lineterminator=newline).writerows(rows)
    text = buffer.getvalue()
    if not raw.endswith(("\n", "\r")):
        text = text[: -len(newline)]  # keep a missing final newline missing
    print(f"{len(mapping)} words in map, {changed} of {len(rows) - 1} transcripts changed")

    if args.dry_run:
        return
    output = Path(args.output) if args.output else source
    output.write_bytes((bom + text).encode("utf-8"))
    print(f"saved {output}")


if __name__ == "__main__":
    main()
