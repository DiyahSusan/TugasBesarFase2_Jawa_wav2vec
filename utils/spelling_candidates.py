"""List K3 words whose spelling may need to follow K7's convention.

K3 transcripts often write "o" for the [ɔ] sound (koyo, opo, dino), while K7
uses standard Javanese spelling with "a" (kaya, apa, dina). K3 also rarely
writes "dh"/"th". This script only PROPOSES changes; native speakers review the
output and fill in the `keputusan` column. Nothing in annotation/ is modified.

Candidates come from two sources:
    k7     : a variant of the K3 word (o->a, d->dh, t->th) occurs in K7.
    aturan : no K7 evidence, but the word ends in an open "o"; the trailing run
             of "o" vowels is rewritten to "a" (suroboyo -> surabaya). Lower
             confidence: many such words are correct as they are (loro, foto).
    lainnya: frequent K3 words with "o" that K7 rarely or never uses (koyok,
             isok), without a proposal. Reviewers may write ganti:<word>.

    python utils/spelling_candidates.py
    python utils/spelling_candidates.py --output lexicon/k3_spelling_candidates.csv
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "utils"))

from normalize_text import normalize_text  # same normalization as build_manifest.py

VOWELS = set("aiueoéè")
MAX_VARIANT_POSITIONS = 10  # 2^10 variants per word at most
OTHER_MIN_FREQ = 3          # "lainnya": seen at least this often in K3 ...
OTHER_K3_TO_K7_RATIO = 3    # ... and more than 3x as often as in K7

# Pairs already known to be different words, not spelling variants. Shown to
# reviewers as a hint; the decision is still theirs.
KNOWN_DIFFERENT_WORDS = {
    ("onok", "anak"): "onok = 'ada' (Arekan), anak = 'child'",
    ("dolan", "dalan"): "dolan = 'play', dalan = 'road'",
    ("loro", "lara"): "loro = 'two', lara = 'sick'",
    ("ojok", "ajak"): "ojok = 'don't' (Arekan), ajak = 'invite'",
    ("rawon", "rawan"): "rawon = dish name, rawan = 'vulnerable'",
    ("kon", "kan"): "kon/koen = 'you' (Arekan)",
    ("tok", "tak"): "tok = 'only', tak = 'I (prefix)/not'",
    ("kono", "kana"): "kono = 'there', kana = 'over there'",
}


def load_texts(path: Path, text_column: str, file_column: str, segment_column: str) -> list[dict]:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    rows = []
    for _, row in frame.iterrows():
        rows.append({
            "text": normalize_text(row[text_column]),
            "where": f"{row[file_column]}#{row[segment_column]}",
        })
    return rows


def k7_variants(word: str):
    """All spellings reachable by o->a, d->dh, t->th on any subset of positions."""
    positions = [
        i for i, char in enumerate(word)
        if char == "o" or (char in "dt" and word[i + 1 : i + 2] != "h")
    ]
    if len(positions) > MAX_VARIANT_POSITIONS:
        return
    for size in range(1, len(positions) + 1):
        for chosen in itertools.combinations(positions, size):
            chars = list(word)
            for i in chosen:
                chars[i] = "a" if word[i] == "o" else word[i] + "h"
            yield "".join(chars)


def rule_variant(word: str) -> str | None:
    """Rewrite the trailing run of "o" vowels to "a" if the word ends in an open "o"."""
    if len(word) < 2 or not word.endswith("o") or not re.fullmatch(r"[a-zéè']+", word):
        return None
    chars = list(word)
    for i in range(len(chars) - 1, -1, -1):
        if chars[i] not in VOWELS:
            continue
        if chars[i] != "o":
            break
        chars[i] = "a"
    return "".join(chars)


def example(rows: list[dict], word: str, width: int = 90) -> tuple[str, str]:
    """First utterance containing the word, trimmed around it."""
    for row in rows:
        tokens = row["text"].split()
        if word in tokens:
            text = row["text"]
            start = max(0, text.find(f" {word} ") - width // 2) if len(text) > width else 0
            snippet = text[start : start + width]
            return ("..." if start else "") + snippet + ("..." if start + width < len(text) else ""), row["where"]
    return "", ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--k3", default="annotation/K3_annotation.csv")
    parser.add_argument("--k7", default="annotation/K7_annotation.csv")
    parser.add_argument("--output", default="lexicon/k3_spelling_candidates.csv")
    args = parser.parse_args()

    k3_rows = load_texts(ROOT / args.k3, "transcript_result", "file_name", "segment")
    k7_rows = load_texts(ROOT / args.k7, "Transkrip", "File", "Seg")
    k3 = Counter(token for row in k3_rows for token in row["text"].split())
    k7 = Counter(token for row in k7_rows for token in row["text"].split())

    candidates = []
    for word, freq in k3.items():
        found = [(k7[v], v) for v in k7_variants(word) if v in k7]
        if found:
            k7_freq, proposal = max(found)
            source = "k7"
        elif word not in k7 and (proposal := rule_variant(word)) and proposal != word:
            k7_freq, source = 0, "aturan"
        elif "o" in word and freq >= OTHER_MIN_FREQ and freq > OTHER_K3_TO_K7_RATIO * k7[word]:
            proposal, k7_freq, source = "", 0, "lainnya"
        else:
            continue

        hints = []
        if (word, proposal) in KNOWN_DIFFERENT_WORDS:
            hints.append("kemungkinan beda kata: " + KNOWN_DIFFERENT_WORDS[(word, proposal)])
        if source == "k7" and k7[word] >= k7_freq:
            relation = "sama seringnya dengan" if k7[word] == k7_freq else "lebih sering dari"
            hints.append(f"K7 juga memakai '{word}' ({k7[word]}x), {relation} usulan")
        snippet, where = example(k3_rows, word)
        candidates.append({
            "kata_k3": word,
            "usulan": proposal,
            "sumber": source,
            "frek_k3": freq,
            "frek_k7_usulan": k7_freq,
            "frek_k7_kata_k3": k7[word],
            "contoh_k3": snippet,
            "lokasi_contoh": where,
            "catatan_awal": "; ".join(hints),
            "keputusan": "",          # reviewer: ya / tidak / ganti:<kata>
            "catatan_reviewer": "",
        })

    table = pd.DataFrame(candidates)
    table["_order"] = table["sumber"].map({"k7": 0, "aturan": 1, "lainnya": 2})
    table = table.sort_values(["_order", "frek_k3", "kata_k3"], ascending=[True, False, True]).drop(columns="_order")

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows è/é correctly

    total_k3 = sum(k3.values())
    for source, part in table.groupby("sumber", sort=False):
        print(f"{source:7s}: {len(part):4d} words, {part['frek_k3'].sum():5d} tokens "
              f"({part['frek_k3'].sum() / total_k3:.1%} of {total_k3} K3 tokens)")
    print(f"saved {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
