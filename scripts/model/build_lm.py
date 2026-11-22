"""Build a KenLM n-gram language model from TRAIN-split transcripts (WSL/Linux).

Only the train split is used by default: putting validation or test sentences
in the LM would leak the answers into decoding.

    python scripts/model/build_lm.py --order 3
    python scripts/model/build_lm.py --order 3 --extra-text external/jv_wiki.txt --name train_wiki_3gram

Outputs (in lm/):
    <name>.corpus.txt   normalized training sentences, one per line
    <name>.arpa         n-gram model in text format
    <name>.bin          binary version (faster to load)
    <name>.unigrams.txt word list given to pyctcdecode

Requires KenLM's ``lmplz`` and ``build_binary`` (built in ~/kenlm/build/bin).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from preprocessing.text import normalize_transcript

DEFAULT_KENLM_BIN = Path.home() / "kenlm" / "build" / "bin"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a KenLM n-gram LM from train transcripts.")
    parser.add_argument("--manifest", default="derived/manifest.csv")
    parser.add_argument("--order", type=int, default=3, help="n-gram order (3 = trigram)")
    parser.add_argument("--extra-text", nargs="*", default=[],
                        help="Optional extra plain-text files (one sentence per line), e.g. Javanese Wikipedia")
    parser.add_argument("--name", default=None, help="Output file prefix (default: train_<order>gram)")
    parser.add_argument("--output-dir", default="lm")
    parser.add_argument("--kenlm-bin", default=str(DEFAULT_KENLM_BIN))
    args = parser.parse_args()

    name = args.name or f"train_{args.order}gram"
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(ROOT / args.manifest, encoding="utf-8-sig")
    train = frame[frame["split"].astype(str).str.lower() == "train"]
    sentences = [normalize_transcript(t) for t in train["transcript_norm"]]
    print(f"train sentences: {len(sentences)}")

    for path in args.extra_text:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        extra = [normalize_transcript(line) for line in lines]
        sentences += extra
        print(f"extra text {path}: {len(extra)} lines")

    sentences = [s for s in sentences if s]
    corpus = out_dir / f"{name}.corpus.txt"
    corpus.write_text("\n".join(sentences) + "\n", encoding="utf-8")

    words = sorted({w for s in sentences for w in s.split()})
    (out_dir / f"{name}.unigrams.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"words: {sum(len(s.split()) for s in sentences)} tokens, {len(words)} unique")

    kenlm_bin = Path(args.kenlm_bin)
    arpa = out_dir / f"{name}.arpa"
    binary = out_dir / f"{name}.bin"
    with open(corpus, "rb") as source, open(arpa, "wb") as target:
        # --discount_fallback: needed for small corpora where Kneser-Ney
        # discount estimation would otherwise fail.
        subprocess.run(
            [str(kenlm_bin / "lmplz"), "-o", str(args.order), "--discount_fallback"],
            stdin=source, stdout=target, check=True,
        )
    subprocess.run([str(kenlm_bin / "build_binary"), str(arpa), str(binary)], check=True)
    print(f"saved {binary.relative_to(ROOT)} and {arpa.name}")


if __name__ == "__main__":
    main()
