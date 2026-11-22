"""Transcribe a manifest split with any CTC checkpoint and save predictions.

Output CSV columns (contract for Anggota 5's evaluation):
    utterance_id, speaker_id, kelompok, dialek, duration_s, reference, prediction

Examples (run from the repository root):
    # Zero-shot baseline, greedy decoding
    python scripts/model/predict.py \
        --checkpoint indonesian-nlp/wav2vec2-indonesian-javanese-sundanese \
        --split test --output results/predictions/baseline_zeroshot_test.csv

    # Same model, beam search without LM
    python scripts/model/predict.py --checkpoint <ckpt> --decoder beam ...

    # Beam search + the 4-gram LM bundled with the checkpoint (WSL/Linux only)
    python scripts/model/predict.py --checkpoint <hub id> --decoder beam --lm checkpoint ...

    # Beam search + our own KenLM (WSL/Linux only)
    python scripts/model/predict.py --checkpoint <ckpt> --decoder beam \
        --lm lm/train_3gram.bin --unigrams lm/train_unigrams.txt --alpha 0.5 --beta 1.0 ...

The WER/CER printed at the end is a quick sanity check only; official numbers
come from Anggota 5's evaluation script.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from models.inference import DecodingConfig, Transcriber, checkpoint_language_model
from preprocessing.audio import load_audio_segment
from preprocessing.text import normalize_transcript


# ----------------------------------------------------------------------------
# Quick metrics (sanity check only)
# ----------------------------------------------------------------------------
def edit_distance(ref: list, hyp: list) -> int:
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i]
        for j, h in enumerate(hyp, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1]


def quick_wer_cer(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    word_err = sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps))
    char_err = sum(edit_distance(list(r), list(h)) for r, h in zip(refs, hyps))
    words = sum(len(r.split()) for r in refs)
    chars = sum(len(r) for r in refs)
    return word_err / max(words, 1), char_err / max(chars, 1)


# ----------------------------------------------------------------------------
# Reusable pieces (also used by tune_decoder.py)
# ----------------------------------------------------------------------------
def select_segments(manifest: str, split: str, group: str | None, limit: int | None) -> pd.DataFrame:
    frame = pd.read_csv(ROOT / manifest, encoding="utf-8-sig")
    frame = frame[frame["split"].astype(str).str.lower() == split]
    if group:
        frame = frame[frame["kelompok"].astype(str).str.upper() == group.upper()]
    if limit:
        frame = frame.head(limit)
    return frame.reset_index(drop=True)


def compute_logits(asr: Transcriber, frame: pd.DataFrame, batch_size: int) -> list[torch.Tensor]:
    """Run the acoustic model once; returns trimmed logits (frames, vocab) per row."""
    durations = frame["end_time"] - frame["start_time"]
    order = durations.sort_values().index.tolist()  # similar lengths -> little padding
    results: dict[int, torch.Tensor] = {}

    start = time.time()
    for batch_start in range(0, len(order), batch_size):
        indices = order[batch_start : batch_start + batch_size]
        waveforms = [
            load_audio_segment(
                ROOT / str(frame.at[i, "audio_path"]).replace("\\", "/"),
                frame.at[i, "start_time"],
                frame.at[i, "end_time"],
            )
            for i in indices
        ]
        logits, lengths = asr.logits(waveforms)
        for row, i in enumerate(indices):
            results[i] = logits[row, : lengths[row]].clone()
        done = batch_start + len(indices)
        print(f"\r  acoustic model: {done}/{len(order)} ({time.time() - start:.0f} s)", end="", flush=True)
    print()
    return [results[i] for i in range(len(frame))]


def get_logits(
    asr: Transcriber,
    frame: pd.DataFrame,
    batch_size: int,
    checkpoint: str,
    cache_path: str | None = None,
) -> list[torch.Tensor]:
    """compute_logits, optionally saved to / loaded from a .pt cache.

    Acoustic-model output depends only on checkpoint + segments, so trying
    another decoder or LM can reuse it instead of re-running the model.
    """
    cache = Path(cache_path) if cache_path else None
    ids = frame["utterance_id"].tolist()
    if cache and cache.is_file():
        saved = torch.load(cache)
        if saved["checkpoint"] != str(checkpoint) or saved["utterance_ids"] != ids:
            raise ValueError(f"{cache} was made for a different checkpoint or segment list")
        print(f"loaded cached logits from {cache}")
        return saved["logits"]

    logits = compute_logits(asr, frame, batch_size)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"checkpoint": str(checkpoint), "utterance_ids": ids, "logits": logits}, cache)
    return logits


def decode_all(asr: Transcriber, logits: list[torch.Tensor]) -> list[str]:
    return [asr.decode(item.unsqueeze(0), [item.shape[0]])[0] for item in logits]


def build_decoding(args: argparse.Namespace) -> DecodingConfig:
    if args.decoder == "greedy":
        return DecodingConfig(method="greedy")
    if args.lm == "checkpoint":
        config = checkpoint_language_model(str(args.checkpoint))
    else:
        config = DecodingConfig(method="beam", lm_path=args.lm, unigrams_path=args.unigrams)
    overrides = {k: v for k, v in {"alpha": args.alpha, "beta": args.beta}.items() if v is not None}
    return replace(config, beam_width=args.beam_width, **overrides)


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True, help="Local folder or Hugging Face Hub id")
    parser.add_argument("--processor-dir", default=None, help="Override the processor location")
    parser.add_argument("--manifest", default="derived/manifest.csv")
    parser.add_argument("--group", default=None, help="Optional filter: K3 or K7")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N segments (quick test)")
    parser.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    parser.add_argument("--beam-width", type=int, default=50)
    parser.add_argument("--lm", default=None,
                        help="KenLM .arpa/.bin path, or 'checkpoint' to use the LM bundled with a Hub model")
    parser.add_argument("--unigrams", default=None, help="Word list for the LM (one word per line)")
    parser.add_argument("--logits-cache", default=None,
                        help="Optional .pt file to save/reuse acoustic-model outputs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_common_arguments(parser)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--decoder", default="greedy", choices=["greedy", "beam"])
    parser.add_argument("--alpha", type=float, default=None, help="LM weight")
    parser.add_argument("--beta", type=float, default=None, help="Word insertion bonus")
    parser.add_argument("--output", required=True, help="CSV path for predictions")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = select_segments(args.manifest, args.split, args.group, args.limit)
    print(f"{len(frame)} segments from split={args.split} group={args.group or 'all'}")

    decoding = build_decoding(args)
    asr = Transcriber.from_pretrained(args.checkpoint, args.processor_dir, args.device, decoding)
    lm_info = f", lm={Path(decoding.lm_path).name}, alpha={decoding.alpha}, beta={decoding.beta}" if decoding.lm_path else ""
    print(f"model: {args.checkpoint} on {asr.device} | decoder: {decoding.method}{lm_info}")

    logits = get_logits(asr, frame, args.batch_size, args.checkpoint, args.logits_cache)
    start = time.time()
    texts = decode_all(asr, logits)
    print(f"  decoding: {time.time() - start:.0f} s")

    result = pd.DataFrame(
        {
            "utterance_id": frame["utterance_id"],
            "speaker_id": frame["speaker_id"],
            "kelompok": frame.get("kelompok"),
            "dialek": frame.get("dialek"),
            "duration_s": (frame["end_time"] - frame["start_time"]).round(2),
            "reference": frame["transcript_norm"].map(normalize_transcript),
            "prediction": [normalize_transcript(t) for t in texts],
        }
    )

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8")
    print(f"saved {output.relative_to(ROOT)}")

    wer, cer = quick_wer_cer(result["reference"].tolist(), result["prediction"].tolist())
    print(f"quick check -> WER {wer:.2%}  CER {cer:.2%}")
    for _, row in result.head(3).iterrows():
        print(f"- ref : {row['reference']}\n  pred: {row['prediction']}")


if __name__ == "__main__":
    main()
