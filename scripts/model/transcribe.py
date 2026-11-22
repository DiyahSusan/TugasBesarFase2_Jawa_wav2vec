"""Demo: transcribe audio files or dataset utterances and print the result.

Run from the repository root.

    # Any audio file (any length, sample rate, mono/stereo; WAV/FLAC/OGG/MP3)
    python scripts/model/transcribe.py rekaman.wav --checkpoint <ckpt>

    # Several files, beam search + LM (LM needs WSL/Linux)
    python scripts/model/transcribe.py a.wav b.wav --checkpoint <ckpt> \
        --decoder beam --lm lm/train_3gram.bin --unigrams lm/train_3gram.unigrams.txt --alpha 0.5 --beta 2.0

    # Utterances from the manifest, shown next to the reference transcript
    python scripts/model/transcribe.py --utterance-id K7_S01_T01_..._000000_004800 --checkpoint <ckpt>
    python scripts/model/transcribe.py --random 3 --split test --checkpoint <ckpt>

<ckpt> is a local fine-tuned folder or a Hub id, for example
indonesian-nlp/wav2vec2-indonesian-javanese-sundanese (zero-shot baseline).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "model"))
sys.path.insert(0, str(ROOT))

import pandas as pd

from models.inference import SAMPLE_RATE, Transcriber, load_audio_file
from predict import build_decoding, quick_wer_cer
from preprocessing.audio import load_audio_segment
from preprocessing.text import normalize_transcript


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe audio with a wav2vec 2.0 CTC model.")
    parser.add_argument("audio", nargs="*", help="Audio file(s) to transcribe")
    parser.add_argument("--checkpoint", required=True, help="Local folder or Hugging Face Hub id")
    parser.add_argument("--processor-dir", default=None)
    parser.add_argument("--device", default=None, help="cpu / cuda (default: auto)")

    demo = parser.add_argument_group("dataset utterances (shows the reference too)")
    demo.add_argument("--utterance-id", nargs="*", default=[], help="utterance_id(s) from the manifest")
    demo.add_argument("--random", type=int, default=0, help="Pick N random utterances from --split")
    demo.add_argument("--split", default="test", choices=["train", "val", "test"])
    demo.add_argument("--seed", type=int, default=None, help="Random seed for --random")
    demo.add_argument("--manifest", default="derived/manifest.csv")

    decoding = parser.add_argument_group("decoding")
    decoding.add_argument("--decoder", default="greedy", choices=["greedy", "beam"])
    decoding.add_argument("--beam-width", type=int, default=50)
    decoding.add_argument("--lm", default=None, help="KenLM file, or 'checkpoint' for a Hub model's bundled LM")
    decoding.add_argument("--unigrams", default=None)
    decoding.add_argument("--alpha", type=float, default=None)
    decoding.add_argument("--beta", type=float, default=None)

    chunking = parser.add_argument_group("long audio")
    chunking.add_argument("--chunk-s", type=float, default=20.0, help="Window length in seconds")
    chunking.add_argument("--stride-s", type=float, default=2.0, help="Overlap on each side in seconds")

    args = parser.parse_args()
    if not (args.audio or args.utterance_id or args.random):
        parser.error("give audio file(s), --utterance-id, or --random N")
    return args


def pick_utterances(args: argparse.Namespace) -> pd.DataFrame:
    frame = pd.read_csv(ROOT / args.manifest, encoding="utf-8-sig")
    chosen = []
    if args.utterance_id:
        found = frame[frame["utterance_id"].isin(args.utterance_id)]
        missing = set(args.utterance_id) - set(found["utterance_id"])
        if missing:
            raise SystemExit(f"utterance_id not in manifest: {sorted(missing)}")
        chosen.append(found)
    if args.random:
        pool = frame[frame["split"].astype(str).str.lower() == args.split]
        chosen.append(pool.sample(n=min(args.random, len(pool)), random_state=args.seed))
    return pd.concat(chosen).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    decoding = build_decoding(args)
    print(f"loading {args.checkpoint} ...")
    asr = Transcriber.from_pretrained(args.checkpoint, args.processor_dir, args.device, decoding)
    lm = f" + LM {Path(decoding.lm_path).name}" if decoding.lm_path else ""
    print(f"device: {asr.device} | decoder: {decoding.method}{lm}\n")
    chunking = {"chunk_s": args.chunk_s, "stride_s": args.stride_s}

    for path in args.audio:
        waveform = load_audio_file(path)
        start = time.time()
        text = asr.transcribe_long(waveform, **chunking)
        print(f"[{path}] {len(waveform) / SAMPLE_RATE:.1f} s audio, {time.time() - start:.1f} s")
        print(f"  {text}\n")

    if args.utterance_id or args.random:
        for _, row in pick_utterances(args).iterrows():
            waveform = load_audio_segment(
                ROOT / str(row["audio_path"]).replace("\\", "/"), row["start_time"], row["end_time"]
            )
            reference = normalize_transcript(row["transcript_norm"])
            prediction = normalize_transcript(asr.transcribe_long(waveform, **chunking))
            wer, cer = quick_wer_cer([reference], [prediction])
            print(f"[{row['utterance_id']}] {row['speaker_id']}, {row.get('dialek', '-')}, "
                  f"{len(waveform) / SAMPLE_RATE:.1f} s")
            print(f"  ref : {reference}")
            print(f"  pred: {prediction}")
            print(f"  WER {wer:.1%}  CER {cer:.1%}\n")


if __name__ == "__main__":
    main()
