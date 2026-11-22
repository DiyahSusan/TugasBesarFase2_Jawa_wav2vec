"""Compare decoding methods and tune LM weights (alpha, beta) on the VALIDATION split.

The acoustic model runs once; every decoding setting reuses the same logits.
Never tune on the test split: pick alpha/beta here, then run predict.py on test.

    # Baseline model with its bundled LM (WSL/Linux)
    python scripts/model/tune_decoder.py \
        --checkpoint indonesian-nlp/wav2vec2-indonesian-javanese-sundanese --lm checkpoint \
        --output results/decoding/baseline_val_grid.csv

    # Our model with our LM
    python scripts/model/tune_decoder.py --checkpoint checkpoints/run1 \
        --lm lm/train_3gram.bin --unigrams lm/train_3gram.unigrams.txt \
        --output results/decoding/run1_val_grid.csv

Without --lm only greedy vs beam (no LM) is compared, which also works on Windows.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "model"))
sys.path.insert(0, str(ROOT))

import pandas as pd

from models.inference import DecodingConfig, Transcriber, checkpoint_language_model
from predict import add_common_arguments, decode_all, get_logits, quick_wer_cer, select_segments
from preprocessing.text import normalize_transcript


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune CTC decoding on the validation split.")
    add_common_arguments(parser)
    parser.add_argument("--split", default="val", choices=["val"],
                        help="Fixed to val on purpose: tuning on test would leak.")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    parser.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--output", required=True, help="CSV with one row per setting")
    args = parser.parse_args()

    frame = select_segments(args.manifest, args.split, args.group, args.limit)
    refs = [normalize_transcript(t) for t in frame["transcript_norm"]]
    print(f"{len(frame)} segments from split={args.split}")

    asr = Transcriber.from_pretrained(args.checkpoint, args.processor_dir, args.device)

    logits = get_logits(asr, frame, args.batch_size, args.checkpoint, args.logits_cache)

    settings: list[tuple[str, DecodingConfig]] = [
        ("greedy", DecodingConfig(method="greedy")),
        ("beam", DecodingConfig(method="beam", beam_width=args.beam_width)),
    ]
    if args.lm:
        if args.lm == "checkpoint":
            lm_config = checkpoint_language_model(str(args.checkpoint))
            print(f"bundled LM tuned values: alpha={lm_config.alpha}, beta={lm_config.beta}")
        else:
            lm_config = DecodingConfig(method="beam", lm_path=args.lm, unigrams_path=args.unigrams)
        lm_config = replace(lm_config, beam_width=args.beam_width)
        for alpha in args.alphas:
            for beta in args.betas:
                settings.append(("beam+lm", replace(lm_config, alpha=alpha, beta=beta)))

    rows = []
    for label, config in settings:
        start = time.time()
        asr.set_decoding(config)
        hyps = [normalize_transcript(t) for t in decode_all(asr, logits)]
        wer, cer = quick_wer_cer(refs, hyps)
        row = {
            "decoder": label,
            "alpha": config.alpha if config.lm_path else None,
            "beta": config.beta if config.lm_path else None,
            "beam_width": config.beam_width if config.method == "beam" else None,
            "wer": round(wer, 4),
            "cer": round(cer, 4),
            "seconds": round(time.time() - start, 1),
        }
        rows.append(row)
        extra = f" alpha={row['alpha']} beta={row['beta']}" if config.lm_path else ""
        print(f"{label:8s}{extra:24s} WER {wer:6.2%}  CER {cer:6.2%}  ({row['seconds']} s)")

    table = pd.DataFrame(rows)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    best = table.sort_values(["wer", "cer"]).iloc[0]
    print(f"\nsaved {output.relative_to(ROOT)}")
    print(f"best on {args.split}: {best.to_dict()}")


if __name__ == "__main__":
    main()
