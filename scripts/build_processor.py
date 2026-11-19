from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.tokenizer import build_vocab, create_processor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Membangun character vocabulary dan Wav2Vec2Processor CTC."
    )
    parser.add_argument("--manifest", required=True, help="Path ke derived/manifest.csv")
    parser.add_argument("--output", default="artifacts/wav2vec2_processor")
    parser.add_argument("--group", default=None, choices=["K3", "K7"],
                        help="Opsional. Default menggunakan korpus gabungan K3+K7.")
    parser.add_argument("--sampling-rate", type=int, default=16000)
    parser.add_argument("--return-attention-mask", action="store_true",
                        help="Aktifkan hanya jika konfigurasi checkpoint membutuhkannya.")
    args = parser.parse_args()

    output_dir = Path(args.output)
    vocab_path = build_vocab(
        manifest_path=args.manifest,
        output_dir=output_dir,
        group=args.group,
    )
    create_processor(
        vocab_path=vocab_path,
        output_dir=output_dir,
        sampling_rate=args.sampling_rate,
        return_attention_mask=args.return_attention_mask,
    )
    print(f"Vocabulary : {vocab_path}")
    print(f"Processor  : {output_dir}")


if __name__ == "__main__":
    main()
