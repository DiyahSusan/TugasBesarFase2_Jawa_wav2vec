
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Processor

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.dataset import Wav2Vec2SpeechDataset
from preprocessing.collator import DataCollatorCTCWithPadding


MANIFEST = PROJECT_ROOT / "derived" / "manifest.csv"
PROCESSOR_PATH = PROJECT_ROOT / "artifacts" / "wav2vec2_processor"

GROUPS = ["K3", "K7"]
SPLITS = ["train", "val", "test"]


def main():
    processor = Wav2Vec2Processor.from_pretrained(
        str(PROCESSOR_PATH)
    )

    collator = DataCollatorCTCWithPadding(
        processor=processor
    )

    results = []

    for group in GROUPS:
        for split in SPLITS:

            print(f"\nMemeriksa {group} - {split}")

            dataset = Wav2Vec2SpeechDataset(
                root_dir=PROJECT_ROOT,
                manifest_path=MANIFEST,
                split=split,
                processor=processor,
                group=group,
            )

            total_unk = 0
            mismatches = 0
            invalid_waveforms = 0

            # Periksa seluruh sampel
            for i in range(len(dataset)):
                item = dataset[i]

                labels = item["labels"]
                transcript = item["transcript"]

                decoded = processor.tokenizer.decode(
                    labels,
                    group_tokens=False
                )

                if decoded != transcript:
                    mismatches += 1

                    if mismatches <= 3:
                        print(
                            "MISMATCH:",
                            item["utterance_id"]
                        )
                        print("Asli  :", transcript)
                        print("Decode:", decoded)

                total_unk += labels.count(
                    processor.tokenizer.unk_token_id
                )

                waveform = torch.as_tensor(
                    item["input_values"]
                )

                if not torch.isfinite(waveform).all():
                    invalid_waveforms += 1

            # Periksa batch pertama
            loader = DataLoader(
                dataset,
                batch_size=2,
                shuffle=False,
                num_workers=0,
                collate_fn=collator,
            )

            batch = next(iter(loader))

            result = {
                "group": group,
                "split": split,
                "samples": len(dataset),
                "UNK": total_unk,
                "mismatch": mismatches,
                "invalid_waveforms": invalid_waveforms,
                "batch_shape": tuple(
                    batch["input_values"].shape
                ),
            }

            results.append(result)

            print("Samples :", len(dataset))
            print("UNK     :", total_unk)
            print("Mismatch:", mismatches)
            print("Invalid :", invalid_waveforms)
            print("Batch   :", batch["input_values"].shape)

    print("\n=== RINGKASAN ===")

    for result in results:
        print(result)

    failed = any(
        r["UNK"] > 0
        or r["mismatch"] > 0
        or r["invalid_waveforms"] > 0
        for r in results
    )

    print(
        "\nSTATUS:",
        "PERLU PERBAIKAN" if failed else "LULUS"
    )


if __name__ == "__main__":
    main()
