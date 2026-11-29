
from pathlib import Path
import sys
import math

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
BATCH_SIZE = 2


def main():
    processor = Wav2Vec2Processor.from_pretrained(
        str(PROCESSOR_PATH)
    )

    collator = DataCollatorCTCWithPadding(
        processor=processor
    )

    all_passed = True

    for group in GROUPS:
        for split in SPLITS:

            dataset = Wav2Vec2SpeechDataset(
                root_dir=PROJECT_ROOT,
                manifest_path=MANIFEST,
                split=split,
                processor=processor,
                group=group,
            )

            loader = DataLoader(
                dataset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0,
                collate_fn=collator,
            )

            total_batches = 0
            total_samples = 0
            batch_errors = []

            for batch_index, batch in enumerate(loader):

                input_values = batch["input_values"]
                labels = batch["labels"]

                # Periksa dimensi tensor
                if input_values.ndim != 2:
                    batch_errors.append(
                        f"Batch {batch_index}: input_values bukan 2D"
                    )

                if labels.ndim != 2:
                    batch_errors.append(
                        f"Batch {batch_index}: labels bukan 2D"
                    )

                # Periksa waveform
                if not torch.isfinite(input_values).all():
                    batch_errors.append(
                        f"Batch {batch_index}: waveform invalid"
                    )

                # Periksa label tidak kosong
                valid_labels = (labels != -100).sum(dim=1)

                if (valid_labels == 0).any():
                    batch_errors.append(
                        f"Batch {batch_index}: label kosong"
                    )

                # Periksa token UNK
                unk_count = (
                    labels == processor.tokenizer.unk_token_id
                ).sum().item()

                if unk_count > 0:
                    batch_errors.append(
                        f"Batch {batch_index}: ditemukan {unk_count} UNK"
                    )

                # Periksa jumlah sampel dalam batch
                if input_values.shape[0] != labels.shape[0]:
                    batch_errors.append(
                        f"Batch {batch_index}: jumlah audio dan label berbeda"
                    )

                total_batches += 1
                total_samples += input_values.shape[0]

            # Validasi jumlah batch dan sampel
            expected_batches = math.ceil(
                len(dataset) / BATCH_SIZE
            )

            if total_samples != len(dataset):
                batch_errors.append(
                    "Jumlah sampel yang diproses tidak sesuai dataset"
                )

            if total_batches != expected_batches:
                batch_errors.append(
                    "Jumlah batch tidak sesuai perhitungan"
                )

            status = "PASS" if not batch_errors else "FAIL"

            print(
                f"{group} {split} | "
                f"Samples: {total_samples} | "
                f"Batches: {total_batches} | "
                f"{status}"
            )

            if batch_errors:
                all_passed = False

                for error in batch_errors:
                    print("  ERROR:", error)

    print("\n=== HASIL AKHIR ===")
    print("STATUS:", "LULUS" if all_passed else "GAGAL")


if __name__ == "__main__":
    main()
