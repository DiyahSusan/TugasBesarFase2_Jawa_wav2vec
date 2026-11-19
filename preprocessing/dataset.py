from __future__ import annotations

from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from .audio import EXPECTED_SAMPLE_RATE, load_audio_segment


REQUIRED_COLUMNS = {
    "utterance_id",
    "audio_path",
    "start_time",
    "end_time",
    "transcript_norm",
    "speaker_id",
    "split",
}


class Wav2Vec2SpeechDataset(Dataset):
    """Lazy dataset that slices original WAV files using manifest timestamps."""

    def __init__(
        self,
        root_dir: str | Path,
        manifest_path: str | Path,
        split: str,
        processor,
        group: str | None = None,
        sampling_rate: int = EXPECTED_SAMPLE_RATE,
    ) -> None:
        self.root_dir = Path(root_dir)
        manifest_path = Path(manifest_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest tidak ditemukan: {manifest_path}")

        frame = pd.read_csv(manifest_path, encoding="utf-8-sig")
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"Kolom manifest tidak ditemukan: {sorted(missing)}")

        normalized_split = split.lower()
        if normalized_split == "validation":
            normalized_split = "val"
        frame["_split_norm"] = frame["split"].astype(str).str.lower().replace(
            {"validation": "val", "training": "train"}
        )
        frame = frame[frame["_split_norm"] == normalized_split]

        if group is not None:
            if "kelompok" not in frame.columns:
                raise ValueError("Kolom 'kelompok' tidak tersedia untuk filter group.")
            frame = frame[frame["kelompok"].astype(str).str.upper() == group.upper()]

        if frame.empty:
            raise ValueError(f"Tidak ada data untuk split={split}, group={group}.")
        if frame["transcript_norm"].isna().any():
            raise ValueError("Manifest memiliki transcript_norm kosong.")
        if frame["transcript_norm"].astype(str).str.strip().eq("").any():
            raise ValueError("Manifest memiliki transcript_norm kosong.")

        self.frame = frame.reset_index(drop=True)
        self.processor = processor
        self.sampling_rate = sampling_rate

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        audio_path = self.root_dir / str(row["audio_path"]).replace("\\", "/")
        waveform = load_audio_segment(
            audio_path=audio_path,
            start_time=row["start_time"],
            end_time=row["end_time"],
            expected_sample_rate=self.sampling_rate,
        )

        audio_inputs = self.processor.feature_extractor(
            waveform,
            sampling_rate=self.sampling_rate,
        )
        input_values = audio_inputs["input_values"][0]
        labels = self.processor.tokenizer(str(row["transcript_norm"])).input_ids

        return {
            "input_values": input_values,
            "labels": labels,
            "utterance_id": str(row["utterance_id"]),
            "speaker_id": str(row["speaker_id"]),
            "transcript": str(row["transcript_norm"]),
        }
