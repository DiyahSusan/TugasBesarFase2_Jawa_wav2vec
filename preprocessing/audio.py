from __future__ import annotations
from pathlib import Path
import numpy as np
import soundfile as sf
import warnings

EXPECTED_SAMPLE_RATE = 16_000


def load_audio_segment(
    audio_path: str | Path,
    start_time: float,
    end_time: float,
    expected_sample_rate: int = EXPECTED_SAMPLE_RATE,
) -> np.ndarray:
    """Load one timestamped utterance from a mono WAV file as float32.

    The function intentionally does not resample or silently downmix audio.
    Dataset files are expected to have been standardized to 16 kHz, mono,
    PCM-16 before this pipeline is used. Invalid files raise a clear error.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio tidak ditemukan: {path}")

    try:
        start = float(start_time)
        end = float(end_time)
    except (TypeError, ValueError) as exc:
        raise ValueError("start_time dan end_time harus berupa angka.") from exc

    if not np.isfinite(start) or not np.isfinite(end):
        raise ValueError("Timestamp harus berupa angka finite.")
    if start < 0 or end <= start:
        raise ValueError(f"Rentang timestamp tidak valid: start={start}, end={end}.")

    with sf.SoundFile(str(path), mode="r") as audio_file:
        if audio_file.samplerate != expected_sample_rate:
            raise ValueError(
                f"Sample rate {audio_file.samplerate} Hz pada {path}, "
                f"seharusnya {expected_sample_rate} Hz. Resampling tidak "
                "dilakukan otomatis; perbaiki file sumber terlebih dahulu."
            )
        if audio_file.channels != 1:
            raise ValueError(
                f"Audio memiliki {audio_file.channels} channel, seharusnya mono (1): {path}"
            )

        start_frame = int(round(start * expected_sample_rate))
        end_frame = int(round(end * expected_sample_rate))
        total_frames = len(audio_file)
        
        duration = total_frames / expected_sample_rate

        if start_frame >= total_frames:
            raise ValueError(
                f"start_time berada di luar durasi audio "
                f"({duration:.3f}s): {path}"
            )

        if end_frame > total_frames:
            overrun = (end_frame - total_frames) / expected_sample_rate

            if overrun <= 0.05:
                warnings.warn(
                    f"Timestamp akhir melebihi durasi audio sebesar "
                    f"{overrun:.3f}s. end_time disesuaikan dengan "
                    f"durasi aktual {duration:.3f}s: {path}"
                )
                end_frame = total_frames
            else:
                raise ValueError(
                    f"end_time ({end:.3f}s) melewati durasi audio "
                    f"({duration:.3f}s) dengan selisih {overrun:.3f}s: {path}"
                )

        if end_frame <= start_frame:
            raise ValueError(
                "Segmen terlalu pendek setelah dikonversi ke frame audio."
            )

        audio_file.seek(start_frame)
        waveform = audio_file.read(
            frames=end_frame - start_frame,
            dtype="float32",
            always_2d=False,
        )

    if waveform.ndim != 1:
        raise ValueError(f"Waveform harus mono/1D, tetapi shape={waveform.shape}.")
    if waveform.size == 0:
        raise ValueError(f"Segmen audio kosong: {path} [{start:.3f}, {end:.3f}].")
    if not np.isfinite(waveform).all():
        raise ValueError(f"Waveform mengandung NaN atau infinity: {path}")

    return np.asarray(waveform, dtype=np.float32)
