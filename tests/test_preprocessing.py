from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from preprocessing.audio import load_audio_segment
from preprocessing.text import normalize_transcript
from preprocessing.tokenizer import build_vocab


def test_normalize_transcript_matches_shared_convention():
    assert normalize_transcript("  AKU   AREP, MANGAN! ") == "aku arep mangan"
    assert normalize_transcript("'ndak") == "'ndak"
    assert normalize_transcript("angka 2") == "angka 2"
    assert normalize_transcript(None) == ""


def test_load_audio_segment_returns_requested_slice(tmp_path):
    sample_rate = 16_000
    waveform = np.linspace(-0.5, 0.5, sample_rate * 2, dtype=np.float32)
    path = tmp_path / "sample.wav"
    sf.write(path, waveform, sample_rate, subtype="PCM_16")

    segment = load_audio_segment(path, 0.5, 1.0)
    assert segment.dtype == np.float32
    assert segment.ndim == 1
    assert len(segment) == 8_000


def test_load_audio_segment_rejects_wrong_sample_rate(tmp_path):
    path = tmp_path / "wrong_sr.wav"
    sf.write(path, np.zeros(8_000, dtype=np.float32), 8_000, subtype="PCM_16")
    with pytest.raises(ValueError, match="Sample rate"):
        load_audio_segment(path, 0.0, 0.5)


def test_load_audio_segment_rejects_stereo(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.zeros((8_000, 2), dtype=np.float32), 16_000, subtype="PCM_16")
    with pytest.raises(ValueError, match="mono"):
        load_audio_segment(path, 0.0, 0.5)


def test_build_vocab_contains_ctc_tokens_and_supported_chars(tmp_path):
    manifest = pd.DataFrame({
        "split": ["train", "val"],
        "transcript_norm": ["aku arep mangan èndah", "angka 2"],
        "kelompok": ["K3", "K3"],
    })
    manifest_path = tmp_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    vocab_path = build_vocab(manifest_path, tmp_path / "processor", group="K3")
    with vocab_path.open(encoding="utf-8") as file:
        vocab = json.load(file)
    assert "|" in vocab
    assert "[UNK]" in vocab
    assert "[PAD]" in vocab
    assert "2" in vocab
    assert "a" in vocab
    assert "è" in vocab
