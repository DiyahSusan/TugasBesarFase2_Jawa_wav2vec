"""Offline tests for models/inference.py."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
import torch

from models import build_model
from models.inference import (
    DecodingConfig,
    Transcriber,
    ctc_labels,
    greedy_decode,
    load_audio_file,
    resample,
)
from tests.test_model import _save_tiny_checkpoint, _tiny_config


def _ids(processor, tokens: list[str]) -> list[int]:
    return [processor.tokenizer.convert_tokens_to_ids(t) for t in tokens]


def _one_hot_logits(ids: list[int], vocab: int) -> torch.Tensor:
    logits = torch.full((len(ids), vocab), -10.0)
    logits[torch.arange(len(ids)), torch.tensor(ids)] = 10.0
    return logits


def test_greedy_decode_applies_ctc_rules(tmp_path):
    _, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    vocab = len(processor.tokenizer)
    frames = ["h", "h", "[PAD]", "a", "l", "l", "[PAD]", "l", "o", "|", "|", "k", "u"]
    logits = _one_hot_logits(_ids(processor, frames), vocab).unsqueeze(0)

    # repeats merged, blank removed, "l [PAD] l" keeps both l's, "|" -> space
    assert greedy_decode(logits, [len(frames)], processor) == ["hallo ku"]


def test_greedy_decode_trims_padding_frames(tmp_path):
    _, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    vocab = len(processor.tokenizer)
    frames = ["i", "s", "o", "x", "x", "x"]  # last 3 frames belong to padding
    logits = _one_hot_logits(_ids(processor, frames), vocab).unsqueeze(0)
    assert greedy_decode(logits, [3], processor) == ["iso"]


def test_ctc_labels_maps_blank_and_delimiter(tmp_path):
    _, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    vocab = len(processor.tokenizer)
    labels = ctc_labels(processor, vocab)
    assert len(labels) == vocab
    assert labels[processor.tokenizer.pad_token_id] == ""
    assert labels[processor.tokenizer.convert_tokens_to_ids("|")] == " "
    assert labels[processor.tokenizer.convert_tokens_to_ids("a")] == "a"


def test_beam_without_lm_matches_greedy_on_confident_logits(tmp_path):
    pytest.importorskip("pyctcdecode")
    model, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    asr = Transcriber(model, processor, device="cpu", decoding=DecodingConfig(method="beam", beam_width=8))
    vocab = model.config.vocab_size
    frames = ["a", "k", "u", "[PAD]", "|", "m", "a", "[PAD]", "a", "n"]
    logits = _one_hot_logits(_ids(processor, frames), vocab).unsqueeze(0)

    assert asr.decode(logits, [len(frames)]) == ["aku maan"]
    asr.set_decoding(DecodingConfig(method="greedy"))
    assert asr.decode(logits, [len(frames)]) == ["aku maan"]


def test_invalid_decoding_method_raises():
    with pytest.raises(ValueError):
        DecodingConfig(method="sampling")


def _dominant_frequency(waveform: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(waveform))
    return np.fft.rfftfreq(len(waveform), 1 / rate)[spectrum.argmax()]


def test_resample_keeps_length_ratio_and_pitch():
    rate = 44_100
    t = np.arange(rate * 2) / rate
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    out = resample(tone, rate, 16_000)
    assert out.dtype == np.float32
    assert len(out) == 32_000
    assert abs(_dominant_frequency(out, 16_000) - 440) < 1
    assert abs(np.abs(out).max() - 1.0) < 0.05  # amplitude preserved


def test_resample_removes_frequencies_above_new_nyquist():
    rate = 48_000
    t = np.arange(rate) / rate
    high = np.sin(2 * np.pi * 12_000 * t)  # above 8 kHz Nyquist of 16 kHz
    assert np.abs(resample(high, rate, 16_000)).max() < 1e-3


def test_load_audio_file_downmixes_and_resamples(tmp_path):
    rate = 48_000
    t = np.arange(rate) / rate
    left = 0.5 * np.sin(2 * np.pi * 300 * t)
    stereo = np.stack([left, left], axis=1).astype(np.float32)
    path = tmp_path / "stereo_48k.wav"
    sf.write(path, stereo, rate)

    audio = load_audio_file(path)
    assert audio.ndim == 1 and len(audio) == 16_000
    assert abs(_dominant_frequency(audio, 16_000) - 300) < 1


def test_long_logits_short_audio_is_a_single_pass(tmp_path):
    model, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    asr = Transcriber(model, processor, device="cpu")
    audio = np.random.default_rng(1).standard_normal(16_000).astype(np.float32)
    logits, lengths = asr.logits([audio])
    torch.testing.assert_close(asr.long_logits(audio, chunk_s=2.0, stride_s=0.5), logits[0, : lengths[0]])


def test_long_logits_chunks_cover_audio_once(tmp_path):
    model, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    asr = Transcriber(model, processor, device="cpu")
    audio = np.random.default_rng(2).standard_normal(16_000 * 7 + 1234).astype(np.float32)

    full_logits, full_lengths = asr.logits([audio])
    chunked = asr.long_logits(audio, chunk_s=2.0, stride_s=0.5, batch_size=3)
    # Same number of frames as one full pass, up to rounding at each border.
    assert abs(chunked.shape[0] - full_lengths[0]) <= 8
    assert isinstance(asr.transcribe_long(audio, chunk_s=2.0, stride_s=0.5), str)


def test_long_logits_rejects_bad_chunking(tmp_path):
    model, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    asr = Transcriber(model, processor, device="cpu")
    with pytest.raises(ValueError):
        asr.long_logits(np.zeros(16_000 * 5, dtype=np.float32), chunk_s=2.0, stride_s=1.0)


def test_transcriber_batch_matches_single(tmp_path):
    model, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    asr = Transcriber(model, processor, device="cpu")
    rng = np.random.default_rng(0)
    short = rng.standard_normal(8_000).astype(np.float32)
    long = rng.standard_normal(16_000).astype(np.float32)

    batch_logits, lengths = asr.logits([short, long])
    single_logits, single_len = asr.logits([short])
    assert lengths[0] == single_len[0] < lengths[1]
    torch.testing.assert_close(
        batch_logits[0, : lengths[0]], single_logits[0, : single_len[0]], atol=1e-4, rtol=1e-4
    )

    assert isinstance(asr.transcribe(short), str)
    assert len(asr.transcribe([short, long])) == 2
