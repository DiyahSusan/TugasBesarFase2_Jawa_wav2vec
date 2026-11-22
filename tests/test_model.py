"""Offline tests for models/model.py using a tiny randomly initialized wav2vec2."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

from models import build_model, count_parameters, load_config, load_model
from preprocessing.collator import DataCollatorCTCWithPadding


def _save_tiny_checkpoint(path, feat_extract_norm="layer"):
    """A tiny wav2vec2 encoder without a CTC head, like a pretrained-only checkpoint."""
    config = Wav2Vec2Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(32, 32, 32),
        conv_kernel=(10, 3, 3),
        conv_stride=(5, 4, 4),     # total stride 80 samples
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        feat_extract_norm=feat_extract_norm,
        do_stable_layer_norm=feat_extract_norm == "layer",
        vocab_size=10,             # deliberately different from our vocab
    )
    Wav2Vec2ForCTC(config).save_pretrained(path)
    return path


def _tiny_config(checkpoint, **overrides):
    return load_config(checkpoint=str(checkpoint), gradient_checkpointing=False, **overrides)


def _fake_batch(processor):
    rng = np.random.default_rng(0)
    features = []
    for seconds, text in [(1.0, "aku mangan"), (0.6, "iso")]:
        audio = rng.standard_normal(int(16_000 * seconds)).astype(np.float32)
        values = processor.feature_extractor(audio, sampling_rate=16_000)["input_values"][0]
        features.append({"input_values": values, "labels": processor.tokenizer(text).input_ids})
    return DataCollatorCTCWithPadding(processor)(features)


def test_build_model_matches_vocab_and_returns_loss(tmp_path):
    checkpoint = _save_tiny_checkpoint(tmp_path / "tiny")
    model, processor = build_model(_tiny_config(checkpoint))

    assert model.config.vocab_size == len(processor.tokenizer)
    assert model.config.pad_token_id == processor.tokenizer.pad_token_id
    assert model.lm_head.out_features == len(processor.tokenizer)

    batch = _fake_batch(processor)
    assert "attention_mask" in batch  # layer-norm model -> mask required
    out = model(**batch)
    assert out.logits.shape[0] == 2
    assert out.logits.shape[-1] == len(processor.tokenizer)
    assert torch.isfinite(out.loss)


def test_group_norm_checkpoint_gets_no_attention_mask(tmp_path):
    checkpoint = _save_tiny_checkpoint(tmp_path / "tiny", feat_extract_norm="group")
    _, processor = build_model(_tiny_config(checkpoint))
    assert "attention_mask" not in _fake_batch(processor)


@pytest.mark.parametrize(
    "mode, head_only",
    [("feature_encoder", False), ("all_but_head", True), ("none", False)],
)
def test_freeze_modes(tmp_path, mode, head_only):
    checkpoint = _save_tiny_checkpoint(tmp_path / "tiny")
    model, _ = build_model(_tiny_config(checkpoint, freeze=mode))
    counts = count_parameters(model)
    head = sum(p.numel() for p in model.lm_head.parameters())

    cnn_trainable = any(p.requires_grad for p in model.wav2vec2.feature_extractor.parameters())
    assert cnn_trainable == (mode == "none")
    if head_only:
        assert counts["trainable"] == head
    else:
        assert counts["trainable"] > head


def test_invalid_freeze_mode_raises(tmp_path):
    checkpoint = _save_tiny_checkpoint(tmp_path / "tiny")
    with pytest.raises(ValueError):
        build_model(_tiny_config(checkpoint, freeze="everything"))


def test_save_and_load_roundtrip(tmp_path):
    checkpoint = _save_tiny_checkpoint(tmp_path / "tiny")
    model, processor = build_model(_tiny_config(checkpoint))
    out_dir = tmp_path / "finetuned"
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)

    loaded, loaded_processor = load_model(out_dir)
    assert not loaded.training
    assert loaded_processor.feature_extractor.return_attention_mask

    batch = _fake_batch(loaded_processor)
    model.eval()
    with torch.no_grad():
        expected = model(**batch).logits
        actual = loaded(**batch).logits
    torch.testing.assert_close(actual, expected)
