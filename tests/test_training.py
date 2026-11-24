"""Offline tests for training/train.py using a tiny random wav2vec2 and synthetic audio."""

from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml
from transformers import EvalPrediction

from models import build_model, load_model
from tests.test_model import _save_tiny_checkpoint, _tiny_config
from training.train import (
    ROOT,
    apply_override,
    coerce_numbers,
    epoch_table,
    main,
    make_compute_metrics,
    validate_config,
)

TEXTS = ["aku mangan", "iso", "kowe lunga", "sega", "dina iki", "apik"]


def _write_corpus(root):
    """Two train speakers, one val speaker; each WAV holds two timestamped segments."""
    rng = np.random.default_rng(0)
    rows = []
    for index, (speaker, split) in enumerate([("K3_S01", "train"), ("K3_S02", "train"), ("K3_S03", "val")]):
        path = root / "audio" / f"{speaker}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, 0.1 * rng.standard_normal(32_000).astype(np.float32), 16_000, subtype="PCM_16")
        for segment, (start, end) in enumerate([(0.0, 0.9), (1.0, 1.6 + 0.2 * index)]):
            rows.append({
                "utterance_id": f"{speaker}_{segment}",
                "audio_path": f"audio/{speaker}.wav",
                "start_time": start,
                "end_time": end,
                "transcript_norm": TEXTS[2 * index + segment],
                "speaker_id": speaker,
                "split": split,
                "kelompok": "K3",
            })
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def _write_config(tmp_path):
    checkpoint = _save_tiny_checkpoint(tmp_path / "tiny")
    manifest = _write_corpus(tmp_path)
    config = {
        "run_name": "smoke",
        "output_root": str(tmp_path / "runs"),
        "results_csv": str(tmp_path / "experiments.csv"),
        "seed": 0,
        "data": {"root_dir": str(tmp_path), "manifest": str(manifest),
                 "train_split": "train", "eval_split": "val"},
        "model": {"config": str(ROOT / "models" / "config.yaml"),
                  "overrides": {"checkpoint": str(checkpoint), "gradient_checkpointing": False}},
        "training": {
            "learning_rate": "1e-3",           # string on purpose: must be coerced
            "num_train_epochs": 2,
            "per_device_train_batch_size": 2,
            "per_device_eval_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "train_sampling_strategy": "group_by_length",
            "warmup_steps": 0.1,
            "optim": "adamw_torch",
            "logging_steps": 1,
            "save_total_limit": 2,
            "fp16": True,                      # must be switched off on CPU
            "use_cpu": True,
            "dataloader_num_workers": 0,
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_apply_override_creates_nested_keys_and_coerces_numbers():
    config = {"training": {"learning_rate": 1e-4}, "model": {"overrides": None}}
    apply_override(config, "training.learning_rate=3e-4")
    apply_override(config, "model.overrides.freeze=all_but_head")
    config = coerce_numbers(config)
    assert config["training"]["learning_rate"] == pytest.approx(3e-4)
    assert config["model"]["overrides"] == {"freeze": "all_but_head"}
    with pytest.raises(ValueError):
        apply_override(config, "training.learning_rate")


@pytest.mark.parametrize("config", [
    {"lerning_rate": 1},
    {"data": {"manfest": "x.csv"}},
    {"training": {"eval_strategy": "steps"}},
    {"training": {"seed": 1}},
])
def test_validate_config_rejects_typos_and_fixed_keys(config):
    with pytest.raises(ValueError):
        validate_config(config)


def test_compute_metrics_applies_ctc_rules_and_ignores_padding(tmp_path):
    _, processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    tok = processor.tokenizer
    ids = lambda chars: [tok.convert_tokens_to_ids(c) for c in chars]
    blank = tok.pad_token_id

    # "aku iso": repeated frames, blanks, and -100 padding from batch concatenation
    pred = ids("aa") + [blank] + ids("kuu|i") + [blank] + ids("sso") + [-100, -100]
    label = ids("aku|iso") + [-100] * 6
    # "mangan": the double letter is separated by a blank, so it must survive
    pred2 = ids("mma") + [blank] + ids("ngga") + [blank] + ids("n") + [-100] * 4
    label2 = ids("mangan") + [-100] * 7

    metrics = make_compute_metrics(processor, tmp_path / "samples.txt")(
        EvalPrediction(predictions=np.array([pred, pred2]), label_ids=np.array([label, label2]))
    )
    assert metrics == {"wer": 0.0, "cer": 0.0}
    assert "REF: aku iso" in (tmp_path / "samples.txt").read_text(encoding="utf-8")


def test_epoch_table_pairs_eval_with_last_train_loss():
    history = [
        {"loss": 5.0, "learning_rate": 1e-4, "epoch": 0.5, "step": 1},
        {"loss": 4.0, "learning_rate": 2e-4, "epoch": 1.0, "step": 2},
        {"eval_loss": 3.0, "eval_wer": 1.0, "eval_cer": 0.9, "epoch": 1.0, "step": 2},
    ]
    assert epoch_table(history) == [{
        "epoch": 1.0, "step": 2, "train_loss": 4.0, "learning_rate": 2e-4,
        "eval_loss": 3.0, "eval_wer": 1.0, "eval_cer": 0.9,
    }]


def test_training_run_saves_loadable_model_logs_and_resumes(tmp_path):
    config = _write_config(tmp_path)
    run_dir = main(["--config", str(config)])

    # Best model + processor at the run root, loadable by Anggota 3's loader
    model, processor = load_model(run_dir)
    assert model.config.vocab_size == len(processor.tokenizer)
    assert processor.feature_extractor.return_attention_mask

    with (run_dir / "epoch_metrics.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["learning_rate"] == pytest.approx(1e-3)
    assert summary["train_segments"] == 4
    assert (run_dir / "log_history.jsonl").stat().st_size > 0
    assert (run_dir / "config_resolved.yaml").is_file()

    # Same run name without --resume must not overwrite the finished run
    with pytest.raises(SystemExit):
        main(["--config", str(config)])

    # Resume and extend to 3 epochs
    main(["--config", str(config), "--resume", "--set", "training.num_train_epochs=3"])
    with (run_dir / "epoch_metrics.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    with (tmp_path / "experiments.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2
