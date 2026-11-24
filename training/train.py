"""Fine-tune wav2vec 2.0 + CTC with the Hugging Face Trainer (Anggota 4).

Run from the repository root:
    # Default run from training/config.yaml
    python training/train.py

    # Override any config value from the command line
    python training/train.py --run-name lr3e-4 --set training.learning_rate=3e-4

    # Linear-probe baseline: train only lm_head
    python training/train.py --run-name probe --set model.overrides.freeze=all_but_head \
        --set training.learning_rate=1e-3

    # Continue an interrupted run from its last checkpoint
    python training/train.py --run-name lr3e-4 --resume

Output in <output_root>/<run_name>/:
    model + processor      best checkpoint (lowest val WER), loadable with
                           models.load_model or Transcriber.from_pretrained
    checkpoint-*/          per-epoch checkpoints for resuming (see save_total_limit)
    config_resolved.yaml   full config, library versions and data sizes
    log_history.jsonl      every Trainer log entry (loss, learning rate, metrics)
    epoch_metrics.csv      one row per epoch: train loss, val loss, val WER/CER
    eval_samples.txt       a few validation predictions after each evaluation
    summary.json           best result; also appended as one row to results_csv
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import transformers
import yaml
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_pt_utils import LengthGroupedSampler
from transformers.trainer_utils import get_last_checkpoint

from models import build_model, count_parameters, load_config
from preprocessing.collator import DataCollatorCTCWithPadding
from preprocessing.dataset import Wav2Vec2SpeechDataset
# Same quick metric as Anggota 3's predict.py, so validation numbers are comparable.
# Switch to Anggota 5's evaluation module once it exists.
from scripts.model.predict import quick_wer_cer

DEFAULT_CONFIG = ROOT / "training" / "config.yaml"
SAMPLE_RATE = 16_000

# The rest of this script relies on these values, so the config may not change them.
FIXED_TRAINING_ARGS = {
    "eval_strategy": "epoch",
    "save_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "wer",
    "greater_is_better": False,
    "remove_unused_columns": False,
    "report_to": "none",
}

TOP_LEVEL_KEYS = {
    "run_name", "output_root", "results_csv", "seed",
    "early_stopping_patience", "data", "model", "training",
}
DATA_KEYS = {
    "root_dir", "manifest", "train_split", "eval_split", "group",
    "max_train_samples", "max_eval_samples",
}


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def coerce_numbers(value):
    """Turn numeric strings into numbers.

    PyYAML follows YAML 1.1, which reads ``3e-4`` (no decimal point) as a
    string. TrainingArguments would then reject the learning rate.
    """
    if isinstance(value, dict):
        return {key: coerce_numbers(item) for key, item in value.items()}
    if isinstance(value, str) and _NUMBER.match(value.strip()):
        text = value.strip()
        return float(text) if any(c in text for c in ".eE") else int(text)
    return value


def apply_override(config: dict, item: str) -> None:
    """Apply one ``--set`` override, e.g. ``training.learning_rate=3e-4``."""
    key, sep, raw = item.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
    *parents, leaf = key.strip().split(".")
    node = config
    for part in parents:
        if node.get(part) is None:
            node[part] = {}
        node = node[part]
        if not isinstance(node, dict):
            raise ValueError(f"{part!r} in {key!r} is not a nested section of the config")
    node[leaf] = yaml.safe_load(raw)


def validate_config(config: dict) -> None:
    """Reject unknown keys, so a typo fails loudly instead of being ignored.

    Typos inside ``training`` are already rejected by TrainingArguments.
    """
    unknown = set(config) - TOP_LEVEL_KEYS
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    unknown = set(config.get("data") or {}) - DATA_KEYS
    if unknown:
        raise ValueError(f"Unknown data.* keys: {sorted(unknown)}")
    fixed = set(config.get("training") or {}) & (set(FIXED_TRAINING_ARGS) | {"output_dir", "seed"})
    if fixed:
        raise ValueError(
            f"{sorted(fixed)} are set by train.py (seed and output folder come from the "
            "top-level seed/output_root/run_name), remove them from the training section"
        )


def build_config(args: argparse.Namespace) -> dict:
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for item in args.set:
        apply_override(config, item)
    if args.run_name:
        config["run_name"] = args.run_name
    if args.output_root:
        config["output_root"] = args.output_root
    validate_config(config)
    return coerce_numbers(config)


def repo_path(path: str | Path) -> Path:
    """Relative paths are taken from the repository root, not the working directory."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_split(data_cfg: dict, split: str, processor, max_samples: int | None, seed: int):
    dataset = Wav2Vec2SpeechDataset(
        root_dir=repo_path(data_cfg.get("root_dir", ".")),
        manifest_path=repo_path(data_cfg["manifest"]),
        split=split,
        processor=processor,
        group=data_cfg.get("group"),
    )
    if max_samples and max_samples < len(dataset):
        # Small random subset for sanity checks; `frame` is the dataset's slice of the manifest.
        dataset.frame = dataset.frame.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    return dataset


def sample_lengths(dataset) -> list[int]:
    """Length of every utterance in samples, from the timestamps (no audio is read)."""
    frame = dataset.frame
    seconds = frame["end_time"].astype(float) - frame["start_time"].astype(float)
    return (seconds * SAMPLE_RATE).round().astype(int).tolist()


def check_speaker_independent(train_ds, eval_ds) -> None:
    overlap = set(train_ds.frame["speaker_id"]) & set(eval_ds.frame["speaker_id"])
    if overlap:
        raise ValueError(f"Speakers appear in both train and eval: {sorted(overlap)}")


def describe_data(dataset) -> dict:
    return {
        "segments": len(dataset),
        "minutes": round(sum(sample_lengths(dataset)) / SAMPLE_RATE / 60, 1),
        "speakers": sorted(dataset.frame["speaker_id"].unique().tolist()),
    }


# ----------------------------------------------------------------------------
# Trainer, metrics and logging
# ----------------------------------------------------------------------------
class CTCTrainer(Trainer):
    """Trainer with two small changes for CTC: a cheaper length sampler and greedy eval output."""

    def __init__(self, *args, train_lengths: list[int] | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.train_lengths = train_lengths

    def _get_train_sampler(self, train_dataset=None):
        # The default sampler finds utterance lengths by loading every audio file.
        # The lengths are already known from the manifest, so pass them directly.
        if self.args.train_sampling_strategy == "group_by_length" and self.train_lengths:
            return LengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                lengths=self.train_lengths,
            )
        return super()._get_train_sampler(train_dataset)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        loss, logits, labels = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        if logits is None:
            return loss, logits, labels
        if isinstance(logits, tuple):
            logits = logits[0]

        # Keep only argmax ids (greedy decoding) instead of full logits to save memory.
        pred_ids = logits.argmax(dim=-1)
        # Frames that belong to padding become blank, so short utterances in a padded
        # batch do not get stray characters at the end (same idea as greedy_decode).
        mask = inputs.get("attention_mask")
        if mask is not None:
            n_frames = self.model._get_feat_extract_output_lengths(mask.sum(-1))
            positions = torch.arange(pred_ids.shape[1], device=pred_ids.device)
            pred_ids = pred_ids.masked_fill(
                positions[None, :] >= n_frames[:, None], self.model.config.pad_token_id
            )
        return loss, pred_ids, labels


def make_compute_metrics(processor, samples_path: Path, n_examples: int = 3):
    """Build the compute_metrics callback: val WER/CER plus a few example predictions."""
    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id
    counter = {"n": 0}

    def compute_metrics(pred) -> dict:
        # Trainer fills -100 when it concatenates batches of different lengths.
        pred_ids = np.where(pred.predictions == -100, pad_id, pred.predictions)
        label_ids = np.where(pred.label_ids == -100, pad_id, pred.label_ids)

        hyps = tokenizer.batch_decode(pred_ids)                      # CTC rules: merge repeats, drop blanks
        refs = tokenizer.batch_decode(label_ids, group_tokens=False)  # labels are not merged ("ll" stays "ll")
        wer, cer = quick_wer_cer(refs, hyps)

        counter["n"] += 1
        with samples_path.open("a", encoding="utf-8") as handle:
            handle.write(f"=== evaluation {counter['n']}  WER={wer:.4f}  CER={cer:.4f}\n")
            for ref, hyp in list(zip(refs, hyps))[:n_examples]:
                handle.write(f"REF: {ref}\nHYP: {hyp}\n")
            handle.write("\n")
        return {"wer": wer, "cer": cer}

    return compute_metrics


class JsonlLogger(TrainerCallback):
    """Append every Trainer log entry to a file right away, so logs survive a Colab disconnect."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        record = {"time": datetime.now().isoformat(timespec="seconds"),
                  "step": state.global_step, "epoch": state.epoch, **logs}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def epoch_table(log_history: list[dict]) -> list[dict]:
    """One row per evaluation, with the last train loss and LR logged before it."""
    rows, last_loss, last_lr = [], None, None
    for entry in log_history:
        if "loss" in entry:
            last_loss, last_lr = entry["loss"], entry.get("learning_rate")
        if "eval_wer" in entry:
            rows.append({
                "epoch": round(entry["epoch"], 2),
                "step": entry["step"],
                "train_loss": last_loss,
                "learning_rate": last_lr,
                "eval_loss": entry.get("eval_loss"),
                "eval_wer": entry["eval_wer"],
                "eval_cer": entry["eval_cer"],
            })
    return rows


def write_csv(path: Path, rows: list[dict], append: bool = False) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or not append
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------
# Run folder and reproducibility info
# ----------------------------------------------------------------------------
def prepare_run_dir(run_dir: Path, resume: bool) -> str | None:
    """Return the checkpoint to resume from, or None for a new run."""
    if resume:
        last = get_last_checkpoint(str(run_dir)) if run_dir.is_dir() else None
        if last is None:
            raise SystemExit(f"No checkpoint to resume from in {run_dir}")
        return last
    if run_dir.is_dir() and any(run_dir.iterdir()):
        raise SystemExit(
            f"{run_dir} already contains a run. Use --resume to continue it, "
            "or another --run-name so the old results are not overwritten."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    return None


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def describe_environment(args: TrainingArguments) -> dict:
    n_gpu = torch.cuda.device_count()
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),   # TorchVersion is not a plain str, yaml cannot dump it
        "transformers": str(transformers.__version__),
        "git_commit": git_commit(),
        "device": torch.cuda.get_device_name(0) if n_gpu else "cpu",
        "n_gpu": n_gpu,
        # Trainer uses every visible GPU (2x T4 on Kaggle), which multiplies the batch.
        "effective_batch_size": args.train_batch_size * args.gradient_accumulation_steps,
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--run-name", help="Run name, also the name of the output folder")
    parser.add_argument("--output-root", help="Parent folder for runs, e.g. a Google Drive folder")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a config value, e.g. training.learning_rate=3e-4 (repeatable)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the last checkpoint in the run folder")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    config = build_config(args)
    run_dir = repo_path(config["output_root"]) / config["run_name"]
    resume_from = prepare_run_dir(run_dir, args.resume)
    set_seed(config["seed"])

    # Model + processor from Anggota 3. The returned processor has attention_mask
    # switched on for XLS-R, so the dataset and collator must use this one.
    model_cfg = load_config(repo_path(config["model"]["config"]), **(config["model"].get("overrides") or {}))
    model, processor = build_model(model_cfg)

    data_cfg = config["data"]
    train_ds = load_split(data_cfg, data_cfg["train_split"], processor, data_cfg.get("max_train_samples"), config["seed"])
    eval_ds = load_split(data_cfg, data_cfg["eval_split"], processor, data_cfg.get("max_eval_samples"), config["seed"])
    check_speaker_independent(train_ds, eval_ds)

    training_cfg = dict(config["training"])
    if training_cfg.get("fp16") and not torch.cuda.is_available():
        print("warning: CUDA not available, fp16 disabled")
        training_cfg["fp16"] = False
    training_args = TrainingArguments(
        output_dir=str(run_dir), seed=config["seed"], **FIXED_TRAINING_ARGS, **training_cfg
    )

    callbacks = [JsonlLogger(run_dir / "log_history.jsonl")]
    if config.get("early_stopping_patience"):
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=config["early_stopping_patience"]))

    trainer = CTCTrainer(
        model=model,
        args=training_args,
        data_collator=DataCollatorCTCWithPadding(processor),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=processor,   # saved into every checkpoint
        compute_metrics=make_compute_metrics(processor, run_dir / "eval_samples.txt"),
        callbacks=callbacks,
        train_lengths=sample_lengths(train_ds),
    )

    run_info = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "resumed_from": resume_from,
        "model_config": model_cfg,
        "parameters": count_parameters(model),
        "train_data": describe_data(train_ds),
        "eval_data": describe_data(eval_ds),
        "environment": describe_environment(training_args),
    }
    # A resumed run keeps the original file and writes its own next to it.
    resolved_name = "config_resolved.yaml" if resume_from is None else "config_resolved_resume.yaml"
    with (run_dir / resolved_name).open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"config": config, "run_info": run_info}, handle, sort_keys=False, allow_unicode=True)

    env = run_info["environment"]
    print(f"run         : {run_dir}")
    print(f"train / eval: {run_info['train_data']['segments']} / {run_info['eval_data']['segments']} segments")
    print(f"parameters  : {run_info['parameters']['trainable']:,} trainable of {run_info['parameters']['total']:,}")
    print(f"device      : {env['device']} (n_gpu={env['n_gpu']}), effective batch {env['effective_batch_size']}")

    train_result = trainer.train(resume_from_checkpoint=resume_from)
    # With load_best_model_at_end=True the model in memory is now the lowest-WER one.
    trainer.save_model(str(run_dir))

    rows = epoch_table(trainer.state.log_history)
    write_csv(run_dir / "epoch_metrics.csv", rows)
    best = min(rows, key=lambda row: row["eval_wer"]) if rows else {}

    summary = {
        "finished": datetime.now().isoformat(timespec="seconds"),
        "run_name": config["run_name"],
        "checkpoint": model_cfg["checkpoint"],
        "freeze": model_cfg.get("freeze"),
        "learning_rate": training_args.learning_rate,
        "num_train_epochs": training_args.num_train_epochs,
        "effective_batch_size": env["effective_batch_size"],
        "warmup_steps": training_args.warmup_steps,
        "seed": config["seed"],
        "train_segments": len(train_ds),
        "epochs_run": rows[-1]["epoch"] if rows else None,
        "best_epoch": best.get("epoch"),
        "best_val_wer": best.get("eval_wer"),
        "best_val_cer": best.get("eval_cer"),
        "final_train_loss": round(train_result.training_loss, 4),
        "runtime_min": round(train_result.metrics.get("train_runtime", 0) / 60, 1),
        "device": env["device"],
        "git_commit": env["git_commit"],
        "run_dir": str(run_dir),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    write_csv(repo_path(config["results_csv"]), [summary], append=True)

    print(f"done -> best val WER {summary['best_val_wer']} at epoch {summary['best_epoch']}, saved {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
