"""wav2vec 2.0 + CTC model wrapper (Anggota 3).

Interface for the training module (Anggota 4):

    from models import build_model, load_config
    model, processor = build_model(load_config())
    out = model(input_values=..., attention_mask=..., labels=...)
    out.loss, out.logits   # logits: (batch, frames, vocab)

Interface for inference/evaluation (Anggota 3, 5):

    model, processor = load_model("path/to/checkpoint")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"

FREEZE_MODES = ("feature_encoder", "all_but_head", "none")

# Keys in config.yaml that are passed straight to Wav2Vec2Config.
MODEL_CONFIG_KEYS = (
    "ctc_loss_reduction",
    "ctc_zero_infinity",
    "attention_dropout",
    "hidden_dropout",
    "feat_proj_dropout",
    "activation_dropout",
    "final_dropout",
    "layerdrop",
    "mask_time_prob",
    "mask_time_length",
    "mask_feature_prob",
)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH, **overrides: Any) -> dict:
    """Read the YAML model config. Keyword arguments override file values."""
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config.update(overrides)
    return config


DEFAULT_PROCESSOR_DIR = "artifacts/wav2vec2_processor"


def _resolve(path: str | Path) -> Path | str:
    """Repo-relative path if it exists locally, otherwise a Hugging Face Hub id."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    local = ROOT / candidate
    return local if local.exists() else str(path)


def load_processor(processor_dir: str | Path, feat_extract_norm: str) -> Wav2Vec2Processor:
    """Load the processor and match its attention-mask setting to the model.

    Checkpoints with ``feat_extract_norm == "layer"`` (XLS-R, large-lv60) must
    receive an attention_mask so padded samples are ignored. Checkpoints with
    ``"group"`` norm (wav2vec2-base) must NOT receive one; they expect zero
    padding instead. The collator calls ``feature_extractor.pad`` which follows
    this flag, so setting it here makes every batch correct.
    """
    processor = Wav2Vec2Processor.from_pretrained(_resolve(processor_dir))
    processor.feature_extractor.return_attention_mask = feat_extract_norm == "layer"
    return processor


def apply_freezing(model: Wav2Vec2ForCTC, mode: str) -> None:
    """Set ``requires_grad`` according to the freeze mode."""
    if mode not in FREEZE_MODES:
        raise ValueError(f"freeze must be one of {FREEZE_MODES}, got {mode!r}")

    for param in model.parameters():
        param.requires_grad = True

    if mode == "feature_encoder":
        model.freeze_feature_encoder()
    elif mode == "all_but_head":
        for param in model.wav2vec2.parameters():
            param.requires_grad = False


def build_model(config: dict) -> tuple[Wav2Vec2ForCTC, Wav2Vec2Processor]:
    """Create a CTC model from a pretrained checkpoint, sized to our vocabulary.

    The pretrained encoder weights are reused. ``lm_head`` (hidden_size -> vocab)
    is newly initialized because our character vocabulary is new.
    """
    processor = Wav2Vec2Processor.from_pretrained(_resolve(config["processor_dir"]))
    tokenizer = processor.tokenizer

    model_kwargs = {key: config[key] for key in MODEL_CONFIG_KEYS if key in config}
    model = Wav2Vec2ForCTC.from_pretrained(
        config["checkpoint"],
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,   # [PAD] is also the CTC blank
        ignore_mismatched_sizes=True,          # in case the checkpoint already has a head
        **model_kwargs,
    )

    processor.feature_extractor.return_attention_mask = (
        model.config.feat_extract_norm == "layer"
    )
    apply_freezing(model, config.get("freeze", "feature_encoder"))

    if config.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()

    return model, processor


def load_model(
    checkpoint_dir: str | Path,
    processor_dir: str | Path | None = None,
    device: str | None = None,
) -> tuple[Wav2Vec2ForCTC, Wav2Vec2Processor]:
    """Load a CTC model for inference (eval mode).

    ``checkpoint_dir`` can be a local folder (our fine-tuned model) or a Hub id
    (an already fine-tuned ASR model, used for the zero-shot baseline).
    The processor is read from the checkpoint if it has one, otherwise from
    ``processor_dir`` (default: the shared artifacts folder).
    """
    checkpoint = _resolve(checkpoint_dir)
    model = Wav2Vec2ForCTC.from_pretrained(checkpoint)
    norm = model.config.feat_extract_norm

    if processor_dir is not None:
        processor = load_processor(processor_dir, norm)
    else:
        try:
            processor = load_processor(checkpoint, norm)
        except (OSError, ValueError):
            processor = load_processor(DEFAULT_PROCESSOR_DIR, norm)

    tokenizer = processor.tokenizer
    # Added special tokens such as <s>/</s> may sit beyond vocab_size; they are
    # never predicted, so only the base vocabulary and blank id must match.
    if tokenizer.pad_token_id != model.config.pad_token_id or (
        tokenizer.vocab_size > model.config.vocab_size
    ):
        raise ValueError(
            "Processor and model vocabularies do not match: "
            f"tokenizer base vocab {tokenizer.vocab_size} (pad={tokenizer.pad_token_id}), "
            f"model vocab_size {model.config.vocab_size} (pad={model.config.pad_token_id})."
        )

    if device is not None:
        model.to(device)
    model.eval()
    return model, processor


def count_parameters(model: Wav2Vec2ForCTC) -> dict[str, int]:
    """Total and trainable parameter counts (useful for the report)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
