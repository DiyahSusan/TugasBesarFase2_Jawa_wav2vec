"""Smoke test (Anggota 3) of one forward pass through XLS-R-300m.

Purpose: understand the data flow before writing models/model.py.
    waveform -> CNN feature encoder -> Transformer -> lm_head -> logits -> CTC loss

The model is NOT trained here. Its lm_head is freshly (randomly) initialized,
so the decoded "predictions" at the end are expected to be gibberish.

Run from the repository root:
    python scripts/model/inspect_forward_pass.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from preprocessing.collator import DataCollatorCTCWithPadding
from preprocessing.dataset import Wav2Vec2SpeechDataset

CHECKPOINT = "facebook/wav2vec2-xls-r-300m"
PROCESSOR_DIR = ROOT / "artifacts" / "wav2vec2_processor"
MANIFEST = ROOT / "derived" / "manifest.csv"
SAMPLE_RATE = 16_000


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Inputs from Anggota 2: processor (tokenizer + feature extractor)
    # ------------------------------------------------------------------
    section("1. Processor from Anggota 2")
    processor = Wav2Vec2Processor.from_pretrained(PROCESSOR_DIR)
    tokenizer = processor.tokenizer
    print("vocab size     :", len(tokenizer))
    print("pad/blank id   :", tokenizer.pad_token_id, repr(tokenizer.pad_token))
    print("word delimiter :", repr(tokenizer.word_delimiter_token))
    print("return_attention_mask:",
          processor.feature_extractor.return_attention_mask)

    # ------------------------------------------------------------------
    # 2. One batch from the dataset + collator
    # ------------------------------------------------------------------
    section("2. One training batch (batch_size=2)")
    dataset = Wav2Vec2SpeechDataset(ROOT, MANIFEST, split="train", processor=processor)
    collator = DataCollatorCTCWithPadding(processor)
    features = [dataset[0], dataset[1]]
    batch = collator(features)

    for f in features:
        n = len(f["input_values"])
        print(f"- {f['utterance_id']}: {n} samples = {n / SAMPLE_RATE:.2f} s, "
              f"{len(f['labels'])} label ids")
        print(f"  text : {f['transcript']!r}")
        print(f"  ids  : {f['labels'][:20]}{' ...' if len(f['labels']) > 20 else ''}")

    for key, value in batch.items():
        print(f"batch[{key!r}]: shape={tuple(value.shape)} dtype={value.dtype}")
    print("(labels are padded with -100 so CTC loss ignores the padding)")

    # ------------------------------------------------------------------
    # 3. Load the pretrained model with a NEW CTC head sized to our vocab
    # ------------------------------------------------------------------
    section(f"3. Load {CHECKPOINT} (first run downloads ~1.2 GB)")
    model = Wav2Vec2ForCTC.from_pretrained(
        CHECKPOINT,
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
    )
    model.eval()

    cfg = model.config
    n_total = sum(p.numel() for p in model.parameters())
    n_head = sum(p.numel() for p in model.lm_head.parameters())
    print(f"parameters     : {n_total / 1e6:.1f} M total, lm_head {n_head:,} (new, random)")
    print(f"transformer    : {cfg.num_hidden_layers} layers, hidden size {cfg.hidden_size}")
    print(f"CNN strides    : {cfg.conv_stride} -> total stride "
          f"{int(torch.tensor(cfg.conv_stride).prod())} samples "
          f"(= {int(torch.tensor(cfg.conv_stride).prod()) / SAMPLE_RATE * 1000:.0f} ms per frame)")
    print(f"feat_extract_norm: {cfg.feat_extract_norm!r}")
    if cfg.feat_extract_norm == "layer" and "attention_mask" not in batch:
        print("  !! This checkpoint uses layer norm -> it expects an attention_mask,\n"
              "     but the processor does not return one (return_attention_mask=false).\n"
              "     Note this for Anggota 2; we will handle it in models/model.py.")

    # ------------------------------------------------------------------
    # 4. Forward pass
    # ------------------------------------------------------------------
    section("4. Forward pass")
    with torch.no_grad():
        out = model(**batch)
    logits = out.logits
    print("logits shape   :", tuple(logits.shape), "= (batch, frames, vocab)")
    n_samples = batch["input_values"].shape[1]
    print(f"frames/second  : {logits.shape[1] / (n_samples / SAMPLE_RATE):.1f}")
    print(f"CTC loss       : {out.loss.item():.3f}  (high, because lm_head is random)")

    # CTC needs at least as many frames as label characters.
    label_lens = (batch["labels"] != -100).sum(dim=1).tolist()
    print(f"label lengths  : {label_lens}  vs  frames: {logits.shape[1]} (must be >= labels)")

    # ------------------------------------------------------------------
    # 5. Greedy CTC decoding (expected gibberish before fine-tuning)
    # ------------------------------------------------------------------
    section("5. Greedy decoding of the untrained model")
    pred_ids = logits.argmax(dim=-1)
    print("raw argmax ids (first 30 frames):", pred_ids[0, :30].tolist())
    for f, text in zip(features, processor.batch_decode(pred_ids)):
        print(f"- ref : {f['transcript']!r}")
        print(f"  pred: {text!r}")


if __name__ == "__main__":
    main()
