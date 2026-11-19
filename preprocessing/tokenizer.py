from __future__ import annotations

import json
import string
import unicodedata
from pathlib import Path

import pandas as pd


REQUIRED_MANIFEST_COLUMNS = {"split", "transcript_norm"}
SPECIAL_TOKENS = ("[UNK]", "[PAD]")


def build_vocab(
    manifest_path: str | Path,
    output_dir: str | Path,
    group: str | None = None,
    text_column: str = "transcript_norm",
    split_column: str = "split",
    include_digits: bool = True,
) -> Path:
    """Build a character-level CTC vocabulary and save vocab.json.

    The vocabulary is based on the training split plus a fixed Latin character
    inventory. This avoids an unknown token for a character that happens to
    occur only in validation/test, without using held-out words or sentences.
    Spaces are represented by the CTC word delimiter token '|'.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest tidak ditemukan: {manifest_path}")

    frame = pd.read_csv(manifest_path, encoding="utf-8-sig")
    required = {split_column, text_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Kolom manifest tidak ditemukan: {sorted(missing)}")

    if group is not None:
        if "kelompok" not in frame.columns:
            raise ValueError("Kolom 'kelompok' diperlukan jika --group digunakan.")
        frame = frame[frame["kelompok"].astype(str).str.upper() == group.upper()]

    train = frame[frame[split_column].astype(str).str.lower().isin({"train", "training"})]
    if train.empty:
        raise ValueError("Tidak ada baris training untuk membangun vocabulary.")

    texts = train[text_column].dropna().astype(str).tolist()
    observed = set("".join(texts))
    observed.discard(" ")

    # Fixed basic inventory plus Unicode letters observed in TRAIN only.
    # This supports Javanese/Indonesian spelling with diacritics (for example
    # è/é) without deriving vocabulary from held-out sentences.
    allowed = set(string.ascii_lowercase)
    if include_digits:
        allowed.update(string.digits)
    allowed.update({"'", "’"})
    allowed.update(
        char for char in observed
        if unicodedata.category(char).startswith("L")
    )

    unsupported = sorted(observed - allowed)
    if unsupported:
        raise ValueError(
            "Ditemukan karakter non-huruf di luar inventory tokenizer: "
            f"{unsupported}. Periksa normalisasi transkripsi."
        )

    # Check held-out rows for characters absent from the training vocabulary.
    all_observed = set("".join(frame[text_column].dropna().astype(str).tolist()))
    all_observed.discard(" ")
    heldout_oov = sorted(all_observed - allowed)
    if heldout_oov:
        raise ValueError(
            "Ada karakter pada validation/test yang tidak muncul di inventory "
            f"training: {heldout_oov}. Tinjau ejaan atau tetapkan karakter "
            "tambahan bersama kedua kelompok sebelum training."
        )

    # Digits remain supported while the cross-group number rule is still
    # being finalized.
    characters = sorted(allowed)
    vocab = {char: index for index, char in enumerate(characters)}
    vocab["|"] = len(vocab)  # word delimiter; replaces spaces in CTC labels
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)  # also used as the CTC blank token by Wav2Vec2ForCTC

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = output_dir / "vocab.json"
    with vocab_path.open("w", encoding="utf-8") as file:
        json.dump(vocab, file, ensure_ascii=False, indent=2)

    return vocab_path


def create_processor(
    vocab_path: str | Path,
    output_dir: str | Path,
    sampling_rate: int = 16_000,
    do_normalize: bool = True,
    return_attention_mask: bool = False,
):
    """Create and save a Hugging Face Wav2Vec2Processor for CTC fine-tuning.

    `return_attention_mask=False` is the usual setting for GroupNorm
    wav2vec2 checkpoints (for example XLSR-53). Check the selected checkpoint's
    feature-extractor configuration before changing this value.
    """
    try:
        from transformers import (
            Wav2Vec2CTCTokenizer,
            Wav2Vec2FeatureExtractor,
            Wav2Vec2Processor,
        )
    except ImportError as exc:
        raise ImportError(
            "Transformers belum terpasang. Jalankan: pip install -r requirements.txt"
        ) from exc

    vocab_path = Path(vocab_path)
    if not vocab_path.is_file():
        raise FileNotFoundError(f"vocab.json tidak ditemukan: {vocab_path}")

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        do_lower_case=False,
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=sampling_rate,
        padding_value=0.0,
        do_normalize=do_normalize,
        return_attention_mask=return_attention_mask,
    )
    processor = Wav2Vec2Processor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(output_dir)
    return processor
