"""Inference and CTC decoding for wav2vec 2.0 (Anggota 3).

    from models.inference import Transcriber
    asr = Transcriber.from_pretrained("path/to/checkpoint")   # or a Hub id
    asr.transcribe(waveform)            # 16 kHz float32 numpy array -> str
    asr.transcribe([wav1, wav2, ...])   # batch -> list[str]
    asr.transcribe_file("rekaman.wav")  # any length / sample rate / channels -> str

Decoding methods (see DecodingConfig):
    greedy  : argmax per frame, merge repeats, drop blanks (no extra packages)
    beam    : CTC beam search with pyctcdecode
    beam+LM : beam search scored with a KenLM n-gram (needs the ``kenlm``
              package, which builds on Linux/WSL but not on plain Windows)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
import torch

from .model import load_model

SAMPLE_RATE = 16_000
DECODING_METHODS = ("greedy", "beam")


def resample(waveform: np.ndarray, orig_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited resampling with the FFT (no scipy/torchaudio needed).

    The spectrum is truncated (downsampling) or zero-padded (upsampling), so
    frequencies above the new Nyquist limit are removed instead of aliasing.
    """
    if orig_rate == target_rate:
        return waveform.astype(np.float32)
    n_out = int(round(len(waveform) * target_rate / orig_rate))
    spectrum = np.fft.rfft(waveform.astype(np.float64))
    resized = np.zeros(n_out // 2 + 1, dtype=np.complex128)
    keep = min(len(spectrum), len(resized))
    resized[:keep] = spectrum[:keep]
    return (np.fft.irfft(resized, n_out) * (n_out / len(waveform))).astype(np.float32)


def load_audio_file(path: str | Path, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a whole audio file as mono float32 at ``target_rate``.

    Meant for arbitrary user recordings (demo, end-to-end pipeline): stereo is
    averaged to mono and other sample rates are resampled. The dataset loader
    ``preprocessing.audio.load_audio_segment`` stays strict on purpose and
    rejects such files, so dataset problems are not hidden.
    Supports formats readable by libsndfile (WAV, FLAC, OGG, MP3).
    """
    waveform, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = waveform.mean(axis=1)
    if mono.size == 0:
        raise ValueError(f"Audio is empty: {path}")
    return resample(mono, rate, target_rate)


@dataclass
class DecodingConfig:
    method: str = "greedy"            # "greedy" or "beam"
    beam_width: int = 50              # hypotheses kept per frame (beam only)
    lm_path: str | None = None        # KenLM .arpa or .bin file; None = beam without LM
    unigrams_path: str | None = None  # optional word list (one per line) for the LM
    alpha: float = 0.5                # LM weight
    beta: float = 1.0                 # word insertion bonus

    def __post_init__(self) -> None:
        if self.method not in DECODING_METHODS:
            raise ValueError(f"method must be one of {DECODING_METHODS}, got {self.method!r}")


def greedy_decode(logits: torch.Tensor, output_lengths: Sequence[int], processor) -> list[str]:
    """Greedy CTC decoding.

    For every frame take the most likely token (argmax), then the tokenizer's
    ``decode`` applies the CTC rules: merge consecutive repeats, drop the blank
    ([PAD]) token, and turn the word delimiter "|" into spaces.

        frames : h h [PAD] a a l [PAD] o | | k
        output : "halo k"

    ``output_lengths`` trims the frames that belong to padding, so the tail of a
    short utterance in a padded batch cannot add stray characters.
    """
    pred_ids = logits.argmax(dim=-1)
    return [
        processor.decode(ids[:length].tolist())
        for ids, length in zip(pred_ids, output_lengths)
    ]


def ctc_labels(processor, vocab_size: int) -> list[str]:
    """Token strings in id order, in the format pyctcdecode expects.

    The blank ([PAD]) becomes "" and the word delimiter "|" becomes " ".
    Only the first ``vocab_size`` ids are kept, matching the logits' last dim.
    """
    tokenizer = processor.tokenizer
    id_to_token = {i: t for t, i in tokenizer.get_vocab().items()}
    labels = []
    for i in range(vocab_size):
        token = id_to_token.get(i, f"<unused{i}>")
        if i == tokenizer.pad_token_id:
            token = ""
        elif token == tokenizer.word_delimiter_token:
            token = " "
        labels.append(token)
    return labels


class BeamDecoder:
    """CTC beam search (optionally with a KenLM n-gram) via pyctcdecode."""

    def __init__(self, processor, vocab_size: int, config: DecodingConfig) -> None:
        try:
            from pyctcdecode import build_ctcdecoder
        except ImportError as error:  # pragma: no cover - depends on environment
            raise ImportError("Beam search needs `pip install pyctcdecode`.") from error

        unigrams = None
        if config.unigrams_path:
            text = Path(config.unigrams_path).read_text(encoding="utf-8")
            unigrams = [w for w in text.split() if w]

        if config.lm_path:
            try:
                import kenlm  # noqa: F401
            except ImportError as error:  # pragma: no cover - depends on environment
                raise ImportError(
                    "Beam search with an LM needs the `kenlm` package. It does not build on "
                    "plain Windows; run this in WSL/Linux (see README)."
                ) from error

        self.config = config
        self.decoder = build_ctcdecoder(
            ctc_labels(processor, vocab_size),
            kenlm_model_path=config.lm_path,
            unigrams=unigrams,
            alpha=config.alpha,
            beta=config.beta,
        )

    def decode(self, logits: torch.Tensor, output_lengths: Sequence[int]) -> list[str]:
        log_probs = torch.log_softmax(logits.float(), dim=-1).numpy()
        return [
            self.decoder.decode(lp[:length], beam_width=self.config.beam_width)
            for lp, length in zip(log_probs, output_lengths)
        ]


def checkpoint_language_model(checkpoint: str) -> DecodingConfig:
    """Beam+LM config for a Hub checkpoint that ships ``language_model/``.

    Such repos (e.g. indonesian-nlp/wav2vec2-indonesian-javanese-sundanese)
    contain a KenLM binary, a unigram list and the alpha/beta they were tuned with.
    """
    from huggingface_hub import hf_hub_download

    def fetch(name: str) -> str:
        return hf_hub_download(checkpoint, f"language_model/{name}")

    attrs = json.loads(Path(fetch("attrs.json")).read_text(encoding="utf-8"))
    files = {"lm": None, "unigrams": fetch("unigrams.txt")}
    for name in ("4gram.bin", "3gram.bin", "5gram.bin", "lm.binary"):
        try:
            files["lm"] = fetch(name)
            break
        except Exception:  # file not in this repo, try the next name
            continue
    if files["lm"] is None:
        raise FileNotFoundError(f"No KenLM file found in {checkpoint}/language_model/")

    return DecodingConfig(
        method="beam",
        lm_path=files["lm"],
        unigrams_path=files["unigrams"],
        alpha=float(attrs.get("alpha", 0.5)),
        beta=float(attrs.get("beta", 1.0)),
    )


class Transcriber:
    """Wraps a CTC model + processor and turns waveforms into text."""

    def __init__(
        self,
        model,
        processor,
        device: str | None = None,
        decoding: DecodingConfig | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.processor = processor
        self.set_decoding(decoding or DecodingConfig())

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        processor_dir: str | Path | None = None,
        device: str | None = None,
        decoding: DecodingConfig | None = None,
    ) -> "Transcriber":
        model, processor = load_model(checkpoint, processor_dir=processor_dir)
        return cls(model, processor, device=device, decoding=decoding)

    def set_decoding(self, decoding: DecodingConfig) -> None:
        """Switch decoding method without reloading the model.

        If only alpha/beta/beam_width change, the loaded LM is reused (loading a
        large KenLM file is the slow part of building a beam decoder).
        """
        previous = getattr(self, "decoding", None)
        beam = getattr(self, "_beam", None)
        if (
            beam is not None
            and decoding.method == "beam"
            and previous.lm_path == decoding.lm_path
            and previous.unigrams_path == decoding.unigrams_path
        ):
            self.decoding = replace(decoding)
            beam.config = self.decoding
            if decoding.lm_path:
                beam.decoder.reset_params(alpha=decoding.alpha, beta=decoding.beta)
            return

        self.decoding = replace(decoding)
        self._beam = (
            BeamDecoder(self.processor, self.model.config.vocab_size, self.decoding)
            if self.decoding.method == "beam"
            else None
        )

    @torch.no_grad()
    def logits(self, waveforms: Sequence[np.ndarray]) -> tuple[torch.Tensor, list[int]]:
        """Run the model on a batch. Returns (logits, valid frame count per item)."""
        inputs = self.processor.feature_extractor(
            list(waveforms),
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        logits = self.model(**inputs).logits.float().cpu()

        sample_lengths = torch.tensor([len(w) for w in waveforms])
        frame_lengths = self.model._get_feat_extract_output_lengths(sample_lengths)
        return logits, [min(int(n), logits.shape[1]) for n in frame_lengths]

    def decode(self, logits: torch.Tensor, output_lengths: Sequence[int]) -> list[str]:
        """Turn logits into text with the configured decoding method."""
        if self._beam is not None:
            return self._beam.decode(logits, output_lengths)
        return greedy_decode(logits, output_lengths, self.processor)

    def transcribe(self, audio: np.ndarray | Sequence[np.ndarray]) -> str | list[str]:
        """Transcribe one waveform (returns str) or a list of waveforms (list[str])."""
        single = isinstance(audio, np.ndarray) and audio.ndim == 1
        waveforms = [audio] if single else list(audio)
        logits, lengths = self.logits(waveforms)
        texts = self.decode(logits, lengths)
        return texts[0] if single else texts

    def long_logits(
        self,
        waveform: np.ndarray,
        chunk_s: float = 20.0,
        stride_s: float = 2.0,
        batch_size: int = 4,
    ) -> torch.Tensor:
        """Logits (frames, vocab) for audio of any length, using overlapping chunks.

        Self-attention cost grows with the square of the length, so very long
        audio is cut into windows of ``chunk_s`` seconds. Neighbouring windows
        overlap by ``stride_s`` seconds on each side; the overlapping frames are
        dropped because a frame near a window edge sees too little context.
        The kept parts tile the audio exactly once:

            window k : [ stride | kept ............... | stride ]
            window k+1:                       [ stride | kept ... | stride ]

        The kept frames are concatenated and decoded as one sequence, so the
        same code works for greedy and beam+LM decoding, and words cut by a
        window border are still recognised.
        """
        chunk = int(chunk_s * SAMPLE_RATE)
        stride = int(stride_s * SAMPLE_RATE)
        step = chunk - 2 * stride
        if step <= 0:
            raise ValueError("chunk_s must be larger than 2 * stride_s")

        if len(waveform) <= chunk:
            logits, lengths = self.logits([waveform])
            return logits[0, : lengths[0]]

        starts = [0]
        while starts[-1] + chunk < len(waveform):
            starts.append(starts[-1] + step)
        windows = [waveform[s : s + chunk] for s in starts]

        pieces: list[torch.Tensor] = []
        for batch_start in range(0, len(windows), batch_size):
            batch = windows[batch_start : batch_start + batch_size]
            logits, lengths = self.logits(batch)
            for offset, (window, n_frames) in enumerate(zip(batch, lengths)):
                k = batch_start + offset
                frames_per_sample = n_frames / len(window)
                left = 0 if k == 0 else round(stride * frames_per_sample)
                right = n_frames if k == len(windows) - 1 else n_frames - round(stride * frames_per_sample)
                pieces.append(logits[offset, left:right])
        return torch.cat(pieces)

    def transcribe_long(self, waveform: np.ndarray, **chunking) -> str:
        """Transcribe one waveform of any length (see ``long_logits``)."""
        logits = self.long_logits(waveform, **chunking)
        return self.decode(logits.unsqueeze(0), [logits.shape[0]])[0]

    def transcribe_file(self, path: str | Path, **chunking) -> str:
        """Audio file (any length, sample rate, channel count) -> transcript."""
        return self.transcribe_long(load_audio_file(path), **chunking)
