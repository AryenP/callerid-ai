"""Adapters for the zero-shot TTS systems in the fresh-TTS attack set.

Every adapter maps (reference wav, optional reference transcript, target text, seed) to a mono float32 waveform at
the system's native sample rate. The systems have mutually incompatible dependency pins (torch, transformers), so each
one is installed in its own venv (see SYSTEMS.md) and ``build_set`` drives one adapter per invocation. All heavy
imports therefore happen inside ``load()``: this module imports with nothing but NumPy, which keeps the registry, the
CLI's ``--help`` and the unit tests usable from any venv.

Reference transcripts: neither bona fide corpus ships text, so ``ref_text`` is normally ``None``. Systems that
condition on a transcript (F5-TTS, Qwen3-TTS) then transcribe the reference with the same Whisper model, so the two
are prompted the same way; the transcript actually used is reported in ``last_info`` and lands in the manifest.
"""

from __future__ import annotations

import importlib
import random
from abc import ABC, abstractmethod
from importlib import metadata
from typing import Any, ClassVar

import numpy as np

ASR_MODEL = "openai/whisper-large-v3-turbo"  # what F5-TTS itself uses for an empty ref_text


def seed_everything(seed: int) -> None:
    """Seed every RNG a TTS sampler might draw from; torch is optional so the stub backend works without it."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_mono_float32(wave: Any) -> np.ndarray:
    """Tensor or array, (N,), (1, N), (C, N) or (N, C) -> contiguous float32 (N,). Channels are the shorter axis."""
    if hasattr(wave, "detach"):
        wave = wave.detach().float().cpu().numpy()
    a = np.asarray(wave, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(axis=0 if a.shape[0] <= a.shape[1] else 1)
    if a.ndim != 1:
        raise ValueError(f"expected a 1-D or 2-D waveform, got shape {np.shape(wave)}")
    return np.ascontiguousarray(a)


def _require(module: str, venv_hint: str) -> Any:
    """Import a backend dependency, failing with the install pointer instead of a bare ModuleNotFoundError."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"{module!r} is not importable in this interpreter; run this backend from its own venv "
            f"({venv_hint}, see callerid/freshtts/SYSTEMS.md)"
        ) from e


class Backend(ABC):
    """One TTS system. ``name`` is the attack label written to the protocol."""

    name: ClassVar[str]
    model_id: ClassVar[str]
    package: ClassVar[str | None]  # distribution whose version goes into the manifest
    licence: ClassVar[str]

    def __init__(self) -> None:
        self.last_info: dict[str, Any] = {}

    @abstractmethod
    def load(self, device: str) -> None:
        """Import the system and load its weights onto ``device`` ("cuda", "cuda:0", "cpu")."""

    @abstractmethod
    def synthesize(self, ref_wav: str, ref_text: str | None, text: str, seed: int) -> tuple[np.ndarray, int]:
        """Clone the voice in ``ref_wav`` saying ``text``; returns (mono float32 wave, native sample rate)."""

    def version(self) -> str:
        if self.package is None:
            return "builtin"
        try:
            return metadata.version(self.package)
        except metadata.PackageNotFoundError:
            return "not-installed"


class _WhisperTranscriber:
    """Reference transcription for systems that need one; cached per file because references repeat across items."""

    def __init__(self, device: str, model_id: str = ASR_MODEL) -> None:
        transformers = _require("transformers", "the backend's own venv")
        self._pipe = transformers.pipeline("automatic-speech-recognition", model=model_id, device=device)
        self._cache: dict[str, str] = {}

    def __call__(self, path: str) -> str:
        if path not in self._cache:
            self._cache[path] = str(self._pipe(path)["text"]).strip()
        return self._cache[path]


class ChatterboxTurbo(Backend):
    """Resemble AI Chatterbox-Turbo: speech-token language model + flow-matching decoder, English, no transcript.

    The package embeds Resemble's Perth watermark in every output; we keep it (it is part of the system as shipped)
    and record that in SYSTEMS.md. ``generate`` asserts the reference is longer than 5 s.
    """

    name = "chatterbox_turbo"
    model_id = "ResembleAI/chatterbox-turbo"
    package = "chatterbox-tts"
    licence = "MIT"

    def load(self, device: str) -> None:
        tts_turbo = _require("chatterbox.tts_turbo", "~/venvs/tts-chatterbox")
        self.model = tts_turbo.ChatterboxTurboTTS.from_pretrained(device=device)

    def synthesize(self, ref_wav: str, ref_text: str | None, text: str, seed: int) -> tuple[np.ndarray, int]:
        seed_everything(seed)
        wav = self.model.generate(text, audio_prompt_path=ref_wav)
        self.last_info = {"ref_text_used": None}
        return as_mono_float32(wav), int(self.model.sr)


class F5TTSv1(Backend):
    """F5-TTS v1 Base: non-autoregressive flow-matching DiT + Vocos. Weights CC-BY-NC-4.0: evaluation only."""

    name = "f5tts_v1"
    model_id = "SWivid/F5-TTS:F5TTS_v1_Base"
    package = "f5-tts"
    licence = "code MIT, weights CC-BY-NC-4.0 (eval only)"

    def load(self, device: str) -> None:
        api = _require("f5_tts.api", "~/venvs/tts-f5")
        self.model = api.F5TTS(model="F5TTS_v1_Base", device=device)

    def synthesize(self, ref_wav: str, ref_text: str | None, text: str, seed: int) -> tuple[np.ndarray, int]:
        source = "given"
        if not ref_text:
            # F5TTS.transcribe is the same Whisper call infer() would make for an empty ref_text; doing it here
            # lets the manifest record the transcript.
            ref_text, source = self.model.transcribe(ref_wav), "asr"
        wav, sr, _ = self.model.infer(
            ref_file=ref_wav, ref_text=ref_text, gen_text=text, seed=seed, show_info=lambda *a, **k: None
        )
        self.last_info = {"ref_text_used": ref_text, "ref_text_source": source}
        return as_mono_float32(wav), int(sr)


class Qwen3TTS(Backend):
    """Qwen3-TTS 12 Hz Base (1.7B): speech-token LM, in-context cloning from reference audio + its transcript."""

    name = "qwen3tts_17b"
    model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    package = "qwen-tts"
    licence = "Apache-2.0"

    def load(self, device: str) -> None:
        torch = _require("torch", "~/venvs/tts-qwen3")
        qwen_tts = _require("qwen_tts", "~/venvs/tts-qwen3")
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = qwen_tts.Qwen3TTSModel.from_pretrained(self.model_id, device_map=device, dtype=dtype)
        self._asr = _WhisperTranscriber(device)

    def synthesize(self, ref_wav: str, ref_text: str | None, text: str, seed: int) -> tuple[np.ndarray, int]:
        source = "given"
        if not ref_text:
            ref_text, source = self._asr(ref_wav), "asr"
        seed_everything(seed)
        wavs, sr = self.model.generate_voice_clone(text=text, language="English", ref_audio=ref_wav, ref_text=ref_text)
        self.last_info = {"ref_text_used": ref_text, "ref_text_source": source}
        return as_mono_float32(wavs[0]), int(sr)


class SineBackend(Backend):
    """Dependency-free stand-in: a seed-dependent tone whose length follows the text, at a non-16 kHz rate.

    Used by the unit tests and for dry-running the whole pipeline on the real corpus without a GPU. It reads the
    reference (so a missing or unreadable reference fails here as it would in a real system) but ignores its content.
    """

    name = "sine"
    model_id = "none"
    package = None
    licence = "n/a"

    def __init__(self, sample_rate: int = 24000, seconds_per_char: float = 0.02) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.seconds_per_char = seconds_per_char

    def load(self, device: str) -> None:
        self.device = device

    def synthesize(self, ref_wav: str, ref_text: str | None, text: str, seed: int) -> tuple[np.ndarray, int]:
        import soundfile as sf

        if sf.info(ref_wav).frames == 0:
            raise ValueError(f"{ref_wav}: empty reference")
        freq = 200.0 + seed % 400
        n = max(1, round(len(text) * self.seconds_per_char * self.sample_rate))
        t = np.arange(n) / self.sample_rate
        self.last_info = {"ref_text_used": ref_text, "freq_hz": freq}
        return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32), self.sample_rate


BACKENDS: dict[str, type[Backend]] = {b.name: b for b in (ChatterboxTurbo, F5TTSv1, Qwen3TTS, SineBackend)}


def get_backend(name: str) -> Backend:
    if name not in BACKENDS:
        raise ValueError(f"unknown system {name!r}; expected one of {sorted(BACKENDS)}")
    return BACKENDS[name]()
