"""The ONE STT model registry (CLAUDE.md rule 5: model IDs live in one table and
nowhere else).

Every model names the backend that runs it. Add a model → add a row here. Add a
runtime → add an `SttBackend`. Never name a model or a repo anywhere else.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .base import ModelSpec

MODELS: dict[str, ModelSpec] = {
    # ── Apple Silicon (MLX) — the fast local path on a Mac ──────────────────
    "parakeet-v2": ModelSpec(
        "parakeet-v2", "mlx", "parakeet",
        "mlx-community/parakeet-tdt-0.6b-v2",
        "Parakeet TDT 0.6B v2 (MLX) — English, fastest", 2.3),
    "parakeet-v3": ModelSpec(
        "parakeet-v3", "mlx", "parakeet",
        "mlx-community/parakeet-tdt-0.6b-v3",
        "Parakeet TDT 0.6B v3 (MLX) — multilingual", 2.4),
    "whisper-turbo": ModelSpec(
        "whisper-turbo", "mlx", "whisper",
        "mlx-community/whisper-large-v3-turbo",
        "Whisper large-v3-turbo (MLX) — robust to degraded audio", 1.6),
    "whisper-large-v3": ModelSpec(
        "whisper-large-v3", "mlx", "whisper",
        "mlx-community/whisper-large-v3-mlx",
        "Whisper large-v3 (MLX) — most accurate, slower", 3.1),
    "whisper-base": ModelSpec(
        "whisper-base", "mlx", "whisper",
        "mlx-community/whisper-base-mlx",
        "Whisper base (MLX) — tiny, lowest latency", 0.15),

    # ── Cross-platform (faster-whisper / CTranslate2) — CPU or CUDA ─────────
    # Windows, Linux, and Intel Macs. Repos are the canonical Systran CT2
    # conversions; faster-whisper caches them under the same HF hub path.
    "fw-base": ModelSpec(
        "fw-base", "faster-whisper", "whisper",
        "Systran/faster-whisper-base",
        "Whisper base (faster-whisper) — tiny, CPU-friendly", 0.15),
    "fw-small": ModelSpec(
        "fw-small", "faster-whisper", "whisper",
        "Systran/faster-whisper-small",
        "Whisper small (faster-whisper) — CPU, better accuracy", 0.5),
    "fw-large-v3": ModelSpec(
        "fw-large-v3", "faster-whisper", "whisper",
        "Systran/faster-whisper-large-v3",
        "Whisper large-v3 (faster-whisper) — most accurate", 3.1),
}

# Training bases for voice training (`voicetrain.finetune`): the original NeMo
# checkpoint each MLX model above was converted from. Keyed like MODELS, so a
# voice trained on "parakeet-v2" replaces what the "parakeet-v2" row runs.
TRAIN_BASES: dict[str, str] = {
    "parakeet-v2": "nvidia/parakeet-tdt-0.6b-v2",
    # The Hugging Face (transformers) copy, which voicetrain.whisper_train
    # fine-tunes; converted back, it matches the MLX row above bit for bit.
    "whisper-large-v3": "openai/whisper-large-v3",
}
# The base a profile's top-level model-mlx/ and report.json belong to (the
# first base, from before there was a choice). Every other base keeps its
# trained model in a subfolder named after it: <profile>/whisper-large-v3/.
FIRST_TRAIN_BASE = "parakeet-v2"


def trained_dir(profile_dir: Path, base: str) -> Path:
    """Where a profile's model trained from `base` lives (model-mlx/, report.json)."""
    if base not in TRAIN_BASES:
        raise ValueError(f"not a training base: {base!r}")
    return Path(profile_dir) if base == FIRST_TRAIN_BASE else Path(profile_dir) / base


def report_path(home: Path) -> Path:
    """A trained model's report: the copy inside its version folder (it changes
    with the weights, in one switch), else <home>/report.json (a model from
    before versions)."""
    inside = Path(home) / "model-mlx" / "report.json"
    return inside if inside.is_file() else Path(home) / "report.json"


def model_path(home: Path) -> str:
    """The path a trained model is loaded from: <home>/model-mlx, absolute but
    not resolved. It is a link to the current version (voicetrain/publish.py),
    so the path stays the same when a new version replaces the old one."""
    return os.path.abspath(Path(home) / "model-mlx")


# What a converted model folder must hold before it is offered, per engine:
# parakeet-mlx reads model.safetensors, mlx-whisper weights.safetensors.
MLX_WEIGHTS = {"parakeet": "model.safetensors", "whisper": "weights.safetensors"}
# How a trained row names its base in the menu.
TRAINED_NAME = {"parakeet-v2": "Parakeet TDT 0.6B v2", "whisper-large-v3": "Whisper large-v3"}


def _score(report: dict) -> str:
    if not (isinstance(report.get("base_wer"), (int, float)) and isinstance(report.get("tuned_wer"), (int, float))):
        return ""
    score = f": {100 * report['base_wer']:.1f}% → {100 * report['tuned_wer']:.1f}% word errors"
    # `verdict` says whether the gain is more than luck on the clips it was
    # scored on; older reports only have `improved`.
    if report["tuned_wer"] >= report["base_wer"] or report.get("verdict") == "worse":
        score += ", no better than the base"
    elif report.get("verdict") == "unclear":
        score += ", not a clear gain yet"
    elif "verdict" not in report and not report.get("improved"):
        score += ", no better than the base"
    return score


def voice_models(data_dir: Path) -> dict[str, ModelSpec]:
    """Models trained on your voice (docs/voice-training.md): one row per profile
    and training base whose converted `model-mlx/` is complete, found where
    `trained_dir` puts it. The repo is that folder's absolute path (both MLX
    engines load a local folder from an absolute path); the label carries the
    before/after word error rates from the report.json beside it. Keys are
    "<base>-voice", plus "-<profile>" for a profile other than "default"."""
    out: dict[str, ModelSpec] = {}
    if not data_dir.is_dir():
        return out
    for prof in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for base in TRAIN_BASES:
            home = trained_dir(prof, base)
            model = home / "model-mlx"
            engine = MODELS[base].engine
            if not (model / "config.json").exists() or not (model / MLX_WEIGHTS[engine]).exists():
                continue
            report = {}
            try:
                report = json.loads(report_path(home).read_text())
            except (OSError, ValueError):
                pass
            if not isinstance(report, dict) or report.get("base_key", base) != base:
                continue
            key = f"{base}-voice" + ("" if prof.name == "default" else f"-{prof.name}")
            who = "your voice" if prof.name == "default" else f"voice “{prof.name}”"
            out[key] = ModelSpec(key, "mlx", engine, model_path(home),
                                 f"{TRAINED_NAME.get(base, base)}, trained on {who}{_score(report)}",
                                 MODELS[base].approx_gb)
    return out

# Preferred default model, best first. `default_model()` returns the first whose
# backend is available here — so a Mac lands on Parakeet, everyone else on the
# tiny faster-whisper base (fast first run; larger models are one click away).
DEFAULT_PREFERENCE: tuple[str, ...] = ("parakeet-v2", "fw-base", "fw-large-v3")
