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
}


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


def voice_models(data_dir: Path) -> dict[str, ModelSpec]:
    """Models trained on your voice (docs/voice-training.md): one row per profile
    under `data_dir` that has a converted `model-mlx/`. The repo is that folder's
    absolute path (parakeet-mlx loads a local folder from an absolute path); the
    label carries the held-out error rates from the profile's report.json."""
    out: dict[str, ModelSpec] = {}
    if not data_dir.is_dir():
        return out
    for prof in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        model = prof / "model-mlx"
        if not (model / "config.json").exists() or not (model / "model.safetensors").exists():
            continue
        report = {}
        try:
            report = json.loads(report_path(prof).read_text())
        except (OSError, ValueError):
            pass
        base = report.get("base_key", "parakeet-v2")
        if base not in TRAIN_BASES:
            continue
        key = f"{base}-voice" + ("" if prof.name == "default" else f"-{prof.name}")
        score = ""
        if isinstance(report.get("base_wer"), (int, float)) and isinstance(report.get("tuned_wer"), (int, float)):
            score = f": {100 * report['base_wer']:.1f}% → {100 * report['tuned_wer']:.1f}% word errors"
            # `verdict` says whether the gain is more than luck on the clips it
            # was scored on; older reports only have `improved`.
            if report["tuned_wer"] >= report["base_wer"] or report.get("verdict") == "worse":
                score += ", no better than the base"
            elif report.get("verdict") == "unclear":
                score += ", not a clear gain yet"
            elif "verdict" not in report and not report.get("improved"):
                score += ", no better than the base"
        who = "your voice" if prof.name == "default" else f"voice “{prof.name}”"
        out[key] = ModelSpec(key, "mlx", "parakeet", model_path(prof),
                             f"Parakeet TDT 0.6B v2, trained on {who}{score}", 2.4)
    return out

# Preferred default model, best first. `default_model()` returns the first whose
# backend is available here — so a Mac lands on Parakeet, everyone else on the
# tiny faster-whisper base (fast first run; larger models are one click away).
DEFAULT_PREFERENCE: tuple[str, ...] = ("parakeet-v2", "fw-base", "fw-large-v3")
