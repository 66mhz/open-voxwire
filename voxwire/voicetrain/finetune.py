"""Fine-tune Parakeet (or Whisper) on one speaker's recordings (a voice-training profile).

Runs on a machine with an NVIDIA GPU and the `[train]` extra installed
(docs/voice-training.md):

    python -m voicetrain.finetune <profile_dir> [--folds K] [--steps N] [--lr X] [--device cuda]

What it does, in order:
  1. reads <profile_dir>/manifest.jsonl and checks the clips (fails clearly if
     the manifest is missing, malformed or too small);
  2. scores the base model on every clip (word error rate);
  3. cross-checks: splits the sentences into K folds, and K times fine-tunes
     on the other folds and scores the one left out, so every clip is scored
     once by a model that never trained on it;
  4. compares base and tuned clip by clip and says whether the difference is
     larger than chance (`compare`);
  5. fine-tunes once more on every clip, saves model/<name>.nemo, converts it
     to model-mlx/ (what the Mac app loads, via `voicetrain.nemo_to_mlx`), and
     writes report.json.

`--base whisper-large-v3` trains Whisper instead: the same steps, run by
`voicetrain.whisper_train` with Hugging Face transformers, written to
<profile_dir>/whisper-large-v3/ (`stt.models.trained_dir`).

`--folds 0` is the older single split: train on the manifest's "train" clips,
score on its "test" clips. With a few minutes of speech that test set is a
handful of sentences, too few to tell a gain from luck, which is why the
cross-check is the default.

The defaults are sized for about 20-30 minutes of one speaker on a 12 GB GPU,
and chosen not to overfit or forget: LoRA updates only, a short run, the
tokenizer kept, the prediction network (the model's internal language model)
and joint frozen. Every choice is argued next to its constant.

Only stdlib + numpy are imported at module level; torch and NeMo load inside
`train()`, so the data checks and the scorer are testable anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from stt.models import MODELS, TRAIN_BASES
from voicetrain import publish

MANIFEST = "manifest.jsonl"
REPORT = "report.json"
MODEL_DIR = "model"              # model/<name>.nemo
MLX_DIR = "model-mlx"            # config.json + model.safetensors for parakeet-mlx
SAMPLE_RATE = 16000
REQUIRED_KEYS = ("id", "audio", "text", "split", "duration")
SPLITS = ("train", "test")

# Too little data to learn from, or to measure the result on. A real profile
# (20-30 min) has ~250-400 clips, ~10% of them test.
# LoRA trains ~12M fresh weights from zero, so it takes a higher rate and a
# longer run than full fine-tuning. Chosen on one throat-mic voice (60 clips,
# 5.4 min) by a 5-fold cross-check on 45 clips, over 30/90/180 steps and
# 1e-4/3e-4: word errors on the clips left out went 63 -> 57 (30 steps, 1e-4),
# 50 (30, 3e-4), 48 (90, 1e-4), 39 (90, 3e-4), 36 (180, 3e-4). On the 15 clips
# never used for choosing, 180 steps at 3e-4 gave 32 -> 8 errors; 30 at 1e-4
# gave 32 -> 24. One voice, recorded in one afternoon: a profile's own
# cross-check is what says whether it holds for another.
LORA_LR = 3e-4
LORA_MIN_STEPS = 180
MIN_TRAIN_CLIPS = 20
MIN_TEST_CLIPS = 3
# Cross-check by default: with K folds every clip is scored once by a model
# that trained on the other K-1 folds. Five keeps 80% of the data in each
# training run and costs five short runs before the real one.
DEFAULT_FOLDS = 5
BOOTSTRAP_RESAMPLES = 2000       # for the interval around the before/after difference
WARN_TRAIN_MINUTES = 10.0        # below this, expect a small gain at best

# ── defaults: conservative, for ~20-30 min of one speaker on a 12 GB GPU ──────
DEFAULT_BASE = "parakeet-v2"
DEFAULT_NAME = "personal"
# A tenth of the base's own peak rate (1e-4). Small data + a big model: a high
# rate memorises the prompts and forgets general English.
DEFAULT_LR = 3e-5
# 4 clips per step x 4 accumulated = 16 clips per optimizer step: the
# gradient quality of batch 16 at the memory cost of batch 4.
DEFAULT_BATCH = 4
DEFAULT_ACCUMULATE = 4
# Freeze the lower 12 of the 24 encoder layers (and the subsampling front end
# below them). Halves the trained weights, so gradients + optimizer state fit
# in ~3.6 GB instead of ~7.3 GB, and frozen layers keep no activations for the
# backward pass. The upper layers are where the accent and the throat mic's
# missing consonants get mapped to sounds; --freeze-layers 0 trains them all
# (~12-13 GB: too much for a 12 GB card). No activation checkpointing: NeMo's
# Conformer encoder has no switch for it, and it would barely help, since the
# budget here is weights + optimizer state, not activations.
DEFAULT_FREEZE_LAYERS = 12
# About 10 passes over the train clips, clamped: enough to adapt, short of
# memorising. 300 clips at 16 per step -> ~190 steps.
DEFAULT_EPOCHS = 10
MIN_STEPS, MAX_STEPS = 30, 600
WARMUP_RATIO = 0.1               # ramp the rate up over the first 10% of steps
WEIGHT_DECAY = 1e-3              # the base model's own setting
GRAD_CLIP = 1.0
# Longer train clips are skipped: activation memory grows with clip length, and
# a prompt is one sentence (the recorder caps a clip at 30 s anyway).
MAX_TRAIN_SECONDS = 20.0


class TrainingDataError(ValueError):
    """The profile can't be trained on as it is. The message says why and what to do."""


@dataclass(frozen=True)
class Clip:
    id: str
    audio: Path          # absolute path to the 16 kHz mono wav
    text: str            # the prompt, cased and punctuated
    split: str           # "train" | "test"
    duration: float      # seconds


# ── data (pure, no torch) ───────────────────────────────────────────────────
def load_manifest(profile_dir: str | Path, check_audio: bool = True) -> list[Clip]:
    """Every clip in <profile_dir>/manifest.jsonl, checked against the contract.

    Unknown keys are ignored. Raises TrainingDataError naming the line for a
    malformed entry, an audio path outside the profile, a duplicate id, or a
    missing clip file; with `check_audio`, also for a clip that is not 16 kHz mono.
    """
    root = Path(profile_dir).resolve()
    path = root / MANIFEST
    if not path.is_file():
        raise TrainingDataError(
            f"{path}: no manifest. Record some clips first (docs/voice-training.md), "
            "then point the trainer at the profile folder.")
    clips: list[Clip] = []
    seen: set[str] = set()
    missing: list[str] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name} line {lineno}"
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TrainingDataError(f"{where}: not valid JSON ({exc.msg})") from None
        if not isinstance(entry, dict):
            raise TrainingDataError(f"{where}: expected a JSON object")
        absent = [k for k in REQUIRED_KEYS if k not in entry]
        if absent:
            raise TrainingDataError(f"{where}: missing {', '.join(absent)}")
        cid, text, split = str(entry["id"]), entry["text"], entry["split"]
        if cid in seen:
            raise TrainingDataError(f"{where}: duplicate id {cid!r}")
        seen.add(cid)
        if split not in SPLITS:
            raise TrainingDataError(f"{where}: split must be 'train' or 'test', not {split!r}")
        if not isinstance(text, str) or not text.strip():
            raise TrainingDataError(f"{where}: empty text")
        try:
            duration = float(entry["duration"])
        except (TypeError, ValueError):
            raise TrainingDataError(f"{where}: duration is not a number") from None
        if not duration > 0:
            raise TrainingDataError(f"{where}: duration must be positive")
        audio = (root / str(entry["audio"])).resolve()
        if not audio.is_relative_to(root):
            raise TrainingDataError(f"{where}: audio path {entry['audio']!r} leaves the profile folder")
        if not audio.is_file():
            missing.append(str(entry["audio"]))
        clips.append(Clip(cid, audio, text.strip(), split, duration))
    if missing:
        more = f" (and {len(missing) - 3} more)" if len(missing) > 3 else ""
        raise TrainingDataError(f"{len(missing)} clip file(s) in the manifest are missing: "
                                f"{', '.join(missing[:3])}{more}")
    if check_audio:
        _check_audio_format(clips)
    return clips


def _check_audio_format(clips: list[Clip]) -> None:
    import soundfile as sf

    for c in clips:
        info = sf.info(str(c.audio))
        if info.samplerate != SAMPLE_RATE or info.channels != 1:
            raise TrainingDataError(f"{c.audio.name}: {info.samplerate} Hz x {info.channels} ch; "
                                    f"clips must be {SAMPLE_RATE} Hz mono, as Voxwire records them")


def split_clips(clips: list[Clip]) -> tuple[list[Clip], list[Clip]]:
    """(train, test). Train drops clips over MAX_TRAIN_SECONDS (memory); test keeps all."""
    train = [c for c in clips if c.split == "train" and c.duration <= MAX_TRAIN_SECONDS]
    test = [c for c in clips if c.split == "test"]
    return train, test


def check_enough(train: list[Clip], test: list[Clip]) -> list[str]:
    """Raise TrainingDataError when there's too little to train on or score with;
    return warnings (to print) when there's enough to run but not to expect much."""
    if len(train) < MIN_TRAIN_CLIPS or len(test) < MIN_TEST_CLIPS:
        raise TrainingDataError(
            f"too little data: {len(train)} train / {len(test)} test clips; need at least "
            f"{MIN_TRAIN_CLIPS} / {MIN_TEST_CLIPS}. Record more prompts (aim for 20-30 minutes).")
    warnings = []
    if minutes(train) < WARN_TRAIN_MINUTES:
        warnings.append(f"only {minutes(train):.1f} min of training speech; expect a small gain "
                        "at best (aim for 20-30 minutes)")
    return warnings


def minutes(clips: list[Clip]) -> float:
    return sum(c.duration for c in clips) / 60


def training_text(text: str) -> str:
    """The transcript the model learns to write: the prompt as recorded, cased and
    punctuated like Parakeet's own output, with typographic quotes and dashes
    made ASCII (the tokenizer has no tokens for them)."""
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = re.sub(r"\s*[–—]\s*", " - ", text)
    return re.sub(r"\s+", " ", text).strip()


def write_nemo_manifest(clips: list[Clip], path: str | Path) -> Path:
    """A NeMo ASR manifest: one {"audio_filepath", "duration", "text"} per line."""
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        for c in clips:
            f.write(json.dumps({"audio_filepath": str(c.audio), "duration": c.duration,
                                "text": training_text(c.text)}, ensure_ascii=False) + "\n")
    return path


# ── scoring (pure; the same rule as scripts/fusion_eval.py) ─────────────────
WER_RULE = ("numbers spelled out first ($75.60 -> seventy five dollars sixty cents, 3:30 -> "
            "three thirty, 2.3 -> two point three, 40% -> forty percent, 21st -> twenty first), "
            "and dropped between number words; lowercase; curly apostrophes made straight; "
            "hyphens, dashes and slashes split words; every other character except a-z, 0-9 "
            "and apostrophes dropped; apostrophes removed; corpus WER = word edits / reference "
            "words")

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth",
            "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
_NUMBER_WORDS = set(_ONES) | set(_TENS[2:]) | {"hundred", "thousand", "million", "point"}
_MONTHS = ("january february march april may june july august september october november "
           "december").split()


def _int_words(n: int) -> str:
    """0..999,999,999 as words, no 'and': 406 -> 'four hundred six'."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    for size, name in ((1_000_000, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            rest = n % size
            return f"{_int_words(n // size)} {name}" + (f" {_int_words(rest)}" if rest else "")
    return str(n)


def _ordinal_words(n: int) -> str:
    head, _, last = _int_words(n).rpartition(" ")
    last = _ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return f"{head} {last}".strip()


def spell_numbers(text: str) -> str:
    """Write digits as the words a speaker says, so a transcript that types "3:30"
    scores the same as one that writes "three thirty". Scoring only: the model
    still learns the prompt's own form."""
    def num(s: str) -> str:
        s = s.replace(",", "")
        return _int_words(int(s)) if s.isdigit() and len(s) <= 9 else s

    text = re.sub(r"\$(\d[\d,]*)\.(\d\d)\b",
                  lambda m: f"{num(m.group(1))} dollars {num(m.group(2))} cents", text)
    text = re.sub(r"\$(\d[\d,]*)", lambda m: f"{num(m.group(1))} dollars", text)
    text = re.sub(r"\b(\d{1,2}):(\d\d)\b", lambda m: num(m.group(1)) + " " + (
        "o'clock" if m.group(2) == "00" else ("oh " + _ONES[int(m.group(2))])
        if m.group(2).startswith("0") else num(m.group(2))), text)
    text = re.sub(r"\b(\d+)\.(\d+)\b", lambda m: f"{num(m.group(1))} point "
                  + " ".join(_ONES[int(d)] for d in m.group(2)), text)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _ordinal_words(int(m.group(1))), text)
    # "March 21" and "march 21" alike: twenty-first. Case must not change the
    # words scored, nor the fold a sentence lands in.
    text = re.sub(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})\b",
                  lambda m: f"{m.group(1)} {_ordinal_words(int(m.group(2)))}", text, flags=re.IGNORECASE)
    text = re.sub(r"(\d)\s*%", r"\1 percent", text)
    return re.sub(r"\b\d[\d,]*\b", lambda m: num(m.group(0)), text)


def words(text: str) -> list[str]:
    """Lowercase words with punctuation dropped, hyphens split and numbers spelled
    out, so "Stash the changes." and "stash the changes" score the same, and so do
    "at 3:30" and "at three thirty"."""
    text = spell_numbers(text).lower().replace("’", "'")
    text = re.sub(r"[-–—/]", " ", text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    out = text.replace("'", "").split()
    # "four hundred and six" == "four hundred six"
    return [w for i, w in enumerate(out) if not (
        w == "and" and 0 < i < len(out) - 1 and out[i - 1] in _NUMBER_WORDS | {"dollars", "dollar"}
        and out[i + 1] in _NUMBER_WORDS)]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance: substitutions + deletions + insertions."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def corpus_wer(refs: list[str], hyps: list[str]) -> tuple[float, int, int]:
    """(WER, word edits, reference words) over all pairs, after `words()`."""
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    edits = sum(edit_distance(words(r), words(h)) for r, h in zip(refs, hyps))
    total = sum(len(words(r)) for r in refs)
    return (edits / total if total else 0.0), edits, total


def clip_errors(refs: list[str], hyps: list[str]) -> list[tuple[int, int]]:
    """(word edits, reference words) for each pair, after `words()`."""
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    return [(edit_distance(words(r), words(h)), len(words(r))) for r, h in zip(refs, hyps)]


def rate_interval(errors: list[tuple[int, int]], resamples: int = BOOTSTRAP_RESAMPLES,
                  seed: int = 0) -> tuple[float, float]:
    """A 95% interval for one model's word error rate, by resampling clips: how
    far the rate would move with a different set of sentences."""
    e = np.array([x for x, _ in errors], dtype=np.int64)
    w = np.array([x for _, x in errors], dtype=np.int64)
    if not len(e) or not w.sum():
        raise ValueError("rate_interval needs clips with reference words")
    pick = np.random.default_rng(seed).integers(0, len(e), size=(resamples, len(e)))
    rates = e[pick].sum(1) / np.maximum(w[pick].sum(1), 1)
    lo, hi = (float(v) for v in np.percentile(rates, [2.5, 97.5]))
    return round(lo, 4), round(hi, 4)


def compare(base: list[tuple[int, int]], tuned: list[tuple[int, int]],
            resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0) -> dict:
    """Is the tuned model better than the base on these clips, or is it luck?

    `base` and `tuned` are `clip_errors` for the same clips in the same order.
    Returns both corpus rates, the change in percentage points (negative =
    fewer errors), and a 95% interval for that change from a paired bootstrap:
    the clips are resampled with replacement, both models scored on each
    resample, and the middle 95% of the differences kept. A few sentences carry
    most of the errors, so resampling clips (not words) is what shows how much
    the number would move with a different set of sentences.

    `verdict` is "better" only when the whole interval is below zero, "worse"
    when it is all above, else "unclear": the difference is within what a
    different draw of sentences would produce.
    """
    if len(base) != len(tuned) or not base:
        raise ValueError("compare needs the same, non-empty clips for both models")
    be = np.array([e for e, _ in base], dtype=np.int64)
    te = np.array([e for e, _ in tuned], dtype=np.int64)
    n_words = np.array([w for _, w in base], dtype=np.int64)
    total = int(n_words.sum())
    if total == 0:
        raise ValueError("compare needs reference words")
    pick = np.random.default_rng(seed).integers(0, len(be), size=(resamples, len(be)))
    picked_words = np.maximum(n_words[pick].sum(1), 1)
    diffs = (te[pick].sum(1) - be[pick].sum(1)) / picked_words
    lo, hi = (float(v) for v in np.percentile(diffs, [2.5, 97.5]))
    return {
        "base_wer": round(int(be.sum()) / total, 4), "tuned_wer": round(int(te.sum()) / total, 4),
        "base_word_errors": int(be.sum()), "tuned_word_errors": int(te.sum()), "words": total,
        "change_points": round(100 * (int(te.sum()) - int(be.sum())) / total, 2),
        "change_ci95_points": [round(100 * lo, 2), round(100 * hi, 2)],
        "verdict": "better" if hi < 0 else "worse" if lo > 0 else "unclear",
        "clips": len(be), "clips_better": int((te < be).sum()), "clips_worse": int((te > be).sum()),
    }


# ── folds (pure) ────────────────────────────────────────────────────────────
def fold_assignments(clips: list[Clip], folds: int) -> dict[str, int]:
    """The fold each clip is scored in, by clip id. Clips that read the same
    sentence share a fold, so a sentence is never trained on and scored at once.
    Sentences are ordered by a hash of their words and dealt out in turn: the
    folds come out the same size, and the same recordings always split the same
    way, whatever order they were read in."""
    def key(c: Clip) -> str:
        return " ".join(words(c.text))

    order = sorted({key(c) for c in clips}, key=lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
    fold = {t: i % folds for i, t in enumerate(order)}
    return {c.id: fold[key(c)] for c in clips}


def check_enough_folds(clips: list[Clip], folds: int) -> list[str]:
    """Like `check_enough`, for a cross-check: every run trains on the clips
    outside one fold, and every fold needs something to score."""
    if folds < 2:
        raise TrainingDataError("--folds must be 0 (single split) or at least 2")
    assigned = fold_assignments(clips, folds)
    sizes = [sum(1 for c in clips if assigned[c.id] == k) for k in range(folds)]
    trainable = [c for c in clips if c.duration <= MAX_TRAIN_SECONDS]
    smallest_train = min(sum(1 for c in trainable if assigned[c.id] != k) for k in range(folds))
    if min(sizes) < 1 or smallest_train < MIN_TRAIN_CLIPS:
        need = math.ceil(MIN_TRAIN_CLIPS * folds / (folds - 1))
        raise TrainingDataError(
            f"too little data: {len(clips)} clips; a {folds}-fold cross-check needs at least "
            f"{need}. Record more prompts (aim for 20-30 minutes).")
    warnings = []
    if minutes(trainable) < WARN_TRAIN_MINUTES:
        warnings.append(f"only {minutes(trainable):.1f} min of speech; expect a small gain "
                        "at best (aim for 20-30 minutes)")
    return warnings


# ── run plan (pure) ─────────────────────────────────────────────────────────
def auto_steps(n_train: int, batch_size: int, accumulate: int, epochs: int = DEFAULT_EPOCHS,
               min_steps: int = MIN_STEPS) -> int:
    """Optimizer steps for about `epochs` passes over the train clips, clamped
    to `min_steps`..MAX_STEPS (LoRA passes LORA_MIN_STEPS: a small profile needs
    many passes before its fresh weights have learned anything)."""
    per_epoch = math.ceil(n_train / (batch_size * accumulate))
    return max(min_steps, min(MAX_STEPS, per_epoch * epochs))


def estimate_static_gb(total_params: int, trainable_params: int) -> float:
    """GPU memory the weights, gradients and AdamW state take before any
    activations: fp32 weights for every parameter, plus an fp32 gradient and two
    fp32 moments for each trained one. Activations (bf16) add ~1-3 GB at batch 4."""
    return (4 * total_params + 12 * trainable_params) / 1e9


def is_whisper(base: str) -> bool:
    """Is `base` a Whisper training base (trained by voicetrain.whisper_train)?"""
    return base in TRAIN_BASES and MODELS[base].engine == "whisper"


def resolve_base(base: str) -> tuple[str, bool]:
    """(what to load, is_local_file) for --base: a TRAIN_BASES key or a .nemo path."""
    if base in TRAIN_BASES:
        return TRAIN_BASES[base], False
    if base.endswith(".nemo") and Path(base).is_file():
        return str(Path(base).resolve()), True
    raise TrainingDataError(f"--base {base!r}: not a known base ({', '.join(TRAIN_BASES)}) "
                            "nor an existing .nemo file")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m voicetrain.finetune",
        description="Fine-tune Parakeet or Whisper on a voice-training profile; writes model-mlx/ "
                    "and report.json into the profile folder (Whisper: into <profile>/<base>/).")
    ap.add_argument("profile_dir", type=Path, help="folder holding manifest.jsonl and clips/")
    ap.add_argument("--base", default=DEFAULT_BASE,
                    help=f"base model: {', '.join(TRAIN_BASES)} or a .nemo path (default {DEFAULT_BASE})")
    ap.add_argument("--name", default=DEFAULT_NAME, help="writes model/<name>.nemo (default %(default)s)")
    ap.add_argument("--folds", type=int, default=DEFAULT_FOLDS,
                    help="cross-check: score every clip with a model trained on the other folds, then "
                         "train the saved model on all of them (default %(default)s; 0 = the manifest's "
                         "single train/test split)")
    ap.add_argument("--cv-only", action="store_true",
                    help="run the cross-check and write cv-<name>.json, but train and save no model: "
                         "for trying settings without replacing the model you use")
    ap.add_argument("--steps", type=int, default=None,
                    help=f"optimizer steps (default: ~{DEFAULT_EPOCHS} epochs, at least {LORA_MIN_STEPS} "
                         f"for lora and {MIN_STEPS} for full, at most {MAX_STEPS})")
    ap.add_argument("--method", choices=("lora", "full"), default="lora",
                    help="lora: low-rank updates on every encoder layer, nothing else trains; full: "
                         "retrain the upper encoder layers (default %(default)s: on a few minutes of "
                         "one voice, full fine-tuning made the model worse, LoRA didn't)")
    ap.add_argument("--lora-rank", type=int, default=16, help="LoRA rank (default %(default)s)")
    ap.add_argument("--lora-alpha", type=float, default=32.0, help="LoRA scale numerator (default %(default)g)")
    ap.add_argument("--lr", type=float, default=None,
                    help=f"peak learning rate (default {DEFAULT_LR:g} full, {LORA_LR:g} lora; "
                         "Whisper: see voicetrain/whisper_train.py)")
    ap.add_argument("--batch-size", type=int, default=None,
                    help=f"clips per forward pass (default {DEFAULT_BATCH}; Whisper 4)")
    ap.add_argument("--accumulate", type=int, default=None,
                    help=f"batches per optimizer step (default {DEFAULT_ACCUMULATE}; Whisper 2)")
    ap.add_argument("--lora-decoder", action="store_true",
                    help="Whisper only: LoRA on the decoder's layers too (off: the decoder is "
                         "Whisper's language model, and a few hundred prompts would teach it those sentences)")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false",
                    help="Whisper only: keep every activation instead of recomputing them in the "
                         "backward pass (faster, needs more GPU memory)")
    ap.add_argument("--freeze-layers", type=int, default=None,
                    help=f"--method full only: freeze the lower N encoder layers + subsampling "
                         f"(default {DEFAULT_FREEZE_LAYERS}; 0 trains all)")
    ap.add_argument("--train-decoder", action="store_true",
                    help="--method full only: also train the prediction network and joint "
                         "(off: keeps the language prior)")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                    help="cuda for a real run; cpu only for a few-step smoke test")
    ap.add_argument("--precision", choices=("auto", "bf16-mixed", "16-mixed", "32"), default="auto",
                    help="auto: bf16-mixed on a GPU that supports it, else 32")
    ap.add_argument("--workers", type=int, default=2, help="data-loader workers (default %(default)s)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    whisper = is_whisper(args.base)
    if whisper:
        from voicetrain import whisper_train as wt
        if args.method != "lora":
            ap.error("Whisper trains with --method lora only")
    if args.batch_size is None:
        args.batch_size = wt.BATCH if whisper else DEFAULT_BATCH
    if args.accumulate is None:
        args.accumulate = wt.ACCUMULATE if whisper else DEFAULT_ACCUMULATE
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.name):
        ap.error("--name: letters, digits, '.', '-' or '_' (it becomes a file name)")
    for flag in ("batch_size", "accumulate"):
        if getattr(args, flag) < 1:
            ap.error(f"--{flag.replace('_', '-')} must be at least 1")
    if args.steps is not None and args.steps < 1:
        ap.error("--steps must be at least 1")
    if args.folds < 0 or args.folds == 1:
        ap.error("--folds must be 0 (single split) or at least 2")
    if args.cv_only and not args.folds:
        ap.error("--cv-only needs --folds of 2 or more")
    if args.lr is None:
        args.lr = wt.LORA_LR if whisper else LORA_LR if args.method == "lora" else DEFAULT_LR
    if not args.lr > 0:
        ap.error("--lr must be positive")
    if args.lora_rank < 1:
        ap.error("--lora-rank must be at least 1")
    # These two shape full fine-tuning only; LoRA trains its own small updates
    # on every encoder layer and nothing else, so accepting them there would
    # record a setting that never took effect.
    if args.method == "lora":
        for flag, given in (("--train-decoder", args.train_decoder),
                            ("--freeze-layers", args.freeze_layers is not None)):
            if given:
                ap.error(f"{flag} is for --method full; LoRA leaves the decoder as shipped "
                         "and adapts every encoder layer")
    if args.freeze_layers is None:
        args.freeze_layers = DEFAULT_FREEZE_LAYERS
    if args.freeze_layers < 0:
        ap.error("--freeze-layers must be 0 or more")
    return args


# ── training (torch + NeMo, lazy) ───────────────────────────────────────────
def _log(msg: str) -> None:
    print(f"[voicetrain] {msg}", flush=True)


def _write_json_atomic(path: Path, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _transcribe(model, clips: list[Clip], batch_size: int) -> list[str]:
    out = model.transcribe([str(c.audio) for c in clips], batch_size=batch_size, verbose=False)
    if isinstance(out, tuple):       # older NeMo: (best, all) for RNNT models
        out = out[0]
    return [(h.text if hasattr(h, "text") else str(h)).strip() for h in out]


def _freeze(model, freeze_layers: int, train_decoder: bool) -> list:
    """Freeze what we don't train; return the frozen modules (kept in eval mode
    during training, so their dropout and BatchNorm statistics stay as shipped)."""
    n_layers = len(model.encoder.layers)
    if freeze_layers >= n_layers:
        raise TrainingDataError(f"--freeze-layers {freeze_layers} leaves none of the "
                                f"{n_layers} encoder layers to train")
    frozen = []
    # The preprocessor (mel features) has no learned weights; freezing it is a
    # guard in case a future base adds some.
    model.preprocessor.freeze()
    if freeze_layers:
        frozen.append(model.encoder.pre_encode)
        frozen.extend(model.encoder.layers[:freeze_layers])
    if not train_decoder:
        # The prediction network is the model's internal language model: train
        # it on a few hundred prompts and it starts expecting those sentences.
        frozen += [model.decoder, model.joint]
    for module in frozen:
        for p in module.parameters():
            p.requires_grad_(False)
    return frozen


def _add_lora(model, rank: int, alpha: float) -> tuple[list, list]:
    """LoRA on every Linear inside the encoder's layers: each learns a low-rank
    update B @ A next to its frozen weight, and nothing else trains. With a few
    minutes of one voice this has far less room to forget what the base model
    knows than retraining whole layers. BatchNorm statistics stay as shipped (a
    few minutes of audio would otherwise overwrite them). Returns (modules to
    keep in eval mode, the wrapped layers for `_merge_lora`)."""
    import math

    import torch

    class LoRALinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.scale = alpha / rank
            self.lora_a = torch.nn.Parameter(base.weight.new_zeros(rank, base.in_features))
            self.lora_b = torch.nn.Parameter(base.weight.new_zeros(base.out_features, rank))
            torch.nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))   # B = 0: starts as the base

        def forward(self, x):
            return self.base(x) + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scale

    for p in model.parameters():
        p.requires_grad_(False)
    model.preprocessor.freeze()
    targets = [(parent, name, child) for layer in model.encoder.layers for parent in layer.modules()
               for name, child in parent.named_children() if isinstance(child, torch.nn.Linear)]
    wrapped = []
    for parent, name, child in targets:
        lora = LoRALinear(child)
        setattr(parent, name, lora)
        wrapped.append((parent, name, lora))
    keep_eval = [m for m in model.encoder.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    keep_eval += [model.encoder.pre_encode, model.decoder, model.joint]
    return keep_eval, wrapped


def _merge_lora(wrapped: list) -> None:
    """Fold each LoRA update into its Linear (W += scale * B @ A) and put the plain
    Linear back, so the saved model has the base architecture and converts to MLX
    like any other."""
    import torch

    with torch.no_grad():
        for parent, name, lora in wrapped:
            lora.base.weight += (lora.lora_b @ lora.lora_a) * lora.scale
            setattr(parent, name, lora.base)


def tdt_nll(label_logits, duration_logits, labels, act_lens, label_lens,
            blank: int, durations: list[int], sigma: float = 0.0):
    """Per-utterance negative log-likelihood under the TDT loss (Xu et al. 2023,
    "Efficient Sequence Transduction by Jointly Predicting Tokens and Durations",
    eq. 7), in plain PyTorch on any device. Used only for CPU smoke runs: NeMo's
    TDT kernel is CUDA-only, and its reference version hard-codes `.cuda()`.

    label_logits (B, T, U+1, V+1), duration_logits (B, T, U+1, D), labels (B, U).
    alpha(t, u) sums blank arcs (duration > 0) from (t-d, u) and token arcs
    (duration >= 0) from (t-d, u-1); every state has at least one incoming arc,
    so no -inf floor is needed. Ignores TDT's `omega` (an auxiliary RNNT term).
    """
    import torch

    lp = torch.log_softmax(label_logits.float(), -1) - sigma
    dp = torch.log_softmax(duration_logits.float(), -1)
    B, T, U1, V1 = lp.shape
    U = U1 - 1
    blank_lp = lp[..., blank]                                           # (B, T, U+1)
    y = labels[:, :U].long().clamp(0, V1 - 1)
    emit_lp = lp[:, :, :U].gather(3, y[:, None, :, None].expand(B, T, U, 1)).squeeze(3)  # (B, T, U)
    alpha = [[None] * U1 for _ in range(T)]
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                alpha[0][0] = lp.new_zeros(B)
                continue
            terms = []
            for n, d in enumerate(durations):
                if t - d < 0:
                    continue
                if d > 0:
                    terms.append(alpha[t - d][u] + blank_lp[:, t - d, u] + dp[:, t - d, u, n])
                if u > 0:
                    terms.append(alpha[t - d][u - 1] + emit_lp[:, t - d, u - 1] + dp[:, t - d, u - 1, n])
            alpha[t][u] = torch.logsumexp(torch.stack(terms), 0)
    A = torch.stack([torch.stack(row) for row in alpha])               # (T, U+1, B)
    b = torch.arange(B, device=lp.device)
    tb, ub = act_lens.long().to(lp.device), label_lens.long().to(lp.device)
    finals = []
    for n, d in enumerate(durations):
        if d == 0:
            continue
        t0 = (tb - d).clamp(min=0)
        term = A[t0, ub, b] + blank_lp[b, t0, ub] + dp[b, t0, ub, n]
        finals.append(torch.where(tb - d >= 0, term, torch.full_like(term, float("-inf"))))
    return -torch.logsumexp(torch.stack(finals), 0)


_NEG = -1.0e9     # "impossible" in log space: finite, so gradients stay finite too


def tdt_nll_fast(label_logits, duration_logits, labels, act_lens, label_lens,
                 blank: int, durations: list[int], sigma: float = 0.0):
    """`tdt_nll`, vectorized: one step per frame instead of one per lattice cell,
    so it is fast enough to train with on a GPU (and on a CPU). Within a frame,
    the duration-0 token arcs chain alpha(t, u-1) -> alpha(t, u); that chain is a
    running log-sum, computed with logcumsumexp:
        alpha(t, u) = S(u) + logcumsumexp_k<=u( base(k) - S(k) ),  S(u) = sum_{j<u} w(j)
    where base(k) gathers every arc arriving from earlier frames and w(j) is the
    duration-0 token arc weight. Matches `tdt_nll` (see the tests)."""
    import torch

    lp = torch.log_softmax(label_logits.float(), -1) - sigma
    dp = torch.log_softmax(duration_logits.float(), -1)
    B, T, U1, V1 = lp.shape
    U = U1 - 1
    blank_lp = lp[..., blank]                                           # (B, T, U+1)
    y = labels[:, :U].long().clamp(0, V1 - 1)
    emit_lp = lp[:, :, :U].gather(3, y[:, None, :, None].expand(B, T, U, 1)).squeeze(3)  # (B, T, U)
    neg = lp.new_full((B, U1), _NEG)
    first = torch.cat([lp.new_zeros(B, 1), lp.new_full((B, U), _NEG)], 1)
    d0 = durations.index(0) if 0 in durations else None
    rows = []
    for t in range(T):
        base = first if t == 0 else neg
        for n, d in enumerate(durations):
            if d == 0 or t - d < 0:
                continue
            prev = rows[t - d]                                          # alpha(t-d, :)
            blank_arc = prev + blank_lp[:, t - d] + dp[:, t - d, :, n]
            token_arc = prev[:, :U] + emit_lp[:, t - d] + dp[:, t - d, :U, n]
            token_arc = torch.cat([neg[:, :1], token_arc], 1)          # lands on u = 1..U
            base = torch.logsumexp(torch.stack([base, blank_arc, token_arc]), 0)
        if d0 is not None and U > 0:
            w = emit_lp[:, t] + dp[:, t, :U, d0]                         # (B, U)
            S = torch.cat([lp.new_zeros(B, 1), torch.cumsum(w, 1)], 1)   # (B, U+1)
            row = S + torch.logcumsumexp(base - S, 1)
        else:
            row = base
        rows.append(row)
    A = torch.stack(rows)                                               # (T, B, U+1)
    b = torch.arange(B, device=lp.device)
    tb, ub = act_lens.long().to(lp.device), label_lens.long().to(lp.device)
    finals = []
    for n, d in enumerate(durations):
        if d == 0:
            continue
        t0 = (tb - d).clamp(min=0)
        term = A[t0, b, ub] + blank_lp[b, t0, ub] + dp[b, t0, ub, n]
        finals.append(torch.where(tb - d >= 0, term, torch.full_like(term, _NEG)))
    return -torch.logsumexp(torch.stack(finals), 0)


def _torch_tdt_loss(model) -> None:
    """Swap the TDT loss function inside NeMo's RNNTLoss wrapper for
    `tdt_nll_fast`, plain PyTorch on any device. NeMo's own TDT loss is a numba
    CUDA kernel compiled at run time: it needs libNVVM from a CUDA toolkit whose
    version the driver accepts, and numba's CUDA support for that toolkit, which
    is the most fragile part of a GPU setup. This needs neither. The wrapper keeps
    its reduction and the joint's fused loss keeps pointing at the same wrapper.
    Leaves out TDT's auxiliary `omega` term (a small regulariser)."""
    import torch

    loss_name, kwargs = model.extract_rnnt_loss_cfg(model.cfg.get("loss", None))
    if loss_name != "tdt":
        return
    durations = [int(d) for d in kwargs.durations]
    sigma = float(kwargs.get("sigma", 0.0))
    blank = model.loss._blank

    class TDTLossTorch(torch.nn.Module):
        reduction = None            # the wrapper sets this around each call

        def forward(self, acts, labels, act_lens, label_lens):
            n = len(durations)
            return tdt_nll_fast(acts[..., :-n], acts[..., -n:], labels, act_lens, label_lens,
                                blank, durations, sigma)

    model.loss._loss = TDTLossTorch()


def _plain_greedy_decoding(model) -> None:
    """Score with ordinary greedy decoding, not NeMo's CUDA-graph decoder. The
    graph decoder compiles a kernel at run time, and a driver older than the
    CUDA toolkit torch was built with rejects it (CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
    seen with driver 590 and torch cu132). Same results, a little slower."""
    from omegaconf import open_dict

    cfg = model.cfg.decoding
    with open_dict(cfg):
        if "greedy" in cfg:
            cfg.greedy.use_cuda_graph_decoder = False
    model.change_decoding_strategy(cfg, verbose=False)


def _remove_lora(wrapped: list) -> None:
    """Put each plain Linear back without folding the update in: the model is the
    base again, exactly (LoRA never touches the base weights while training)."""
    for parent, name, lora in wrapped:
        setattr(parent, name, lora.base)


def train(args: argparse.Namespace) -> dict:
    if is_whisper(args.base):
        from voicetrain import whisper_train
        return whisper_train.train(args)
    profile = args.profile_dir.resolve()
    clips = load_manifest(profile)
    folds = args.folds
    if folds:
        warnings = check_enough_folds(clips, folds)
        fold_of = fold_assignments(clips, folds)
        final_train = [c for c in clips if c.duration <= MAX_TRAIN_SECONDS]
        scored = clips
    else:
        final_train, scored = split_clips(clips)
        warnings = check_enough(final_train, scored)
        fold_of = {}
    for w in warnings:
        _log(f"warning: {w}")
    base, local_base = resolve_base(args.base)

    import torch

    try:
        import lightning.pytorch as pl
    except ImportError:              # older NeMo stacks
        import pytorch_lightning as pl
    import nemo
    from nemo.collections.asr.models import ASRModel
    from omegaconf import OmegaConf, open_dict

    if args.device == "cuda" and not torch.cuda.is_available():
        raise TrainingDataError("--device cuda but torch sees no CUDA GPU (a CPU smoke test: --device cpu)")
    cuda = args.device == "cuda"
    precision = args.precision
    if precision == "auto":
        precision = "bf16-mixed" if cuda and torch.cuda.is_bf16_supported() else "32"
    if not cuda:
        precision = "32"             # mixed precision is a GPU feature

    if folds:
        _log(f"{len(clips)} clips ({minutes(clips):.1f} min), cross-checked in {folds} folds")
    else:
        _log(f"{len(final_train)} train clips ({minutes(final_train):.1f} min), "
             f"{len(scored)} test clips ({minutes(scored):.1f} min)")
    _log(f"loading base {base}")
    if local_base:
        model = ASRModel.restore_from(base, map_location="cpu")
    else:
        model = ASRModel.from_pretrained(model_name=base, map_location="cpu")
    device = torch.device("cuda" if cuda else "cpu")
    model = model.to(device)
    _torch_tdt_loss(model)
    _plain_greedy_decoding(model)

    t_run = time.time()
    refs = [c.text for c in scored]
    model.eval()
    _log(f"scoring the base model on {len(scored)} clips")
    # One clip at a time, as dictation runs: a padded batch can change a word.
    base_hyps = _transcribe(model, scored, 1)
    base_errors = clip_errors(refs, base_hyps)

    lora = args.method == "lora"
    # LoRA never changes a base weight, so taking the adapters off restores the
    # base exactly. Full fine-tuning does, so each run starts from a saved copy.
    snapshot = None if lora or not folds else {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sizes: dict = {}

    def fit(train_clips: list[Clip], tag: str) -> tuple[list, list, int, float]:
        """Adapt the base model on `train_clips`. Returns (the LoRA layers, the
        loss curve, steps, seconds); the model is left adapted, in train mode."""
        steps = args.steps or auto_steps(len(train_clips), args.batch_size, args.accumulate,
                                         min_steps=LORA_MIN_STEPS if lora else MIN_STEPS)
        pl.seed_everything(args.seed, workers=True)
        wrapped = []
        if lora:
            frozen, wrapped = _add_lora(model, args.lora_rank, args.lora_alpha)
        else:
            for p in model.parameters():
                p.requires_grad_(True)
            frozen = _freeze(model, args.freeze_layers, args.train_decoder)
        if not sizes:
            sizes["total"] = sum(p.numel() for p in model.parameters())
            sizes["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            sizes["est_gb"] = estimate_static_gb(sizes["total"], sizes["trainable"])
            _log(f"training {sizes['trainable'] / 1e6:.0f}M of {sizes['total'] / 1e6:.0f}M parameters "
                 f"(weights + grads + optimizer ~{sizes['est_gb']:.1f} GB before activations)")
            if cuda:
                free = torch.cuda.mem_get_info()[0] / 1e9
                if free < sizes["est_gb"] + 2:
                    _log(f"warning: only {free:.1f} GB free on the GPU; this run needs "
                         f"~{sizes['est_gb'] + 2:.0f} GB. Free the GPU, or lower --batch-size / "
                         "raise --freeze-layers.")

        with tempfile.TemporaryDirectory(prefix="voicetrain-") as work:
            work = Path(work)
            manifest = write_nemo_manifest(train_clips, work / "train_manifest.json")
            model.setup_training_data(OmegaConf.create({
                "manifest_filepath": str(manifest), "sample_rate": SAMPLE_RATE,
                "batch_size": args.batch_size, "shuffle": True, "num_workers": args.workers,
                "pin_memory": cuda, "max_duration": MAX_TRAIN_SECONDS, "min_duration": 0.1,
                "trim_silence": False, "use_lhotse": False, "use_start_end_token": False,
            }))
            optim = OmegaConf.create({
                "name": "adamw", "lr": args.lr, "betas": [0.9, 0.98], "weight_decay": WEIGHT_DECAY,
                "sched": {"name": "CosineAnnealing", "warmup_ratio": WARMUP_RATIO,
                          "min_lr": args.lr / 20, "max_steps": steps},
            })
            with open_dict(model.cfg):
                model.cfg.optim = optim      # NeMo re-reads cfg.optim when the trainer starts

            every = max(1, steps // 10)

            class TrainHooks(pl.Callback):
                """Keep the frozen modules in eval mode (Lightning switches the whole
                model to train mode), and log the mean loss every ~10% of the run."""
                def __init__(self):
                    self.window: list[float] = []
                    self.curve: list[list[float]] = []

                def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
                    for module in frozen:
                        module.eval()

                def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                    loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
                    if loss is not None:
                        self.window.append(float(loss))
                    step = trainer.global_step
                    if self.window and step > 0 and (step % every == 0 or step == steps) and \
                            (not self.curve or self.curve[-1][0] != step):
                        mean = sum(self.window) / len(self.window)
                        self.curve.append([step, round(mean, 4)])
                        self.window.clear()
                        _log(f"{tag}step {step}/{steps}  loss {mean:.4f}")

            hooks = TrainHooks()
            trainer = pl.Trainer(
                accelerator="gpu" if cuda else "cpu", devices=1, max_steps=steps,
                precision=precision, accumulate_grad_batches=args.accumulate,
                gradient_clip_val=GRAD_CLIP, logger=False, enable_checkpointing=False,
                enable_model_summary=False, enable_progress_bar=False,
                num_sanity_val_steps=0, limit_val_batches=0,
                log_every_n_steps=max(1, min(10, steps)), default_root_dir=str(work),
                callbacks=[hooks])
            model.set_trainer(trainer)   # trainer.fit -> configure_optimizers builds AdamW from cfg.optim
            _log(f"{tag}fine-tuning ({args.method}"
                 + (f", rank {args.lora_rank}" if lora else "")
                 + f") on {len(train_clips)} clips: {steps} steps, lr {args.lr:g}, batch "
                 f"{args.batch_size} x {args.accumulate}, {precision}, {args.device}")
            t0 = time.time()
            trainer.fit(model)
            seconds = time.time() - t0
        model.to(device)
        return wrapped, hooks.curve, steps, seconds

    def back_to_base(wrapped: list) -> None:
        if lora:
            _remove_lora(wrapped)
        else:
            model.load_state_dict(snapshot)
        if cuda:
            torch.cuda.empty_cache()

    train_s = 0.0
    fold_results = []
    tuned_hyps: list[str] = [""] * len(scored)
    if folds:
        for k in range(folds):
            held = [i for i, c in enumerate(scored) if fold_of[c.id] == k]
            fold_train = [c for c in final_train if fold_of[c.id] != k]
            wrapped, _, steps_k, secs = fit(fold_train, f"fold {k + 1}/{folds}: ")
            train_s += secs
            model.eval()
            hyps = _transcribe(model, [scored[i] for i in held], 1)
            for i, h in zip(held, hyps):
                tuned_hyps[i] = h
            errs = clip_errors([refs[i] for i in held], hyps)
            fold_results.append({
                "fold": k + 1, "n_train": len(fold_train), "n_scored": len(held), "steps": steps_k,
                "words": sum(base_errors[i][1] for i in held),
                "base_word_errors": sum(base_errors[i][0] for i in held),
                "tuned_word_errors": sum(e for e, _ in errs)})
            _log(f"fold {k + 1}/{folds}: {fold_results[-1]['base_word_errors']} -> "
                 f"{fold_results[-1]['tuned_word_errors']} word errors on "
                 f"{len(held)} clips it did not train on")
            back_to_base(wrapped)

    curve, steps = [], None
    if not args.cv_only:
        wrapped, curve, steps, secs = fit(final_train, "")
        train_s += secs
        if lora:
            _merge_lora(wrapped)
        model.eval()
        if not folds:
            _log("scoring the tuned model on the test clips")
            tuned_hyps = _transcribe(model, scored, 1)

    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None
    if peak_gb is not None:
        _log(f"peak GPU memory (torch.cuda.max_memory_allocated): {peak_gb} GB")

    result = compare(base_errors, clip_errors(refs, tuned_hyps), seed=args.seed)
    lo, hi = result["change_ci95_points"]
    _log(f"word errors {result['base_wer']:.2%} -> {result['tuned_wer']:.2%} "
         f"({result['base_word_errors']} -> {result['tuned_word_errors']} of {result['words']} words, "
         f"{result['clips']} clips): {result['change_points']:+.1f} points, 95% interval "
         f"{lo:+.1f} to {hi:+.1f}: {result['verdict']}")

    report = {
        "base_model": base, "base_wer": result["base_wer"], "tuned_wer": result["tuned_wer"],
        "improved": result["verdict"] == "better", "verdict": result["verdict"],
        "change_points": result["change_points"], "change_ci95_points": result["change_ci95_points"],
        "clips_better": result["clips_better"], "clips_worse": result["clips_worse"],
        "eval": f"{folds}-fold cross-check" if folds else "single split", "folds": folds,
        "method": args.method, "lora_rank": args.lora_rank if lora else None,
        "n_train": len(final_train), "n_test": len(scored),
        "train_minutes": round(minutes(final_train), 2), "test_minutes": round(minutes(scored), 2),
        "test_words": result["words"], "base_word_errors": result["base_word_errors"],
        "tuned_word_errors": result["tuned_word_errors"],
        "steps": steps, "lr": args.lr, "batch_size": args.batch_size, "accumulate": args.accumulate,
        "freeze_layers": None if lora else args.freeze_layers,
        "train_decoder": False if lora else args.train_decoder,
        "trainable_params": sizes["trainable"], "total_params": sizes["total"],
        "est_static_vram_gb": round(sizes["est_gb"], 2), "peak_vram_gb": peak_gb,
        "device": args.device, "precision": precision, "seed": args.seed,
        "train_seconds": round(train_s, 1),
        "loss_curve": curve, "fold_results": fold_results,
        "wer_rule": WER_RULE,
        "nemo_version": nemo.__version__, "torch_version": torch.__version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_clips": [{"id": c.id, "ref": c.text, "base": b, "tuned": t,
                        **({"fold": fold_of[c.id] + 1} if folds else {})}
                       for c, b, t in zip(scored, base_hyps, tuned_hyps)],
    }

    if args.cv_only:
        report["total_seconds"] = round(time.time() - t_run, 1)
        out = profile / f"cv-{args.name}.json"
        _write_json_atomic(out, report)
        _log(f"wrote {out} (no model saved: --cv-only)")
        return report

    # Save without the throwaway manifest path baked into the config.
    with open_dict(model.cfg):
        for ds in ("train_ds", "validation_ds", "test_ds"):
            if ds in model.cfg and model.cfg[ds] is not None:
                model.cfg[ds].manifest_filepath = None
    report.update({"nemo": f"{MODEL_DIR}/{args.name}.nemo", "mlx_dir": MLX_DIR,
                   "total_seconds": round(time.time() - t_run, 1)})
    summary = save_and_publish(model, profile, args.name, report)
    _log(f"saved {profile / report['nemo']}")
    _log(f"converted for the Mac: {summary['out_dir']} ({summary['tensors']} tensors)")
    _log(f"wrote {profile / REPORT}")
    if result["verdict"] != "better":
        _log("the tuned model is NOT clearly better than the base on clips it did not train on "
             f"({result['tuned_wer']:.2%} vs {result['base_wer']:.2%}, {result['verdict']}); "
             "keep using the base and record more")
    return report



def save_and_publish(model, profile: Path, name: str, report: dict) -> dict:
    """Save this run's checkpoint and make it the profile's model, with its report.

    The run saves to a checkpoint of its own, so no other run can change it.
    Promotion takes turns per profile and name and switches the Mac model
    last: model/<name>.nemo first (the one it replaces kept, to put back),
    then the report.json link, then the Mac model with this run's report
    inside its version folder, in one step (voicetrain.publish). Two runs at
    once end with one run's set, never a mix, and a failure at any point
    leaves the checkpoint, the Mac model and its scores as they were."""
    from voicetrain import nemo_to_mlx

    out_dir = profile / MODEL_DIR
    out_dir.mkdir(exist_ok=True)
    nemo_path, live, link = out_dir / f"{name}.nemo", profile / MLX_DIR, profile / REPORT
    stamp = f"{os.getpid()}-{time.time_ns()}"
    run_nemo, previous = out_dir / f".{name}.nemo.{stamp}.tmp", out_dir / f".{name}.nemo.{stamp}.prev"
    try:
        model.save_to(str(run_nemo))
        with publish.one_at_a_time(nemo_path):
            had = nemo_path.exists()
            if had:
                os.link(nemo_path, previous)
            os.replace(run_nemo, nemo_path)
            try:
                if live.exists():
                    # The link points into whichever model is live, so it can be
                    # made before the switch; a model from before versions gets
                    # its own copy of its report first.
                    if not (live / REPORT).is_file() and link.is_file() and not link.is_symlink():
                        _write_json_atomic(live / REPORT, json.loads(link.read_text(encoding="utf-8")))
                    publish.link(link, f"{MLX_DIR}/{REPORT}")
                summary = nemo_to_mlx.convert(nemo_path, live, extra={
                    REPORT: json.dumps(report, indent=2, ensure_ascii=False) + "\n"})
            except BaseException:
                if had:
                    os.replace(previous, nemo_path)
                else:
                    nemo_path.unlink(missing_ok=True)
                raise
    finally:
        run_nemo.unlink(missing_ok=True)
        previous.unlink(missing_ok=True)
    if not link.is_symlink():
        try:
            publish.link(link, f"{MLX_DIR}/{REPORT}")
        except OSError:
            pass        # a first model: its scores are read from inside it anyway
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = train(args)
    except TrainingDataError as exc:
        print(f"voicetrain: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ("base_wer", "tuned_wer", "verdict", "change_points",
                                             "change_ci95_points", "n_train", "n_test",
                                             "steps", "peak_vram_gb")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
