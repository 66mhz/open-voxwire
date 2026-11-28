"""Voice-training data: the sentences a speaker reads, and the clips they record.

A profile is one speaker's recordings. It lives on this machine only, in a
git-ignored folder, and Voxwire never sends it anywhere:

    <data dir>/<profile>/
      manifest.jsonl   one JSON object per clip, rewritten atomically on change:
                       {"id", "audio", "text", "split", "duration", ...}
      clips/<id>-<random>.wav   16 kHz mono PCM16, exactly what dictation
                       transcribes; a new file for every take (older
                       profiles have clips/<id>.wav, read the same way)
      words.txt        optional: your own names and terms, one per line
      skipped.json     prompt ids you chose to skip

Two kinds of clip share the manifest. A prompt take ("source": "built-in" or
"words") is a sentence read from the page. A correction ("source":
"correction") is a real dictation you fixed afterwards: the audio is what you
said while working, the text is what you meant, and "heard" keeps what the
model wrote. Corrections are how the data grows from ordinary use.

The trainer (`voicetrain.finetune`) reads the manifest and the clips. Readers
must ignore keys they don't know; `id`, `audio`, `text`, `split` and
`duration` are the contract.

A prompt's id is a hash of its text, and its split comes from the id, so the
same sentence is always held out (or always trained on) no matter the order it
was read in, and editing prompts.txt never reshuffles clips already recorded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
PROMPTS_FILE = HERE / "prompts.txt"
DATA_DIR = Path(os.environ.get("VOXWIRE_VOICE_DATA") or HERE.parent / "voice-data")
DEFAULT_PROFILE = "default"
SAMPLE_RATE = 16000
TEST_EVERY = 10            # about 1 prompt in 10 is held out to score the tuned model
GOAL_MINUTES = 20.0        # speech to record before training; less still works, more helps
MIN_SECONDS = 0.6          # shorter than this is a mis-press, not a sentence
SILENCE_DB = -55.0         # a clip whose RMS is below this heard nobody
MAX_SECONDS = 30.0         # longer than this is a forgotten stop, not a sentence
PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
PROMPT_ID = re.compile(r"^p[0-9a-f]{10}$")
CORRECTION = "correction"  # a manifest entry's source for a fixed dictation
MAX_WORDS = 300            # words.txt: your own terms, not a dictionary
MAX_WORD_CHARS = 60
MAX_TEXT_CHARS = 600       # a correction is one dictation, not a document

# Sentences built around the speaker's own words (words.txt), so names and
# jargon the base model has never heard get recorded in context. Two per word.
WORD_TEMPLATES = (
    "Send the notes to {w} this afternoon.",
    "I talked about {w} again this morning.",
    "Open {w} and check the latest changes.",
    "Can you look up {w} for me?",
)


class ClipRejected(ValueError):
    """A recording that would teach the model the wrong thing (silence, a
    mis-press, a forgotten stop). The message says what to do instead."""


@dataclass(frozen=True)
class Prompt:
    id: str
    text: str
    source: str          # "built-in" | "words"


def prompt_id(text: str) -> str:
    return "p" + hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:10]


def split_for(pid: str) -> str:
    """'test' for about 1 prompt in TEST_EVERY, else 'train'. Pure function of the id."""
    return "test" if int(pid[1:], 16) % TEST_EVERY == 0 else "train"


def builtin_prompts(path: Path = PROMPTS_FILE) -> list[Prompt]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            out.append(Prompt(prompt_id(text), text, "built-in"))
    return out


def word_prompts(words: list[str]) -> list[Prompt]:
    out = []
    for i, w in enumerate(words):
        for k in range(2):
            text = WORD_TEMPLATES[(2 * i + k) % len(WORD_TEMPLATES)].format(w=w)
            out.append(Prompt(prompt_id(text), text, "words"))
    return out


def clean_words(lines: list[str]) -> list[str]:
    """Your own terms as a list: one per line, blanks, # comments and repeats
    (whatever the case) dropped, over-long lines cut out, at most MAX_WORDS."""
    seen, out = set(), []
    for line in lines:
        w = " ".join(str(line).split())
        if w and not w.startswith("#") and len(w) <= MAX_WORD_CHARS and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out[:MAX_WORDS]


def _rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    return 20 * np.log10(max(rms, 1e-10))


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Profile:
    """One speaker's training data. Every write takes the class lock, so the
    server's worker threads can't interleave two manifest rewrites."""

    _lock = threading.Lock()

    def __init__(self, name: str = DEFAULT_PROFILE, root: Path | None = None):
        if not PROFILE_NAME.match(name or ""):
            raise ValueError("a profile name is 1-40 letters, digits, '-' or '_'")
        self.name = name
        self.dir = Path(root or DATA_DIR) / name
        self.manifest_path = self.dir / "manifest.jsonl"
        self.clips_dir = self.dir / "clips"
        self.words_path = self.dir / "words.txt"
        self.skipped_path = self.dir / "skipped.json"

    # ── reading ──────────────────────────────────────────────────────────
    def words(self) -> list[str]:
        if not self.words_path.exists():
            return []
        return clean_words(self.words_path.read_text(encoding="utf-8").splitlines())

    def prompts(self) -> list[Prompt]:
        """Built-in prompts, then the speaker's word prompts; first one wins on a
        duplicate id."""
        seen, out = set(), []
        for p in builtin_prompts() + word_prompts(self.words()):
            if p.id not in seen:
                seen.add(p.id)
                out.append(p)
        return out

    def prompt(self, pid: str) -> Prompt | None:
        return next((p for p in self.prompts() if p.id == pid), None)

    def entries(self) -> dict[str, dict]:
        if not self.manifest_path.exists():
            return {}
        out = {}
        for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                out[e["id"]] = e
        return out

    def skipped(self) -> set[str]:
        if not self.skipped_path.exists():
            return set()
        return set(json.loads(self.skipped_path.read_text(encoding="utf-8")))

    def next_prompt(self) -> Prompt | None:
        done, skipped = self.entries(), self.skipped()
        return next((p for p in self.prompts() if p.id not in done and p.id not in skipped), None)

    def summary(self) -> dict:
        entries = self.entries()
        prompts = self.prompts()
        takes = [e for e in entries.values() if e.get("source") != CORRECTION]
        secs = {"train": 0.0, "test": 0.0}
        for e in entries.values():
            secs[e["split"]] = secs.get(e["split"], 0.0) + float(e["duration"])
        last = max(takes, key=lambda e: e.get("recorded_at", 0), default=None)
        nxt = self.next_prompt()
        total_min = (secs["train"] + secs["test"]) / 60
        return {
            "profile": self.name, "dir": str(self.dir),
            "prompts": len(prompts), "recorded": len(takes), "skipped": len(self.skipped()),
            "corrections": len(entries) - len(takes), "clips": len(entries),
            "train_clips": sum(e["split"] == "train" for e in entries.values()),
            "test_clips": sum(e["split"] == "test" for e in entries.values()),
            "train_minutes": round(secs["train"] / 60, 2),
            "test_minutes": round(secs["test"] / 60, 2),
            "minutes": round(total_min, 2), "goal_minutes": GOAL_MINUTES,
            "ready": total_min >= GOAL_MINUTES, "words": len(self.words()),
            "next": {"id": nxt.id, "text": nxt.text, "source": nxt.source} if nxt else None,
            "last": ({"id": last["id"], "text": last["text"], "duration": last["duration"]}
                     if last else None),
        }

    # ── writing ──────────────────────────────────────────────────────────
    def _write_manifest(self, entries: dict[str, dict]) -> None:
        lines = [json.dumps(e, ensure_ascii=False) for e in
                 sorted(entries.values(), key=lambda e: e.get("recorded_at", 0))]
        _write_atomic(self.manifest_path, "".join(line + "\n" for line in lines))

    def _write_skipped(self, ids: set[str]) -> None:
        _write_atomic(self.skipped_path, json.dumps(sorted(ids)))

    @staticmethod
    def _checked_audio(wav: Path) -> tuple[np.ndarray, float]:
        """The clip and its length in seconds, or ClipRejected saying what to do."""
        audio, sr = sf.read(wav, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            raise ClipRejected("the clip has more than one channel; record through Voxwire")
        if sr != SAMPLE_RATE:
            raise ClipRejected(f"the clip is {sr} Hz; Voxwire records at {SAMPLE_RATE} Hz")
        duration = len(audio) / sr
        if duration < MIN_SECONDS:
            raise ClipRejected("that was too short to be the sentence; record it again")
        if duration > MAX_SECONDS:
            raise ClipRejected("that ran long, as if recording wasn't stopped; record it again")
        if _rms_db(audio) < SILENCE_DB:
            raise ClipRejected("nothing was heard; check the mic and record it again")
        return audio, duration

    def _commit_take(self, key: str, audio: np.ndarray, make_entry) -> dict:
        """Write `audio` under a new file name, point the manifest at it, and
        only then remove the file of the take it replaces. A failure at any
        step leaves the previous take and its manifest line as they were."""
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        rel = f"clips/{key}-{secrets.token_hex(4)}.wav"
        path = self.dir / rel
        try:
            sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
            entries = self.entries()
            old = entries.get(key)
            entry = entries[key] = make_entry(rel)
            self._write_manifest(entries)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        if old and old.get("audio") != rel:
            (self.dir / old["audio"]).unlink(missing_ok=True)
        return entry

    def add_clip(self, prompt: Prompt, wav: Path) -> dict:
        """Check a recorded clip and store it as `prompt`'s take, replacing any
        earlier take. Raises ClipRejected for silence, a mis-press or a clip
        that ran far past one sentence."""
        audio, duration = self._checked_audio(wav)
        with self._lock:
            entry = self._commit_take(prompt.id, audio, lambda rel: {
                "id": prompt.id, "audio": rel, "text": prompt.text,
                "split": split_for(prompt.id), "duration": round(duration, 3),
                "source": prompt.source, "recorded_at": time.time()})
            skipped = self.skipped()
            if prompt.id in skipped:
                self._write_skipped(skipped - {prompt.id})
        return entry

    def add_correction(self, wav: Path, text: str, heard: str = "") -> dict:
        """Keep a real dictation as a training clip: `wav` is what was said,
        `text` is what was meant (typed by the speaker), `heard` what the model
        wrote. The id comes from the audio, so fixing the same dictation twice
        replaces the first fix. Raises ClipRejected for an empty text or audio
        that would teach the model the wrong thing."""
        text = " ".join(str(text).split())
        if not text:
            raise ClipRejected("type what you said first")
        if len(text) > MAX_TEXT_CHARS:
            raise ClipRejected(f"that is longer than one dictation ({MAX_TEXT_CHARS} characters)")
        audio, duration = self._checked_audio(wav)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        cid = "c" + hashlib.sha1(pcm).hexdigest()[:10]
        with self._lock:
            entry = self._commit_take(cid, audio, lambda rel: {
                "id": cid, "audio": rel, "text": text, "split": "train",
                "duration": round(duration, 3), "source": CORRECTION,
                "heard": " ".join(str(heard).split()), "recorded_at": time.time()})
        return entry

    def set_words(self, lines: list[str]) -> list[str]:
        """Replace words.txt with `lines`, cleaned (see `clean_words`). Returns
        what was kept."""
        kept = clean_words(lines)
        with self._lock:
            _write_atomic(self.words_path, "".join(w + "\n" for w in kept))
        return kept

    def remove(self, pid: str) -> bool:
        """Drop a take (to record it again). True if there was one."""
        with self._lock:
            entries = self.entries()
            entry = entries.pop(pid, None)
            if entry is None:
                return False
            self._write_manifest(entries)
            (self.dir / entry["audio"]).unlink(missing_ok=True)
            return True

    def skip(self, pid: str) -> None:
        with self._lock:
            self._write_skipped(self.skipped() | {pid})
