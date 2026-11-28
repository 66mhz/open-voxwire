"""Which model hears you best: score speech models on your own recordings.

    python -m voicetrain.bench [--profile default] [--models key,key] [--reference key]

Every take in a voice-training profile has the sentence that was read, so the
profile doubles as a test set in your voice, through your mic. This runs each
model over every take on this machine, the way dictation does, and reports the
word error rate of each with a 95% interval, and whether a model is really
better than the one you use now (a paired comparison, `finetune.compare`) or
only looks better on this set of sentences.

A model trained on a profile has seen these takes, so its score here would
flatter it; it is left out, and its own cross-check (report.json) is its score.

The result is written to <profile>/bench.json. Nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from voicetrain import dataset, finetune

BENCH = "bench.json"
MIN_CLIPS = 10           # fewer than this and every difference is luck


class BenchError(ValueError):
    """The check can't run as asked. The message says why."""


def run(profile: dataset.Profile, model_keys: list[str], reference: str | None = None,
        transcribe=None, labels: dict[str, str] | None = None, on_progress=None) -> dict:
    """Score `model_keys` on every take in `profile` and write bench.json.

    `transcribe(wav_path, model_key)` returns an object with `.text` (default:
    `stt.transcribe`). `reference` is the model in use, which the others are
    compared with (default: the first). When it is not among `model_keys` (a
    model trained on this profile, which is left out), the others are compared
    with the first, and no switch is recommended: nothing here was measured
    against the model actually in use. `on_progress(done, total, model_key)` is
    called after every clip.
    """
    if transcribe is None:
        import stt
        transcribe = stt.transcribe
    entries = sorted(profile.entries().values(), key=lambda e: e.get("recorded_at", 0))
    if len(entries) < MIN_CLIPS:
        raise BenchError(f"{len(entries)} recorded sentences; the check needs at least {MIN_CLIPS}")
    if not model_keys:
        raise BenchError("no model to check")
    current = reference
    current_scored = current is None or current in model_keys
    reference = current if current in model_keys else model_keys[0]
    refs = [e["text"] for e in entries]
    total = len(entries) * len(model_keys)
    done = 0
    heard: dict[str, list[str]] = {}
    errors: dict[str, list[tuple[int, int]]] = {}
    seconds: dict[str, float] = {}
    for key in model_keys:
        hyps, times = [], []
        for e in entries:
            t0 = time.time()
            hyps.append(transcribe(profile.dir / e["audio"], key).text)
            times.append(time.time() - t0)
            done += 1
            if on_progress:
                on_progress(done, total, key)
        heard[key] = hyps
        errors[key] = finetune.clip_errors(refs, hyps)
        # the median leaves out the first clip's model load
        seconds[key] = round(sorted(times)[len(times) // 2], 3)

    words = sum(w for _, w in errors[reference])
    rows = []
    for key in model_keys:
        n_err = sum(e for e, _ in errors[key])
        row = {"key": key, "label": (labels or {}).get(key, key), "word_errors": n_err,
               "wer": round(n_err / words, 4) if words else 0.0,
               "wer_ci95": list(finetune.rate_interval(errors[key])),
               "seconds_per_clip": seconds[key], "vs_reference": None}
        if key != reference:
            c = finetune.compare(errors[reference], errors[key])
            row["vs_reference"] = {k: c[k] for k in ("change_points", "change_ci95_points", "verdict",
                                                     "clips_better", "clips_worse")}
        rows.append(row)
    rows.sort(key=lambda r: r["wer"])
    best = rows[0]
    # Recommend a change only when it is more than luck on these sentences.
    clear = best["key"] == reference or best["vs_reference"]["verdict"] == "better"
    result = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "profile": profile.name, "clips": len(entries), "words": words,
        "reference": reference, "best": best["key"],
        "current": current, "current_scored": current_scored,
        "recommended": (best["key"] if clear else reference) if current_scored else None,
        "models": rows, "wer_rule": finetune.WER_RULE,
        "sentences": [{"id": e["id"], "ref": e["text"], "heard": {k: heard[k][i] for k in model_keys}}
                      for i, e in enumerate(entries)],
    }
    dataset._write_atomic(profile.dir / BENCH, json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def load(profile: dataset.Profile) -> dict | None:
    """The last check's result, or None."""
    try:
        return json.loads((profile.dir / BENCH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def summary_lines(result: dict) -> list[str]:
    lines = [f"{result['clips']} sentences, {result['words']} words"]
    for r in result["models"]:
        lo, hi = r["wer_ci95"]
        line = (f"  {r['key']:<22} {100 * r['wer']:5.1f}%  ({r['word_errors']} words wrong; "
                f"95% interval {100 * lo:.1f}-{100 * hi:.1f}%; {r['seconds_per_clip']:.2f} s a clip)")
        if r["vs_reference"]:
            v = r["vs_reference"]
            lo, hi = v["change_ci95_points"]
            line += (f"  vs {result['reference']}: {v['change_points']:+.1f} points "
                     f"({lo:+.1f} to {hi:+.1f}): {v['verdict']}")
        else:
            line += "  (the one you use now)"
        lines.append(line)
    if result.get("recommended") is None:
        lines.append(f"{result.get('current')} (in use) was trained on these sentences, so it is not "
                     "scored here; its own cross-check is its score. No switch is suggested.")
    elif result["recommended"] == result["reference"]:
        lines.append(f"No model is clearly better than {result['reference']} on these sentences.")
    else:
        lines.append(f"{result['recommended']} is clearly better than {result['reference']}.")
    return lines


def main(argv: list[str] | None = None) -> int:
    import stt

    ap = argparse.ArgumentParser(prog="python -m voicetrain.bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", default=dataset.DEFAULT_PROFILE)
    ap.add_argument("--data-dir", type=Path, default=None, help="where profiles live (default: voice-data/)")
    ap.add_argument("--models", default=None,
                    help="comma-separated model keys (default: every model already downloaded on "
                         "this machine that was not trained on a profile)")
    ap.add_argument("--reference", default=None, help="the model you use now (default: this machine's default)")
    args = ap.parse_args(argv)
    try:
        profile = dataset.Profile(args.profile, args.data_dir)
    except ValueError as exc:
        print(f"bench: {exc}", file=sys.stderr)
        return 2
    available = stt.available_models()
    keys = args.models.split(",") if args.models else [
        k for k in available if "-voice" not in k and stt.model_on_disk(k)]
    unknown = [k for k in keys if k not in available]
    if unknown:
        print(f"bench: not available here: {', '.join(unknown)}", file=sys.stderr)
        return 2
    try:
        result = run(profile, keys, args.reference or stt.default_model(),
                     labels={k: s.label for k, s in available.items()},
                     on_progress=lambda d, t, k: print(f"\r{k}: {d}/{t}", end="", file=sys.stderr))
    except BenchError as exc:
        print(f"\nbench: {exc}", file=sys.stderr)
        return 2
    print(file=sys.stderr)
    print("\n".join(summary_lines(result)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
