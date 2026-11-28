"""Which model hears you best (voicetrain/bench.py): every model is scored on
the profile's own takes, and a switch is recommended only when the gap is more
than luck. No speech model runs here; a fake `transcribe` plays their part."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from voicetrain import bench
from voicetrain import dataset as vd


@pytest.fixture
def prof(tmp_path):
    """A profile with 20 recorded prompts."""
    p = vd.Profile("me", root=tmp_path)
    t = np.arange(2 * vd.SAMPLE_RATE) / vd.SAMPLE_RATE
    wav = tmp_path / "take.wav"
    sf.write(wav, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), vd.SAMPLE_RATE)
    for _ in range(20):
        p.add_clip(p.next_prompt(), wav)
    return p


def _models(prof, wrong):
    """transcribe() for fake models: `wrong[key]` is how many of the takes that
    model adds one wrong word to (the first N takes, by recording order)."""
    order = [e["audio"] for e in sorted(prof.entries().values(), key=lambda e: e["recorded_at"])]
    text = {e["audio"]: e["text"] for e in prof.entries().values()}

    def transcribe(path, key):
        rel = f"clips/{path.name}"
        said = text[rel]
        if order.index(rel) < wrong[key]:
            said += " zzz"
        return SimpleNamespace(text=said)
    return transcribe


def test_models_are_ranked_and_a_clear_winner_is_recommended(prof):
    seen = []
    r = bench.run(prof, ["current", "good"], "current", transcribe=_models(prof, {"current": 16, "good": 2}),
                  labels={"good": "The Good One"}, on_progress=lambda d, t, k: seen.append((d, t, k)))
    assert [m["key"] for m in r["models"]] == ["good", "current"]
    good, cur = r["models"]
    assert (good["word_errors"], cur["word_errors"], good["label"]) == (2, 16, "The Good One")
    assert good["wer"] == round(2 / r["words"], 4) and good["wer_ci95"][0] <= good["wer"] <= good["wer_ci95"][1]
    assert good["vs_reference"]["verdict"] == "better" and good["vs_reference"]["clips_better"] == 14
    assert cur["vs_reference"] is None
    assert (r["best"], r["recommended"], r["reference"], r["clips"]) == ("good", "good", "current", 20)
    assert seen[-1] == (40, 40, "good") and len(seen) == 40
    assert r["sentences"][0]["heard"]["current"].endswith(" zzz")


def test_a_gap_within_chance_keeps_the_model_in_use(prof):
    r = bench.run(prof, ["current", "other"], "current", transcribe=_models(prof, {"current": 5, "other": 4}))
    assert r["best"] == "other" and r["models"][0]["vs_reference"]["verdict"] == "unclear"
    assert r["recommended"] == "current"
    assert "No model is clearly better than current" in bench.summary_lines(r)[-1]


def test_the_result_is_saved_in_the_profile_and_read_back(prof):
    assert bench.load(prof) is None
    r = bench.run(prof, ["a"], transcribe=_models(prof, {"a": 0}))
    assert r["reference"] == "a" and r["recommended"] == "a"
    assert json.loads((prof.dir / bench.BENCH).read_text()) == r == bench.load(prof)
    assert any("a" in line and "0.0%" in line for line in bench.summary_lines(r))


def test_too_few_takes_or_no_model_is_refused(tmp_path, prof):
    with pytest.raises(bench.BenchError, match="at least 10"):
        bench.run(vd.Profile("empty", root=tmp_path), ["a"], transcribe=lambda p, k: None)
    with pytest.raises(bench.BenchError, match="no model"):
        bench.run(prof, [], transcribe=lambda p, k: None)


def test_cli_checks_only_models_already_on_disk_and_never_a_trained_one(prof, monkeypatch, capsys):
    import stt

    specs = {k: SimpleNamespace(label=k.upper()) for k in ("m-small", "m-big", "m-voice", "m-absent")}
    monkeypatch.setattr(stt, "available_models", lambda: specs)
    monkeypatch.setattr(stt, "model_on_disk", lambda key: key != "m-absent")
    monkeypatch.setattr(stt, "default_model", lambda: "m-small")
    monkeypatch.setattr(stt, "transcribe", _models(prof, {"m-small": 12, "m-big": 1}))
    assert bench.main(["--profile", "me", "--data-dir", str(prof.dir.parent)]) == 0
    out = capsys.readouterr().out
    assert "m-big is clearly better than m-small" in out
    assert [m["key"] for m in bench.load(prof)["models"]] == ["m-big", "m-small"]
    assert bench.main(["--profile", "me", "--data-dir", str(prof.dir.parent), "--models", "nope"]) == 2


def test_no_switch_is_suggested_away_from_a_model_that_was_not_scored(prof):
    # a model trained on this profile is in use; it is left out of the check
    r = bench.run(prof, ["base", "other"], "base-voice", transcribe=_models(prof, {"base": 5, "other": 0}))
    assert (r["current"], r["current_scored"], r["reference"], r["best"]) == ("base-voice", False, "base", "other")
    assert r["recommended"] is None
    assert "not scored here" in bench.summary_lines(r)[-1]
