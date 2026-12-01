"""Models trained on your voice show up in the model registry (and the menu)
once their converted folder exists, labeled with their held-out scores."""
import json

import stt
from stt.models import voice_models


def _model(root, name, report=None, complete=True):
    d = root / name / "model-mlx"
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    if complete:
        (d / "model.safetensors").write_bytes(b"\0")
    if report is not None:
        (root / name / "report.json").write_text(json.dumps(report))
    return d


def test_a_trained_profile_becomes_a_model_row(tmp_path):
    d = _model(tmp_path, "default", {"base_wer": 0.126, "tuned_wer": 0.071, "improved": True})
    rows = voice_models(tmp_path)
    spec = rows["parakeet-v2-voice"]
    assert (spec.backend, spec.engine, spec.repo) == ("mlx", "parakeet", str(d.resolve()))
    assert "trained on your voice: 12.6% → 7.1% word errors" in spec.label


def test_other_profiles_get_their_own_key_and_a_worse_model_says_so(tmp_path):
    _model(tmp_path, "sam", {"base_wer": 0.10, "tuned_wer": 0.11, "improved": False})
    spec = voice_models(tmp_path)["parakeet-v2-voice-sam"]
    assert "“sam”" in spec.label and "no better than the base" in spec.label


def test_the_label_says_when_a_gain_is_within_chance(tmp_path):
    _model(tmp_path, "default", {"base_wer": 0.151, "tuned_wer": 0.140, "improved": False,
                                 "verdict": "unclear"})
    label = voice_models(tmp_path)["parakeet-v2-voice"].label
    assert "15.1% → 14.0% word errors, not a clear gain yet" in label
    _model(tmp_path, "sam", {"base_wer": 0.151, "tuned_wer": 0.130, "improved": True, "verdict": "better"})
    assert voice_models(tmp_path)["parakeet-v2-voice-sam"].label.endswith("15.1% → 13.0% word errors")
    _model(tmp_path, "kim", {"base_wer": 0.10, "tuned_wer": 0.12, "improved": False, "verdict": "worse"})
    assert "no better than the base" in voice_models(tmp_path)["parakeet-v2-voice-kim"].label


def test_half_copied_or_missing_folders_are_ignored(tmp_path):
    _model(tmp_path, "default", complete=False)
    (tmp_path / "other").mkdir()
    assert voice_models(tmp_path) == {}
    assert voice_models(tmp_path / "nope") == {}


def test_refresh_adds_and_drops_rows(tmp_path):
    before = set(stt.MODELS)
    try:
        d = _model(tmp_path, "default", {"base_wer": 0.1, "tuned_wer": 0.05, "improved": True})
        assert stt.refresh_voice_models(tmp_path) == ["parakeet-v2-voice"]
        assert stt.MODELS["parakeet-v2-voice"].repo == str(d.resolve())
        (d / "model.safetensors").unlink()
        assert stt.refresh_voice_models(tmp_path) == []
        assert "parakeet-v2-voice" not in stt.MODELS
    finally:
        for k in set(stt.MODELS) - before:
            del stt.MODELS[k]


def test_a_replaced_model_folder_is_dropped_from_memory(monkeypatch):
    from stt.base import SttBackend
    from stt.mlx_backend import MlxBackend
    b = MlxBackend()
    b._parakeet_cache.update({"/p/default/model-mlx": object(), "/elsewhere": object()})
    b.forget("/p/default/model-mlx")
    assert list(b._parakeet_cache) == ["/elsewhere"]

    class Broken(SttBackend):
        name = "broken-test"
        def is_available(self): return True
        def transcribe(self, wav_path, spec): raise NotImplementedError
        def forget(self, repo): raise RuntimeError("boom")

    stt.register(Broken())
    try:
        stt.forget_loaded("/p/default/model-mlx")          # one backend failing stops nothing
    finally:
        stt.unregister("broken-test")


def test_weights_replaced_on_disk_are_reloaded_however_they_were_replaced(tmp_path):
    from stt.mlx_backend import MlxBackend
    d = _model(tmp_path, "default")
    repo = str(d.resolve())
    b = MlxBackend()
    b._drop_if_changed(repo)                       # first sight: remember the files
    b._parakeet_cache[repo] = "old weights"
    b._drop_if_changed(repo)
    assert b._parakeet_cache[repo] == "old weights"   # unchanged: kept
    new = tmp_path / "new.safetensors"
    new.write_bytes(b"\0\1")
    new.replace(d / "model.safetensors")            # a copy by hand, or the CLI's swap
    b._drop_if_changed(repo)
    assert repo not in b._parakeet_cache
    b._drop_if_changed("mlx-community/some-model")  # a hub id has no files to watch


def test_a_transcription_keeps_its_model_when_another_thread_drops_it(monkeypatch):
    import sys
    import types

    from stt.base import ModelSpec
    from stt.mlx_backend import MlxBackend
    b = MlxBackend()

    class Model:
        def transcribe(self, path):
            b.forget("/m")                     # another thread sees new files mid-call
            return types.SimpleNamespace(text="heard")

    monkeypatch.setitem(sys.modules, "parakeet_mlx", types.SimpleNamespace(from_pretrained=lambda repo: Model()))
    spec = ModelSpec("k", "mlx", "parakeet", "/m", "m", 1.0)
    assert b.transcribe("clip.wav", spec).text == "heard"
    assert b.transcribe("clip.wav", spec).text == "heard"   # dropped, so loaded again


def test_the_registry_can_be_read_while_another_thread_refreshes_it(tmp_path):
    import threading
    before = set(stt.MODELS)
    stop, errors = threading.Event(), []

    for i in range(6):
        _model(tmp_path, f"p{i}", {"base_wer": 0.1, "tuned_wer": 0.05, "verdict": "better"})

    def churn(names):
        try:
            while not stop.is_set():
                for name in names:                   # rows come and go
                    w = tmp_path / name / "model-mlx" / "model.safetensors"
                    w.unlink() if w.exists() else w.write_bytes(b"\0")
                    stt.refresh_voice_models(tmp_path)
        except Exception as e:
            errors.append(e)

    def read():
        try:
            for _ in range(300):
                stt.available_models()
                stt.models_snapshot()
        except Exception as e:                       # what an unguarded dict walk raises
            errors.append(e)

    t = [threading.Thread(target=churn, args=(["p0", "p1", "p2"],)),
         threading.Thread(target=churn, args=(["p3", "p4", "p5"],)), threading.Thread(target=read)]
    try:
        for x in t:
            x.start()
        t[2].join()
    finally:
        stop.set()
        for x in t:
            x.join()
        for key in set(stt.MODELS) - before:
            del stt.MODELS[key]
    assert errors == []


def test_the_scores_come_from_inside_the_model_version_when_they_are_there(tmp_path):
    d = _model(tmp_path, "default", {"base_wer": 0.3, "tuned_wer": 0.2, "verdict": "better"})   # stale top-level copy
    (d / "report.json").write_text(json.dumps({"base_wer": 0.15, "tuned_wer": 0.06, "verdict": "better"}))
    assert "15.0% → 6.0%" in voice_models(tmp_path)["parakeet-v2-voice"].label
    (tmp_path / "default" / "report.json").unlink()                                         # link never made
    assert "15.0% → 6.0%" in voice_models(tmp_path)["parakeet-v2-voice"].label


def _whisper(root, name, report=None, weights="weights.safetensors"):
    d = root / name / "whisper-large-v3" / "model-mlx"
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / weights).write_bytes(b"\0")
    if report is not None:
        (root / name / "whisper-large-v3" / "report.json").write_text(json.dumps(report))
    return d


def test_a_trained_whisper_is_its_own_row_beside_parakeet(tmp_path):
    p = _model(tmp_path, "default", {"base_wer": 0.15, "tuned_wer": 0.07, "verdict": "better"})
    whisper = "whisper-large-v3"
    w = _whisper(tmp_path, "default", {"base_key": whisper, "base_wer": 0.13,
                                       "tuned_wer": 0.06, "verdict": "better"})
    rows = voice_models(tmp_path)
    assert rows["parakeet-v2-voice"].repo == str(p.resolve())
    spec = rows["whisper-large-v3-voice"]
    assert (spec.backend, spec.engine, spec.repo) == ("mlx", "whisper", str(w.resolve()))
    assert spec.label == "Whisper large-v3, trained on your voice: 13.0% → 6.0% word errors"


def test_a_whisper_folder_without_its_weights_or_with_another_base_report_is_ignored(tmp_path):
    _whisper(tmp_path, "default", weights="model.safetensors")              # parakeet's file name
    parakeet = "parakeet-v2"
    _whisper(tmp_path, "sam", {"base_key": parakeet, "base_wer": 0.1, "tuned_wer": 0.05})
    assert voice_models(tmp_path) == {}
