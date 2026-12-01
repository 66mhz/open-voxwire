"""The /train page's API: takes move from scratch recordings into a profile,
bad takes are refused with a reason, and the scratch copy never piles up."""
import json

import numpy as np
import pytest
import soundfile as sf

server = pytest.importorskip(
    "server", reason="server.py needs the audio stack (sounddevice/PortAudio)")
from fastapi.testclient import TestClient  # noqa: E402

from voicetrain import dataset as vd  # noqa: E402

client = TestClient(server.app, base_url="http://127.0.0.1:8123", client=("127.0.0.1", 50000))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Profiles and scratch recordings in tmp; the module's recording list restored."""
    monkeypatch.setattr(vd, "DATA_DIR", tmp_path / "voice-data")
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    monkeypatch.setattr(server, "RECORDINGS_DIR", rec_dir)
    saved = list(server._recordings)
    server._recordings.clear()
    yield rec_dir
    server._recordings[:] = saved


def _scratch(rec_dir, rid, seconds=2.0, amp=0.1):
    t = np.arange(int(seconds * vd.SAMPLE_RATE)) / vd.SAMPLE_RATE
    name = f"rec_test_{rid}.wav"
    sf.write(rec_dir / name, (amp * np.sin(2 * np.pi * 200 * t)).astype(np.float32), vd.SAMPLE_RATE)
    server._recordings.append({"id": rid, "file": name, "ts": "", "stats": {}, "transcripts": {}})
    return rec_dir / name


def test_the_page_is_served():
    r = client.get("/train")
    assert r.status_code == 200 and "Train Voxwire on your voice" in r.text


def test_state_starts_at_the_first_prompt():
    s = client.get("/api/train/state").json()
    assert s["recorded"] == 0 and s["next"]["id"] == vd.builtin_prompts()[0].id


def test_save_moves_the_take_and_advances(isolated):
    first = client.get("/api/train/state").json()["next"]
    scratch = _scratch(isolated, 7)
    r = client.post("/api/train/save", json={"prompt_id": first["id"], "recording_id": 7})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["saved"]["id"] == first["id"] and body["recorded"] == 1
    assert body["next"]["id"] != first["id"]
    assert not scratch.exists() and server._recordings == []
    wav = client.get(f"/api/train/clips/{first['id']}.wav")
    assert wav.status_code == 200 and wav.headers["content-type"] == "audio/wav"


def test_a_silent_take_is_refused_with_a_reason_and_cleared(isolated):
    first = client.get("/api/train/state").json()["next"]
    scratch = _scratch(isolated, 8, amp=0.0)
    r = client.post("/api/train/save", json={"prompt_id": first["id"], "recording_id": 8})
    assert r.status_code == 422
    assert "nothing was heard" in r.json()["error"]
    assert r.json()["next"]["id"] == first["id"]          # same sentence again
    assert not scratch.exists() and server._recordings == []


def test_unknown_prompt_or_recording_is_an_error(isolated):
    first = client.get("/api/train/state").json()["next"]
    _scratch(isolated, 9)
    assert client.post("/api/train/save", json={"prompt_id": "p0000000000",
                                                "recording_id": 9}).status_code == 400
    assert client.post("/api/train/save", json={"prompt_id": first["id"],
                                                "recording_id": 99}).status_code == 404
    assert len(server._recordings) == 1                    # a request error keeps the scratch


def test_skip_and_redo(isolated):
    first = client.get("/api/train/state").json()["next"]
    s = client.post("/api/train/skip", json={"prompt_id": first["id"]}).json()
    assert s["skipped"] == 1 and s["next"]["id"] != first["id"]
    second = s["next"]
    _scratch(isolated, 10)
    client.post("/api/train/save", json={"prompt_id": second["id"], "recording_id": 10})
    r = client.delete(f"/api/train/clips/{second['id']}").json()
    assert r["removed"] is True and r["recorded"] == 0 and r["next"]["id"] == second["id"]


def test_bad_profile_names_are_refused():
    assert client.get("/api/train/state", params={"profile": "../etc"}).status_code == 400
    assert client.get("/api/train/clips/../../x.wav").status_code in (400, 404)


# ── your words ──────────────────────────────────────────────────────────────
def test_words_are_saved_cleaned_and_add_sentences_to_read():
    before = client.get("/api/train/state").json()["prompts"]
    assert client.get("/api/train/words").json() == {"words": []}
    r = client.put("/api/train/words", json={"words": ["Voxwire", "voxwire", "  ", "Parakeet"]})
    assert r.status_code == 200 and r.json()["word_list"] == ["Voxwire", "Parakeet"]
    assert r.json()["prompts"] == before + 4 and r.json()["words"] == 2
    assert client.get("/api/train/words").json() == {"words": ["Voxwire", "Parakeet"]}
    assert client.put("/api/train/words", json={"words": [], "profile": "../x"}).status_code == 400


def test_dictation_spells_your_words_your_way(isolated, monkeypatch):
    from types import SimpleNamespace
    pasted = []
    t = np.arange(16000) / 16000
    client.put("/api/train/words", json={"words": ["Voxwire"]})
    monkeypatch.setattr(server, "_gather", lambda frm, to: (0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32))
    monkeypatch.setattr(server.stt, "transcribe", lambda *a, **k: SimpleNamespace(text="open box wire now"))
    monkeypatch.setattr(server, "insert_text", pasted.append)
    monkeypatch.setitem(server._dict, "fixup", False)
    server._dictation_worker(0, 16000, vd.SAMPLE_RATE)
    assert pasted == ["open Voxwire now "]
    row = client.get("/api/train/dictations").json()["dictations"][0]
    assert row["text"] == "open Voxwire now"                     # the fix list shows what was typed


# ── corrections ─────────────────────────────────────────────────────────────
def _dictation(rec_dir, rid, heard, **extra):
    path = _scratch(rec_dir, rid)
    server._recordings[-1].update(dictation=True, ts="10:00:00", stats={"duration_s": 2.0},
                                  transcripts={"some-model": heard}, **extra)
    return path


def test_recent_dictations_are_listed_newest_first_without_silent_or_manual_takes(isolated):
    _dictation(isolated, 1, "check it device")
    _dictation(isolated, 2, "raw words", corrected="fixed words")
    _dictation(isolated, 3, "", silent=True)
    _scratch(isolated, 4)                                        # a manual test recording
    rows = client.get("/api/train/dictations").json()["dictations"]
    assert [(r["id"], r["text"]) for r in rows] == [(2, "fixed words"), (1, "check it device")]


def test_a_fixed_dictation_becomes_a_training_clip_and_the_recording_stays(isolated):
    scratch = _dictation(isolated, 5, "check it device")
    r = client.post("/api/train/corrections", json={"recording_id": 5, "text": "check it twice"})
    assert r.status_code == 200, r.text
    saved = r.json()["saved"]
    assert (saved["text"], saved["heard"], saved["source"]) == ("check it twice", "check it device", "correction")
    assert r.json()["corrections"] == 1 and r.json()["recorded"] == 0
    assert scratch.exists() and (vd.DATA_DIR / "default" / saved["audio"]).is_file()
    assert client.get("/api/train/dictations").json()["dictations"][0]["saved"] == saved["id"]


def test_a_correction_needs_text_a_known_recording_and_real_audio(isolated):
    _dictation(isolated, 6, "hello there")
    assert client.post("/api/train/corrections", json={"recording_id": 6, "text": " "}).status_code == 422
    assert client.post("/api/train/corrections", json={"recording_id": 99, "text": "x"}).status_code == 404
    (isolated / server._recordings[-1]["file"]).unlink()
    assert client.post("/api/train/corrections", json={"recording_id": 6, "text": "hello"}).status_code == 404


# ── dictation never types what a model makes up from silence ────────────────
def test_a_silent_press_is_not_transcribed_or_pasted(isolated, monkeypatch):
    called = []
    monkeypatch.setattr(server, "_gather", lambda frm, to: np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(server.stt, "transcribe", lambda *a, **k: called.append("stt"))
    monkeypatch.setattr(server, "insert_text", lambda text: called.append("paste"))
    server._dictation_worker(0, 16000, vd.SAMPLE_RATE)
    assert called == [] and server._recordings[-1]["silent"] is True
    assert server._dict["recording"] is False


def test_a_spoken_press_is_transcribed_and_pasted(isolated, monkeypatch):
    from types import SimpleNamespace
    pasted = []
    t = np.arange(16000) / 16000
    monkeypatch.setattr(server, "_gather", lambda frm, to: (0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32))
    monkeypatch.setattr(server.stt, "transcribe", lambda *a, **k: SimpleNamespace(text="hello there"))
    monkeypatch.setattr(server, "insert_text", pasted.append)
    server._dictation_worker(0, 16000, vd.SAMPLE_RATE)
    assert pasted == ["hello there "] and server._recordings[-1]["dictation"] is True


# ── which model hears you best ──────────────────────────────────────────────
def _wait(cond, timeout=5.0):
    import time
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


@pytest.fixture
def two_models(monkeypatch):
    """Two downloaded models and a trained one; `sharp` hears every word, `dull` adds one."""
    from types import SimpleNamespace
    specs = {k: SimpleNamespace(label=k.title(), repo=k) for k in ("dull", "sharp", "dull-voice", "absent")}
    monkeypatch.setattr(server.stt, "available_models", lambda: specs)
    monkeypatch.setattr(server.stt, "MODELS", specs)
    monkeypatch.setattr(server, "hf_cached", lambda repo: repo != "absent")
    monkeypatch.setitem(server._dict, "model", "dull")
    monkeypatch.setattr(server, "_bench", {"state": "idle", "done": 0, "total": 0, "model": "", "error": ""})

    def transcribe(path, key):
        entries = vd.Profile("default").entries()
        text = next(e["text"] for e in entries.values() if e["audio"].endswith(path.name))
        return SimpleNamespace(text=text + (" zzz" if key == "dull" else ""))
    monkeypatch.setattr(server.stt, "transcribe", transcribe)


def _record(isolated, n):
    for i in range(n):
        nxt = client.get("/api/train/state").json()["next"]
        _scratch(isolated, 100 + i)
        assert client.post("/api/train/save", json={"prompt_id": nxt["id"], "recording_id": 100 + i}).status_code == 200


def test_the_check_scores_downloaded_models_and_recommends_the_clear_winner(isolated, two_models):
    s = client.get("/api/train/bench").json()
    assert s["models"] == ["dull", "sharp"] and s["result"] is None and s["current"] == "dull"
    assert client.post("/api/train/bench", json={}).status_code == 409        # nothing recorded yet
    _record(isolated, 12)
    assert client.post("/api/train/bench", json={}).status_code == 200
    _wait(lambda: client.get("/api/train/bench").json()["state"] == "done")
    res = client.get("/api/train/bench").json()["result"]
    assert (res["reference"], res["best"], res["recommended"], res["clips"]) == ("dull", "sharp", "sharp", 12)
    assert [(m["key"], m["label"], m["word_errors"]) for m in res["models"]] == \
        [("sharp", "Sharp", 0), ("dull", "Dull", 12)]


# ── train from this machine ─────────────────────────────────────────────────
@pytest.fixture
def no_host(monkeypatch):
    for key in ("HOST", "DIR", "PYTHON", "WRAP"):
        monkeypatch.delenv(f"VOXWIRE_TRAIN_{key}", raising=False)
    monkeypatch.setattr(server, "_train_job", server.voiceremote.Job())


def test_without_a_training_machine_the_page_is_told_and_a_run_is_refused(isolated, no_host):
    s = client.get("/api/train/run").json()
    assert (s["configured"], s["host"], s["state"], s["last_report"]) == (False, None, "idle", None)
    assert s["model"] is None                                    # nothing trained yet
    r = client.post("/api/train/run", json={})
    assert r.status_code == 409 and "VOXWIRE_TRAIN_HOST" in r.json()["error"]


def test_a_request_cannot_name_the_machine_and_a_bad_local_one_is_reported(isolated, no_host, monkeypatch):
    monkeypatch.setenv("VOXWIRE_TRAIN_HOST", "-oProxyCommand=evil")
    s = client.get("/api/train/run").json()
    assert s["configured"] is False and "not an ssh destination" in s["config_error"]
    assert client.post("/api/train/run", json={"host": "elsewhere"}).status_code == 409


def test_a_run_trains_installs_and_lists_the_new_model(isolated, no_host, monkeypatch):
    monkeypatch.setenv("VOXWIRE_TRAIN_HOST", "gpu-box")
    assert client.post("/api/train/run", json={}).status_code == 409          # nothing recorded yet
    _record(isolated, 2)
    seen = {}

    def fake_run(profile, host, trainer_args=None, on_line=None, on_stage=None, base=None):
        seen.update(profile=profile.name, host=host.host)
        on_stage("train")
        on_line("[voicetrain] step 1/1")
        (profile.dir / "report.json").write_text('{"base_wer": 0.2, "tuned_wer": 0.1, "verdict": "better"}')
        return {"base_wer": 0.2, "tuned_wer": 0.1, "verdict": "better"}

    def fake_run_with_model(profile, host, trainer_args=None, on_line=None, on_stage=None, base=None):
        model = profile.dir / "model-mlx"
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(b"0")
        return fake_run(profile, host, trainer_args, on_line, on_stage)

    monkeypatch.setattr(server.voiceremote, "run", fake_run_with_model)
    before = set(server.stt.MODELS)
    try:
        r = client.post("/api/train/run", json={})
        assert r.status_code == 200 and r.json()["state"] in ("running", "done")
        _wait(lambda: client.get("/api/train/run").json()["state"] == "done")
        s = client.get("/api/train/run").json()
        assert seen == {"profile": "default", "host": "gpu-box"} and s["host"] == "gpu-box"
        assert s["report"]["verdict"] == "better" and s["last_report"]["tuned_wer"] == 0.1
        # the new model is a row in the model list, and the page is told its key
        assert s["model"] == "parakeet-v2-voice" and "parakeet-v2-voice" in server.stt.MODELS
        assert "20.0% → 10.0% word errors" in server.stt.MODELS[s["model"]].label
    finally:
        for key in set(server.stt.MODELS) - before:
            del server.stt.MODELS[key]


def test_a_run_belongs_to_its_profile_and_a_retrained_model_is_reloaded(isolated, no_host, monkeypatch):
    import threading
    monkeypatch.setenv("VOXWIRE_TRAIN_HOST", "gpu-box")
    _record(isolated, 2)
    gate, forgot = threading.Event(), []
    monkeypatch.setattr(server.stt, "forget_loaded", forgot.append)

    def slow_run(profile, host, trainer_args=None, on_line=None, on_stage=None, base=None):
        on_line("[voicetrain] fold 1/5: step 1/120")
        gate.wait(5)
        return {"base_wer": 0.2, "tuned_wer": 0.1, "verdict": "better"}

    monkeypatch.setattr(server.voiceremote, "run", slow_run)
    assert client.post("/api/train/run", json={}).status_code == 200
    _wait(lambda: client.get("/api/train/run").json()["progress"])
    # another profile's page: a run is going (one at a time), but not its log
    other = client.get("/api/train/run?profile=sam").json()
    assert other["state"] == "running" and other["progress"] == other["lines"] == []
    gate.set()
    _wait(lambda: forgot)
    assert client.get("/api/train/run").json()["report"]["verdict"] == "better"
    other = client.get("/api/train/run?profile=sam").json()
    assert (other["state"], other["report"], other["error"]) == ("idle", None, "")
    # the model folder was replaced in place: whatever was loaded from it is dropped
    assert forgot == [str((vd.Profile("default").dir / "model-mlx").resolve())]


def test_each_model_has_its_own_run_and_report(isolated, no_host, monkeypatch):
    import threading
    monkeypatch.setenv("VOXWIRE_TRAIN_HOST", "gpu-box")
    _record(isolated, 2)
    gate, seen = threading.Event(), []
    home = vd.Profile("default").dir / "whisper-large-v3"

    def whisper_run(profile, host, trainer_args=None, on_line=None, on_stage=None, base=None):
        seen.append(base)
        on_line("[voicetrain] fold 1/5: step 1/120")
        gate.wait(5)
        (home / "model-mlx").mkdir(parents=True)
        (home / "model-mlx" / "config.json").write_text("{}")
        (home / "model-mlx" / "weights.safetensors").write_bytes(b"0")
        whisper = "whisper-large-v3"
        (home / "report.json").write_text(json.dumps({"base_key": whisper, "base_wer": 0.13,
                                                      "tuned_wer": 0.06, "verdict": "better"}))
        return {"verdict": "better"}

    monkeypatch.setattr(server.voiceremote, "run", whisper_run)
    assert client.post("/api/train/run", json={"base": "whisper-tiny"}).status_code == 400
    assert client.get("/api/train/run?base=whisper-tiny").status_code == 400
    s = client.get("/api/train/run").json()
    assert [b["key"] for b in s["bases"]] == ["parakeet-v2", "whisper-large-v3"]
    before = set(server.stt.MODELS)
    try:
        assert client.post("/api/train/run", json={"base": "whisper-large-v3"}).status_code == 200
        _wait(lambda: client.get("/api/train/run?base=whisper-large-v3").json()["progress"])
        # Parakeet's view: a run is going, on Whisper; not its log
        p = client.get("/api/train/run").json()
        assert (p["state"], p["running_base"], p["progress"]) == ("running", "whisper-large-v3", [])
        assert p["base"] == "parakeet-v2"
        # another profile's page: a run is going, but neither its model nor its log is this one's
        sam = client.get("/api/train/run?profile=sam").json()
        assert (sam["state"], sam["base"], sam["profile"], sam["running_base"]) == \
            ("running", "parakeet-v2", "sam", None)
        gate.set()
        _wait(lambda: client.get("/api/train/run?base=whisper-large-v3").json()["state"] == "done")
        w = client.get("/api/train/run?base=whisper-large-v3").json()
        assert seen == ["whisper-large-v3"] and w["model"] == "whisper-large-v3-voice"
        assert w["last_report"]["tuned_wer"] == 0.06 and w["running_base"] is None
        assert client.get("/api/train/run").json()["last_report"] is None      # Parakeet untouched
    finally:
        gate.set()
        for key in set(server.stt.MODELS) - before:
            del server.stt.MODELS[key]
