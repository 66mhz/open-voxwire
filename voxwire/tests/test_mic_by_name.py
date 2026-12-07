"""Dictation finds its mic by name, and notices when a Bluetooth mic goes away.

What happened: a Bluetooth throat mic dropped while warm. macOS kept the stream
running and fed it exact zeros, so nothing noticed, and every take came back
silent. PortAudio indexes are positions in its device list, so once the list
was read again the saved index pointed at another device, or at no input.

These cover the fix: the chosen mic is remembered by name and found again at
its new index, a missing mic is reported in plain words instead of opening the
wrong device, and a warm stream that went digitally silent is let go. No real
device is touched: sounddevice's device list and InputStream are faked.
"""
import collections
import sys
import threading
import types

import numpy as np
import pytest

server = pytest.importorskip(   # conftest sets VOXWIRE_NO_IDLE_WATCH before this import
    "server", reason="audio stack (sounddevice/PortAudio) not importable here")
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(server.app, base_url="http://127.0.0.1:8123", client=("127.0.0.1", 50000))

MIC = "Stealth BT5.0"
LAPTOP = "MacBook Pro Microphone"


def _dev(name: str, inputs: int = 1) -> dict:
    return {"name": name, "max_input_channels": inputs, "default_samplerate": 16000.0}


class _FakeStream:
    def __init__(self, *_, device=None, names=(), **__):
        self.device = device
        # the device at that index in PortAudio's list when the stream opened
        self.name = names[device] if device is not None and device < len(names) else None
        self.active = False
        self.closed = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True


@pytest.fixture
def audio(monkeypatch):
    """A fake device list the test can change, as if mics came and went, and a
    fake InputStream that records which index each stream opened."""
    state = types.SimpleNamespace(devices=[], opened=[], reinits=0)

    def reinit():
        state.reinits += 1

    def open_stream(*a, **k):
        st = _FakeStream(*a, names=[d["name"] for d in state.devices], **k)
        state.opened.append(st)
        return st

    monkeypatch.setattr(server.sd, "query_devices", lambda *a, **k: list(state.devices))
    monkeypatch.setattr(server.sd, "_terminate", lambda: None)
    monkeypatch.setattr(server.sd, "_initialize", reinit)
    monkeypatch.setattr(server.sd, "InputStream", open_stream)
    monkeypatch.setattr(server, "_pick_samplerate", lambda _idx: 16000)
    saved = dict(server._dict)
    server._dict.update(enabled=False, configured=False, device=0, device_name=None,
                        device_connected=True, channels=1, recording=False, last="",
                        listener=None, status="off")
    yield state
    server.release_warm()
    with server._lock:
        server._warm.update(server._cleared_slot())
    server._dict.clear()
    server._dict.update(saved)


def _choose(audio, index: int) -> dict:
    """Pick an input the way the menu bar and the web page do."""
    return client.post("/api/dictation", json={"device_index": index}).json()


# ── the mic is remembered by name ────────────────────────────────────────────
def test_picking_a_device_remembers_its_name(audio):
    audio.devices = [_dev(MIC), _dev("Display audio", inputs=0), _dev(LAPTOP)]
    s = _choose(audio, 0)
    assert s["device"] == 0 and s["device_name"] == MIC and s["device_connected"] is True


def test_an_index_with_no_input_keeps_the_index_only_behaviour(audio):
    audio.devices = [_dev("Display audio", inputs=0), _dev(LAPTOP)]
    s = _choose(audio, 0)
    assert s["device"] == 0 and s["device_name"] is None


def test_the_mic_is_found_at_its_new_index_after_the_list_shifts(audio):
    audio.devices = [_dev(MIC), _dev(LAPTOP)]
    _choose(audio, 0)
    # It drops and comes back: now it is third in the list, and index 0 is
    # another device.
    audio.devices = [_dev("iPhone Microphone"), _dev(LAPTOP), _dev(MIC)]
    server._warm_dictation_mic()
    assert audio.opened[-1].device == 2
    assert server._dict["device"] == 2 and server._dict["device_connected"] is True


def test_reading_the_device_list_moves_dictations_index_too(audio):
    audio.devices = [_dev(MIC), _dev(LAPTOP)]
    _choose(audio, 0)
    audio.devices = [_dev(LAPTOP), _dev(MIC)]
    names = {d["index"]: d["name"] for d in client.get("/api/devices").json()["devices"]}
    s = client.get("/api/dictation/status").json()
    assert names[s["device"]] == MIC


# ── a missing mic is said plainly, never swapped for another device ──────────
def test_a_missing_mic_raises_instead_of_opening_the_old_index(audio):
    audio.devices = [_dev(MIC), _dev(LAPTOP)]
    _choose(audio, 0)
    audio.devices = [_dev(LAPTOP)]           # gone; index 0 is the laptop mic now
    before = len(audio.opened)
    with pytest.raises(server.MicNotConnected, match=r"'Stealth BT5.0' is not connected"):
        server._warm_dictation_mic()
    assert len(audio.opened) == before       # nothing else was opened in its place
    s = client.get("/api/dictation/status").json()
    assert s["device_connected"] is False and s["device_name"] == MIC


def test_a_press_with_the_mic_gone_says_so(audio, monkeypatch):
    audio.devices = [_dev(MIC)]
    _choose(audio, 0)
    audio.devices = [_dev(LAPTOP)]
    monkeypatch.setattr(server, "_norm_key", lambda key: key)
    server._dict.update(enabled=True, chord=["f8"])
    server._pressed.clear()
    try:
        server._on_press("f8")
    finally:
        server._pressed.clear()
    assert server._dict["recording"] is False
    assert server._dict["last"] == "[mic error] 'Stealth BT5.0' is not connected"


def test_dictation_turns_on_with_the_mic_gone_and_says_so(audio, monkeypatch):
    audio.devices = [_dev(MIC)]
    _choose(audio, 0)
    audio.devices = [_dev(LAPTOP)]
    listener = types.SimpleNamespace(start=lambda: None, stop=lambda: None)
    fake = types.ModuleType("pynput")
    fake.keyboard = types.SimpleNamespace(Listener=lambda **kw: listener)
    monkeypatch.setitem(sys.modules, "pynput", fake)
    s = client.post("/api/dictation", json={"enabled": True}).json()
    assert s["enabled"] is True and s["status"] == "listening"
    assert s["last"] == "[mic error] 'Stealth BT5.0' is not connected"


def test_the_mic_is_used_again_when_it_comes_back(audio):
    audio.devices = [_dev(MIC), _dev(LAPTOP)]
    _choose(audio, 0)
    audio.devices = [_dev(LAPTOP)]
    with pytest.raises(server.MicNotConnected):
        server._warm_dictation_mic()
    audio.devices = [_dev(LAPTOP), _dev("iPhone Microphone"), _dev(MIC)]
    server._warm_dictation_mic()             # no re-pick needed
    assert audio.opened[-1].device == 2
    assert server._dict["device_connected"] is True


def test_a_live_warm_stream_on_the_mic_is_reused_without_a_reread(audio):
    audio.devices = [_dev(MIC)]
    _choose(audio, 0)
    server._warm_dictation_mic()
    opened, reinits = len(audio.opened), audio.reinits
    server._warm_dictation_mic()
    assert len(audio.opened) == opened and audio.reinits == reinits


# ── a warm stream that went digitally silent is let go ───────────────────────
def _feed(block: np.ndarray, times: int = 1) -> None:
    for _ in range(times):
        server._warm_cb(block.reshape(-1, 1).astype(np.float32), len(block), None, None)


def _warm_on(audio, name: str = MIC) -> _FakeStream:
    audio.devices = [_dev(name)]
    server.ensure_warm(0)
    return server._warm["stream"]


def test_zeros_after_sound_count_as_gone(audio):
    _warm_on(audio)
    _feed(np.full(1600, 0.01))                       # it was live
    _feed(np.zeros(1600), times=16)                  # then 1.6 s of exact zeros
    with server._lock:
        assert server._went_silent() is True


def test_a_quiet_live_mic_is_not_gone(audio):
    _warm_on(audio)
    _feed(np.full(1600, 0.01))
    _feed(np.full(1600, 1e-6), times=30)             # very quiet, never exact zero
    with server._lock:
        assert server._went_silent() is False


def test_zeros_before_any_sound_are_left_alone(audio):
    # A Bluetooth link can send silence while it starts up.
    _warm_on(audio)
    _feed(np.zeros(1600), times=30)
    with server._lock:
        assert server._went_silent() is False
    assert server._reap_dead_warm() is False


def test_the_watcher_lets_a_silent_mic_go_and_says_so(audio):
    stream = _warm_on(audio)
    _feed(np.full(1600, 0.01))
    _feed(np.zeros(1600), times=16)
    assert server._reap_dead_warm() is True
    assert server._warm["stream"] is None and stream.closed is True
    assert "'Stealth BT5.0' went silent" in server._dict["last"]


def test_the_watcher_never_cuts_a_capture(audio):
    stream = _warm_on(audio)
    _feed(np.full(1600, 0.01))
    _feed(np.zeros(1600), times=16)
    with server._lock:
        server._warm["mark"] = 0
    assert server._reap_dead_warm() is False
    assert server._warm["stream"] is stream


def test_a_press_after_the_mic_went_silent_rereads_the_list(audio):
    audio.devices = [_dev(MIC), _dev(LAPTOP)]
    _choose(audio, 0)
    server._warm_dictation_mic()
    _feed(np.full(1600, 0.01))
    _feed(np.zeros(1600), times=16)                  # the mic dropped
    audio.devices = [_dev(LAPTOP)]
    with pytest.raises(server.MicNotConnected):
        server._warm_dictation_mic()
    assert server._warm["stream"] is None            # the silent stream was let go


def test_arming_the_same_index_reopens_a_silent_stream(audio):
    first = _warm_on(audio)
    _feed(np.full(1600, 0.01))
    _feed(np.zeros(1600), times=16)
    server.ensure_warm(0)
    assert server._warm["stream"] is not first and first.closed is True


def test_release_clears_the_silence_count(audio):
    _warm_on(audio)
    _feed(np.full(1600, 0.01))
    _feed(np.zeros(1600), times=16)
    server.release_warm()
    with server._lock:
        assert server._warm["heard"] is False and server._warm["zero_frames"] == 0
        assert server._warm["name"] is None
    assert isinstance(server._warm["blocks"], collections.deque)


# ── the pages never put another input in place of a missing mic ──────────────
def _page(name: str) -> str:
    import pathlib
    return (pathlib.Path(server.__file__).parent / name).read_text()


def test_the_web_page_arms_and_records_only_a_chosen_input():
    html = _page("index.html")
    assert "parseInt($('#device').value)" not in html     # every use goes through chosenInput
    for fn in ("async function arm(){", "async function startRec(){"):
        body = html.split(fn, 1)[1].split("\n}", 1)[0]
        assert "chosenInput()" in body and "idx===null" in body, fn
    sync = html.split("function syncFromServer(c){", 1)[1].split("\n}", 1)[0]
    assert "showMissingMic(c)" in sync
    # When the mic is back, the placeholder stays until the new list selects it.
    assert "relist()" in sync and "showMissingMic(c); relist" not in sync
    # Every list read blocks capture and settles the selection against the
    # dictation status read after the list.
    chosen = html.split("function chosenInput(){", 1)[1].split("}", 1)[0]
    assert "if(listing) return null" in chosen
    read = html.split("async function readDevices() {", 1)[1].split("\n}", 1)[0]
    assert read.index("/api/devices") < read.index("/api/dictation/status")
    assert "device_connected: Boolean(o)" in read


def test_the_training_page_stops_when_the_mic_is_not_connected():
    html = _page("train.html")
    load = html.split("async function loadMic() {", 1)[1].split("\n}", 1)[0]
    assert "named && !byName" in load and "mic = null" in load


def test_a_refresh_cannot_shift_the_index_between_finding_the_mic_and_opening_it(
        audio, monkeypatch):
    audio.devices = [_dev(MIC), _dev(LAPTOP)]
    _choose(audio, 0)
    # PortAudio's list changes only when it is re-read, to what is plugged in.
    world = {"now": [_dev(MIC), _dev(LAPTOP)]}
    monkeypatch.setattr(server.sd, "_initialize",
                        lambda: setattr(audio, "devices", list(world["now"])))
    found = server._dictation_device

    def find_then_race():
        idx = found()                       # index 0: the mic, in the list as read
        world["now"] = [_dev(LAPTOP)]       # then the mic drops, and a re-read
        refresh = threading.Thread(target=server._refresh_devices, daemon=True)
        refresh.start()                     # would put the laptop mic at index 0
        refresh.join(0.3)                   # an unserialised re-read finishes here
        return idx

    monkeypatch.setattr(server, "_dictation_device", find_then_race)
    server._warm_dictation_mic()
    assert audio.opened[-1].name == MIC     # never the laptop mic at the old index


# ── a client's pick is opened by name, even from an older list ──────────────
def test_arming_a_pick_from_an_older_list_opens_it_by_name(audio):
    audio.devices = [_dev(LAPTOP), _dev(MIC)]       # the client saw the mic at 0
    r = client.post("/api/mic/arm", json={"device_index": 0, "device_name": MIC})
    assert r.status_code == 200 and audio.opened[-1].name == MIC


def test_arming_a_named_pick_that_is_gone_opens_nothing(audio):
    audio.devices = [_dev(LAPTOP)]
    r = client.post("/api/mic/arm", json={"device_index": 0, "device_name": MIC})
    assert r.status_code == 409 and r.json()["error"] == "'Stealth BT5.0' is not connected"
    assert audio.opened == []


def test_arming_by_index_alone_still_works(audio):
    audio.devices = [_dev(LAPTOP), _dev(MIC)]
    assert client.post("/api/mic/arm", json={"device_index": 1}).status_code == 200
    assert audio.opened[-1].name == MIC


def test_recording_a_pick_from_an_older_list_opens_it_by_name(audio):
    audio.devices = [_dev(LAPTOP), _dev(MIC)]
    r = client.post("/api/record/start", json={"device_index": 0, "device_name": MIC})
    assert r.status_code == 200 and audio.opened[-1].name == MIC


def test_choosing_a_named_pick_stores_where_it_is_now(audio):
    audio.devices = [_dev(LAPTOP), _dev(MIC)]
    s = client.post("/api/dictation", json={"device_index": 0, "device_name": MIC}).json()
    assert s["device"] == 1 and s["device_name"] == MIC


def test_choosing_a_named_pick_that_is_gone_changes_nothing(audio):
    audio.devices = [_dev(LAPTOP)]
    before = client.get("/api/dictation/status").json()
    r = client.post("/api/dictation", json={"device_index": 0, "device_name": MIC,
                                            "hotkey": "f8"})
    assert r.status_code == 409
    after = client.get("/api/dictation/status").json()
    assert after == before


def test_switching_between_same_named_inputs_moves_the_capture(audio):
    audio.devices = [_dev(MIC), _dev(MIC)]          # two of the same model
    _choose(audio, 0)
    server._warm_dictation_mic()
    assert audio.opened[-1].device == 0
    server._dict.update(enabled=True, listener=object())   # dictation running
    client.post("/api/dictation", json={"device_index": 1, "device_name": MIC})
    assert server._warm["device"] == 1 and audio.opened[-1].device == 1
