"""Menubar ← server config. menubar.py imports rumps and PyObjC, which
exist only on macOS, so those are stubbed and only the pure choice of which
input device the menu uses is exercised."""
import sys
import types

import pytest

INPUTS = [{"index": 2, "name": "MacBook Pro Microphone"},
          {"index": 5, "name": "Stealth throat mic"}]


@pytest.fixture
def menubar(monkeypatch):
    rumps = types.ModuleType("rumps")

    class _App:
        def __init__(self, *a, **k):
            pass
    rumps.App, rumps.MenuItem, rumps.Timer = _App, object, object
    rumps.alert = rumps.notification = rumps.quit_application = lambda *a, **k: None
    appkit = types.ModuleType("AppKit")
    appkit.NSAlert, appkit.NSAlertFirstButtonReturn = object, 1000
    pyobjc = types.ModuleType("PyObjCTools")
    pyobjc.AppHelper = types.SimpleNamespace(callAfter=lambda *a, **k: None)
    for name, mod in (("rumps", rumps), ("AppKit", appkit), ("PyObjCTools", pyobjc)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "menubar", raising=False)
    import menubar
    return menubar


def test_adopts_the_servers_configured_input(menubar):
    assert menubar.adopt_device({"device": 5, "configured": True}, INPUTS, current=2) == 5


def test_keeps_its_device_when_the_servers_is_not_an_input(menubar):
    assert menubar.adopt_device({"device": 0, "configured": True}, INPUTS, current=2) == 2


def test_ignores_the_servers_placeholder_until_a_client_configures_it(menubar):
    assert menubar.adopt_device({"device": 5, "configured": False}, INPUTS, current=2) == 2


def test_falls_back_to_the_first_input_rather_than_device_zero(menubar):
    assert menubar.adopt_device({"device": 0, "configured": True}, INPUTS, current=None) == 2
    assert menubar.adopt_device({}, INPUTS, current=None) == 2


def test_with_no_inputs_it_keeps_what_it_has(menubar):
    assert menubar.adopt_device({"device": 0, "configured": True}, [], current=None) is None


# ── PR #11 review: enabling never writes back a stale cached config ─────────
def test_enable_sends_neither_cached_model_nor_device_the_server_has(menubar):
    fresh = {"configured": True, "device": 5, "device_name": "Stealth throat mic",
             "model": "set-by-the-web"}
    assert menubar.enable_body(fresh, INPUTS, current=2) == {"enabled": True}


def test_enable_names_the_servers_own_device_when_it_has_no_mic_name(menubar):
    # The index sent is the server's own, so nothing is reverted; the server
    # learns the mic's name from it.
    fresh = {"configured": True, "device": 5, "model": "set-by-the-web"}
    assert menubar.enable_body(fresh, INPUTS, current=2) \
        == {"enabled": True, "device_index": 5, "device_name": "Stealth throat mic"}


def test_enable_on_a_fresh_server_names_an_input_at_index_zero(menubar):
    inputs = [{"index": 0, "name": "MacBook Pro Microphone"}] + INPUTS
    assert menubar.enable_body({"configured": False, "device": 0}, inputs, current=None) \
        == {"enabled": True, "device_index": 0, "device_name": "MacBook Pro Microphone"}


def test_enable_supplies_a_device_only_when_the_servers_is_unusable(menubar):
    assert menubar.enable_body({"configured": False, "device": 0}, INPUTS, current=5) \
        == {"enabled": True, "device_index": 5, "device_name": "Stealth throat mic"}
    assert menubar.enable_body({"configured": True, "device": 9}, INPUTS, current=None) \
        == {"enabled": True, "device_index": 2, "device_name": "MacBook Pro Microphone"}


# ── the server knows its mic by name; an index can move after a Bluetooth drop ──
def test_follows_the_servers_mic_by_name_when_its_index_moved(menubar):
    status = {"configured": True, "device": 2, "device_name": "Stealth throat mic"}
    assert menubar.adopt_device(status, INPUTS, current=2) == 5


def test_ticks_nothing_while_the_servers_mic_is_not_connected(menubar):
    status = {"configured": True, "device": 2, "device_name": "Gone mic",
              "device_connected": False}
    assert menubar.adopt_device(status, INPUTS, current=2) is None


def test_enable_never_swaps_a_mic_the_server_knows_by_name(menubar):
    status = {"configured": True, "device": 9, "device_name": "Gone mic",
              "device_connected": False}
    assert menubar.enable_body(status, INPUTS, current=2) == {"enabled": True}


def test_of_two_same_named_inputs_it_keeps_the_servers(menubar):
    twins = INPUTS + [{"index": 7, "name": "Stealth throat mic"}]
    status = {"configured": True, "device": 7, "device_name": "Stealth throat mic"}
    assert menubar.adopt_device(status, twins, current=2) == 7


def test_input_name_reads_the_menus_own_list(menubar):
    assert menubar.input_name(INPUTS, 5) == "Stealth throat mic"
    assert menubar.input_name(INPUTS, 9) is None and menubar.input_name(INPUTS, None) is None



# ── Arm sends dictation's own mic by name, never an index this menu remembers ──
def test_arm_sends_the_servers_mic_by_name_not_the_menus_old_index(menubar):
    fresh = {"configured": True, "device": 2, "device_name": "Stealth throat mic"}
    assert menubar.arm_body(fresh, INPUTS, current=5) \
        == {"device_index": 2, "device_name": "Stealth throat mic"}


def test_arm_without_a_mic_name_sends_the_menus_device_named(menubar):
    assert menubar.arm_body({}, INPUTS, current=5) \
        == {"device_index": 5, "device_name": "Stealth throat mic"}
    assert menubar.arm_body({"configured": False, "device_name": "x"}, INPUTS, current=None) \
        == {"device_index": 2, "device_name": "MacBook Pro Microphone"}
