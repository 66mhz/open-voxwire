"""Training from this machine (voicetrain/remote.py): the profile goes to the
configured machine, the trainer runs there, and the model comes back.

No network here. A stand-in `ssh` runs each remote command in a local shell
whose home folder is a temp dir, and a stand-in Python plays the trainer, so
the real code path (tar streams, quoting, the swap into the profile) is what
runs."""
import json
import os
import stat
import subprocess
import sys
import time

import numpy as np
import pytest
import soundfile as sf

from voicetrain import dataset as vd
from voicetrain import remote

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ssh is a POSIX shell script")

FAKE_SSH = """#!/bin/sh
# Stand-in for ssh: skip the options and the host, run the command here.
while [ $# -gt 1 ]; do shift; done
HOME="$FAKE_HOME" exec sh -c "$1"
"""
FAKE_PYTHON = """#!/bin/sh
# Stand-in trainer. Called as: python -u -m voicetrain.finetune <profile> [options]
prof="$4"
test -f voicetrain/finetune.py && test -f stt/models.py || { echo "trainer code missing"; exit 3; }
test -f "$prof/manifest.jsonl" || { echo "no manifest"; exit 4; }
if [ "$5" = "--fail" ]; then echo "CUDA out of memory"; exit 1; fi
echo "[voicetrain] trained on $(ls "$prof/clips" | wc -l | tr -d ' ') clips $5"
out="$prof"; weights=model.safetensors; prev=""
for a in "$@"; do
  if [ "$prev" = "--base" ]; then out="$prof/$a"; weights=weights.safetensors; echo "[voicetrain] base $a"; fi
  prev="$a"
done
mkdir -p "$out/model-mlx"
echo '{}' > "$out/model-mlx/config.json"
printf weights > "$out/model-mlx/$weights"
echo '{"base_wer": 0.2, "tuned_wer": 0.1, "verdict": "better"}' > "$out/report.json"
"""


def _script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """(profile with 3 takes, Host, the stand-in machine's home folder)."""
    home = tmp_path / "gpu home"                    # a space: quoting must hold
    home.mkdir()
    monkeypatch.setenv("FAKE_HOME", str(home))
    ssh = _script(tmp_path / "bin" / "ssh", FAKE_SSH)
    _script(home / "vt" / ".venv" / "bin" / "python", FAKE_PYTHON)
    prof = vd.Profile("me", root=tmp_path / "voice-data")
    t = np.arange(2 * vd.SAMPLE_RATE) / vd.SAMPLE_RATE
    wav = tmp_path / "take.wav"
    sf.write(wav, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), vd.SAMPLE_RATE)
    for _ in range(3):
        prof.add_clip(prof.next_prompt(), wav)
    return prof, remote.Host("gpu-box", "vt", ssh=(str(ssh),)), home


def test_a_run_sends_trains_and_installs_the_model(rig):
    prof, host, home = rig
    (prof.dir / "model-mlx").mkdir()
    (prof.dir / "model-mlx" / "model.safetensors").write_text("the old model")
    lines, stages = [], []
    report = remote.run(prof, host, on_line=lines.append, on_stage=stages.append)
    assert report == {"base_wer": 0.2, "tuned_wer": 0.1, "verdict": "better", "installed": True}
    assert stages == ["check", "send", "train", "fetch", "done"]
    assert "sent 3 clips" in lines and "[voicetrain] trained on 3 clips" in lines
    assert (prof.dir / "model-mlx" / "model.safetensors").read_text() == "weights"
    assert json.loads((prof.dir / "report.json").read_text())["verdict"] == "better"
    assert not list(prof.dir.glob(".incoming-*")) and not (prof.dir / ".model-mlx.old").exists()
    # on the machine: the trainer's code, the clips, and nothing readable by others
    there = home / "vt" / "profiles" / "me"
    assert list((home / "vt" / "code").iterdir()) == []     # this run's copy of the trainer is gone
    assert len(list((there / "clips").glob("*.wav"))) == 3
    assert stat.S_IMODE((there / "clips").stat().st_mode) & 0o077 == 0
    assert stat.S_IMODE(next((there / "clips").iterdir()).stat().st_mode) & 0o077 == 0


def test_a_take_removed_here_is_gone_there_on_the_next_run(rig):
    prof, host, home = rig
    remote.run(prof, host)
    prof.remove(next(iter(prof.entries())))
    remote.run(prof, host)
    assert len(list((home / "vt" / "profiles" / "me" / "clips").glob("*.wav"))) == 2


def test_trainer_options_and_a_wrapper_command_are_passed_through(rig, tmp_path):
    prof, host, home = rig
    _script(home / "lock", '#!/bin/sh\necho "locked for $1"\nshift\nexec "$@"\n')
    wrapped = remote.Host(host.host, host.dir, wrap='"$HOME"/lock voxwire', ssh=host.ssh)
    lines = []
    remote.run(prof, wrapped, ["--steps"], on_line=lines.append)
    assert "locked for voxwire" in lines and "[voicetrain] trained on 3 clips --steps" in lines


def test_a_failed_training_run_says_why_and_keeps_the_model_in_use(rig):
    prof, host, _ = rig
    (prof.dir / "model-mlx").mkdir()
    (prof.dir / "model-mlx" / "model.safetensors").write_text("the old model")
    with pytest.raises(remote.RemoteError, match=r"training failed \(exit 1\): CUDA out of memory"):
        remote.run(prof, host, ["--fail"])
    assert (prof.dir / "model-mlx" / "model.safetensors").read_text() == "the old model"


def test_a_machine_without_the_trainer_environment_says_how_to_fix_it(rig):
    prof, host, _ = rig
    bare = remote.Host(host.host, "elsewhere", ssh=host.ssh)
    with pytest.raises(remote.RemoteError, match="no Python at elsewhere/.venv/bin/python"):
        remote.run(prof, bare)


def test_an_unreachable_machine_and_an_empty_profile_fail_clearly(rig, tmp_path):
    prof, host, _ = rig
    gone = remote.Host(host.host, host.dir, ssh=(str(_script(tmp_path / "bin" / "down",
                                                          "#!/bin/sh\necho 'Connection refused' >&2\nexit 255\n")),))
    with pytest.raises(remote.RemoteError, match="reaching the training machine failed: Connection refused"):
        remote.run(prof, gone)
    with pytest.raises(remote.RemoteError, match="nothing recorded yet"):
        remote.run(vd.Profile("empty", root=prof.dir.parent), host)


def test_only_the_trainer_code_and_listed_clips_are_sent(rig):
    prof, _, _ = rig
    names = [name for _, name in remote.code_files()]
    assert "voicetrain/finetune.py" in names and "stt/models.py" in names and "voicetrain/prompts.txt" in names
    assert all(n.split("/")[0] in remote.CODE_PACKAGES and "__pycache__" not in n for n in names)
    (prof.dir / "words.txt").write_text("Secret Project\n")
    (prof.dir / "clips" / "stray.wav").write_bytes(b"not in the manifest")
    sent = [name for _, name in remote.profile_files(prof)]
    assert sent[0] == "manifest.jsonl" and len(sent) == 4 and "clips/stray.wav" not in sent


# ── configuration ───────────────────────────────────────────────────────────
def test_no_host_means_the_feature_is_off(tmp_path):
    assert remote.load_config(tmp_path, env={}) is None


def test_config_comes_from_the_data_folder_and_the_environment_wins(tmp_path):
    (tmp_path / remote.CONFIG_FILE).write_text(json.dumps(
        {"host": "from-file", "dir": "~/train", "wrap": "queue run --", "python": 3}))
    h = remote.load_config(tmp_path, env={})
    assert (h.host, h.dir, h.wrap, h.python_path) == ("from-file", "~/train", "queue run --", "~/train/.venv/bin/python")
    h = remote.load_config(tmp_path, env={"VOXWIRE_TRAIN_HOST": "me@gpu.example", "VOXWIRE_TRAIN_PYTHON": "/opt/py"})
    assert (h.host, h.dir, h.python_path) == ("me@gpu.example", "~/train", "/opt/py")
    (tmp_path / remote.CONFIG_FILE).write_text("not json")
    assert remote.load_config(tmp_path, env={}) is None


@pytest.mark.parametrize("host", ["-oProxyCommand=evil", "a b", "host;rm -rf x", "$(id)"])
def test_a_host_that_could_be_an_option_or_a_command_is_refused(tmp_path, host):
    with pytest.raises(remote.RemoteError, match="not an ssh destination"):
        remote.load_config(tmp_path, env={"VOXWIRE_TRAIN_HOST": host})


def test_remote_paths_are_quoted_from_the_home_folder():
    assert remote._q("/abs/my dir") == "'/abs/my dir'"
    assert remote._q("~/my dir") == '"$HOME"/\'my dir\''
    assert remote._q("vt/x") == '"$HOME"/vt/x'
    assert remote._q("x; rm -rf y") == '"$HOME"/\'x; rm -rf y\''


# ── the background job the page follows ─────────────────────────────────────
def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


def test_a_job_reports_progress_and_refuses_a_second_run(rig):
    prof, host, _ = rig
    release, done = [], []

    def runner(profile, h, args, on_line, on_stage, base=None):
        on_stage("train")
        on_line("[NeMo I] a library's own chatter")
        on_line("[voicetrain] step 1/3")
        _wait(lambda: release)
        return {"verdict": "better"}

    job = remote.Job()
    assert job.status()["state"] == "idle"
    assert job.start(prof, host, on_done=done.append, runner=runner)
    _wait(lambda: job.status()["progress"])
    s = job.status()
    assert (s["state"], s["stage"], s["profile"]) == ("running", "train", "me")
    assert s["progress"] == ["step 1/3"] and len(s["lines"]) == 2    # the page follows the trainer's own lines
    assert not job.start(prof, host, runner=runner)            # one at a time
    release.append(1)
    _wait(lambda: job.status()["state"] == "done")
    assert job.status()["report"] == {"verdict": "better"} and done == [{"verdict": "better"}]


def test_a_job_that_fails_shows_the_reason_and_can_run_again(rig):
    prof, host, _ = rig

    def broken(*a, **k):
        raise remote.RemoteError("training failed (exit 1): out of memory")

    job = remote.Job()
    job.start(prof, host, runner=broken)
    _wait(lambda: job.status()["state"] == "error")
    assert job.status()["error"] == "training failed (exit 1): out of memory"
    assert job.start(prof, host, runner=lambda *a, **k: {})
    _wait(lambda: job.status()["state"] == "done")


def test_cli_without_a_host_says_what_to_set(tmp_path, monkeypatch, capsys):
    for key in list(os.environ):
        if key.startswith("VOXWIRE_TRAIN_"):
            monkeypatch.delenv(key)
    assert remote.main(["--data-dir", str(tmp_path)]) == 2
    assert "VOXWIRE_TRAIN_HOST" in capsys.readouterr().err


def test_cv_only_is_refused_before_anything_is_sent(rig):
    prof, host, home = rig
    with pytest.raises(remote.RemoteError, match="--cv-only saves no model"):
        remote.run(prof, host, ["--cv-only"])
    assert not (home / "vt" / "profiles").exists()


def test_a_take_saved_during_the_upload_waits_for_the_next_run(rig, monkeypatch, tmp_path):
    prof, host, home = rig
    real_send = remote._send

    def send(h, command, files, what):
        if what == "sending the trainer":          # the recordings go next: save a take now
            prof.add_clip(prof.next_prompt(), tmp_path / "take.wav")
        return real_send(h, command, files, what)

    monkeypatch.setattr(remote, "_send", send)
    lines = []
    remote.run(prof, host, on_line=lines.append)
    there = home / "vt" / "profiles" / "me"
    sent = [json.loads(line) for line in (there / "manifest.jsonl").read_text().splitlines()]
    assert len(sent) == 3 and len(list((there / "clips").glob("*.wav"))) == 3
    assert "[voicetrain] trained on 3 clips" in lines and len(prof.entries()) == 4
    assert not list(prof.dir.glob(".snapshot-*"))


def test_a_run_that_is_not_clearly_better_keeps_the_model_you_have(rig, monkeypatch):
    prof, host, home = rig
    (prof.dir / "model-mlx").mkdir()
    (prof.dir / "model-mlx" / "model.safetensors").write_text("the model in use")
    (prof.dir / "report.json").write_text('{"verdict": "better", "tuned_wer": 0.05}')
    script = home / "vt" / ".venv" / "bin" / "python"
    script.write_text(script.read_text().replace('"verdict": "better"', '"verdict": "unclear"'))
    lines = []
    report = remote.run(prof, host, on_line=lines.append)
    assert report["verdict"] == "unclear" and report["installed"] is False
    assert (prof.dir / "model-mlx" / "model.safetensors").read_text() == "the model in use"
    assert json.loads((prof.dir / "report.json").read_text())["tuned_wer"] == 0.05
    assert json.loads((prof.dir / remote.LAST_RUN).read_text())["verdict"] == "unclear"
    assert any("kept the model you have" in line for line in lines)
    assert not list(prof.dir.glob(".incoming-*"))


def test_a_failed_install_puts_back_both_the_model_and_its_report(rig, monkeypatch):
    prof, host, _ = rig
    (prof.dir / "model-mlx").mkdir()
    (prof.dir / "model-mlx" / "model.safetensors").write_text("the model in use")
    (prof.dir / "report.json").write_text('{"verdict": "better", "tuned_wer": 0.05}')

    def full_disk(live, target):
        raise OSError("No space left on device")

    monkeypatch.setattr(remote.publish, "_point", full_disk)
    with pytest.raises(remote.RemoteError, match="installing the model failed: No space left"):
        remote.run(prof, host)
    assert (prof.dir / "model-mlx" / "model.safetensors").read_text() == "the model in use"
    assert json.loads((prof.dir / "report.json").read_text())["tuned_wer"] == 0.05
    assert sorted(p.name for p in prof.dir.iterdir() if p.name.startswith(".")) == [".train.lock"]


def test_a_model_and_its_report_change_together_in_one_switch(rig):
    prof, host, _ = rig
    remote.run(prof, host)
    remote.run(prof, host)
    live, report = prof.dir / "model-mlx", prof.dir / "report.json"
    assert live.is_symlink() and report.is_symlink()
    assert json.loads(report.read_text()) == json.loads((live / "report.json").read_text())
    assert len(list(prof.dir.glob(".model-mlx.v*"))) == 2          # the one in use and the one before


def test_one_run_per_profile_at_a_time_on_this_machine(rig):
    import fcntl
    prof, host, home = rig
    with open(prof.dir / ".train.lock", "a+") as held:          # another process's run
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(remote.RemoteError, match="already going on this machine"):
            remote.run(prof, host)
    assert not (home / "vt" / "profiles" / "me" / "clips").exists()   # nothing was sent
    remote.run(prof, host)                                     # free again: runs


def test_one_run_per_profile_at_a_time_on_the_training_machine(rig):
    prof, host, home = rig
    lock = home / "vt" / "profiles" / "me.lock"
    lock.mkdir(parents=True)                                    # a run started from elsewhere
    (lock / "owner").write_text("someone else\n")
    with pytest.raises(remote.RemoteError, match="going on the training machine"):
        remote.run(prof, host)
    assert (lock / "owner").read_text() == "someone else\n"    # theirs is left alone
    old = time.time() - (remote.LOCK_STALE_MINUTES + 5) * 60
    os.utime(lock, (old, old))                                  # that run died long ago
    remote.run(prof, host)
    assert not lock.exists()                                    # ours is released at the end


def test_each_run_has_its_own_trainer_code_and_dead_runs_copies_are_cleared(rig):
    prof, host, home = rig
    code = home / "vt" / "code"
    (code / "running-elsewhere").mkdir(parents=True)          # another profile's run, in progress
    (code / "dead").mkdir()
    old = time.time() - (remote.LOCK_STALE_MINUTES + 5) * 60
    os.utime(code / "dead", (old, old))
    seen = []
    real_send = remote._send

    def send(h, command, files, what):
        if what == "sending the trainer":
            seen.append(command)
        return real_send(h, command, files, what)

    remote._send = send
    try:
        remote.run(prof, host)
    finally:
        remote._send = real_send
    assert sorted(p.name for p in code.iterdir()) == ["running-elsewhere"]
    assert "rm -rf" not in seen[0] and "/code/" in seen[0]   # never touches another run's code


@pytest.mark.parametrize("fail_at", ["link", "switch"])
def test_a_failure_while_installing_leaves_the_model_and_its_scores_together(rig, monkeypatch, fail_at):
    prof, host, _ = rig
    (prof.dir / "model-mlx").mkdir()                          # a model from before versions
    (prof.dir / "model-mlx" / "model.safetensors").write_text("the model in use")
    (prof.dir / "report.json").write_text('{"verdict": "better", "tuned_wer": 0.05}')

    def broken(*a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(remote.publish, "link" if fail_at == "link" else "publish", broken)
    with pytest.raises(remote.RemoteError, match="No space left"):
        remote.run(prof, host)
    assert (prof.dir / "model-mlx" / "model.safetensors").read_text() == "the model in use"
    assert json.loads((prof.dir / "report.json").read_text())["tuned_wer"] == 0.05


def test_a_queued_or_training_run_keeps_its_lock_and_code_alive(rig, monkeypatch, tmp_path):
    # A queue (the wrap command) can hold the trainer for hours: the run renews
    # its lock and code folder meanwhile, so nothing takes them for a dead run's.
    prof, host, home = rig
    monkeypatch.setattr(remote, "HEARTBEAT_SECONDS", 1)
    marks = tmp_path / "marks"
    _script(home / "queue", f'''#!/bin/sh
lock="$HOME/vt/profiles/me.lock"
python3 -c 'import os,sys; print(os.stat(sys.argv[1]).st_mtime)' "$lock" >> "{marks}"
sleep 2.5
python3 -c 'import os,sys; print(os.stat(sys.argv[1]).st_mtime)' "$lock" >> "{marks}"
exec "$@"
''')
    queued = remote.Host(host.host, host.dir, wrap='"$HOME"/queue', ssh=host.ssh)
    remote.run(prof, queued)
    before, after = (float(x) for x in marks.read_text().split())
    assert after > before                                   # renewed while it waited
    assert not (home / "vt" / "profiles" / "me.lock").exists()


def test_the_lock_stays_alive_while_the_model_comes_back(rig, monkeypatch):
    # The trainer's own renewal ends with training; fetching a 2.5 GB model
    # can take a while, and the lock must not look abandoned meanwhile.
    prof, host, home = rig
    monkeypatch.setattr(remote, "HEARTBEAT_SECONDS", 1)
    lock = home / "vt" / "profiles" / "me.lock"
    marks, real_fetch = [], remote._fetch

    def slow_fetch(h, command, dest):
        marks.append(lock.stat().st_mtime)
        time.sleep(2.5)
        marks.append(lock.stat().st_mtime)
        return real_fetch(h, command, dest)

    monkeypatch.setattr(remote, "_fetch", slow_fetch)
    remote.run(prof, host)
    assert marks[1] > marks[0]                               # renewed during the fetch
    assert not lock.exists()


def test_a_renewal_left_behind_by_an_exec_wrapper_never_brings_the_lock_back(rig, monkeypatch):
    # `exec` in the wrap command replaces the shell, so its EXIT trap never
    # runs and the training machine's renewal outlives the trainer.
    prof, host, home = rig
    monkeypatch.setattr(remote, "HEARTBEAT_SECONDS", 1)
    remote.run(prof, remote.Host(host.host, host.dir, wrap="exec", ssh=host.ssh))
    time.sleep(2.5)                                          # past the next beat
    lock = home / "vt" / "profiles" / "me.lock"
    assert not lock.exists() and not lock.is_symlink()       # not made again, as a file or anything
    remote.run(prof, host)                                   # and the next run is not kept out


def test_a_renewal_touches_only_a_lock_this_run_still_owns(tmp_path):
    lock = tmp_path / "me.lock"
    renew = remote._renew(str(lock), "abc123", (str(tmp_path / "code"),))
    subprocess.run(["sh", "-c", renew])                       # released: nothing is made
    assert not lock.exists() and not (tmp_path / "code").exists()
    lock.mkdir()
    (lock / "owner").write_text("someone-else\n")
    old = time.time() - 3600
    os.utime(lock, (old, old))
    subprocess.run(["sh", "-c", renew])                       # another run's: left alone
    assert lock.stat().st_mtime == pytest.approx(old, abs=1)
    (lock / "owner").write_text("abc123\n")
    subprocess.run(["sh", "-c", renew])
    assert lock.stat().st_mtime > old + 60                   # ours: renewed


def test_a_whisper_run_goes_into_its_own_folder_beside_parakeet(rig):
    prof, host, _ = rig
    (prof.dir / "model-mlx").mkdir()
    (prof.dir / "model-mlx" / "model.safetensors").write_text("the parakeet model")
    lines = []
    report = remote.run(prof, host, ["--steps"], on_line=lines.append, base="whisper-large-v3")
    assert report["verdict"] == "better" and "[voicetrain] base whisper-large-v3" in lines
    home = prof.dir / "whisper-large-v3"
    assert (home / "model-mlx" / "weights.safetensors").read_text() == "weights"
    assert json.loads((home / "report.json").read_text())["tuned_wer"] == 0.1
    assert (prof.dir / "model-mlx" / "model.safetensors").read_text() == "the parakeet model"
    assert not (prof.dir / "report.json").exists()


@pytest.mark.parametrize("base, args, why", [
    ("whisper-tiny", [], "not a model voice training knows"),
    ("parakeet-v2", ["--base", "whisper-large-v3"], "name the model to train with base"),
    ("parakeet-v2", ["--base=whisper-large-v3"], "name the model to train with base"),
])
def test_a_base_is_checked_before_anything_is_sent(rig, base, args, why):
    prof, host, home = rig
    with pytest.raises(remote.RemoteError, match=why):
        remote.run(prof, host, args, base=base)
    assert not (home / "vt" / "profiles").exists()
