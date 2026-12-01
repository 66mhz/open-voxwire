"""Train from this machine: send a profile to your GPU machine over SSH, run the
trainer there, and bring the model back.

    python -m voicetrain.remote [--profile default] [-- trainer options]

One command (or the Train button on the /train page) replaces the copy, run,
copy-back steps in docs/voice-training.md. It does four things:

  1. sends this checkout's trainer code (stt/ and voicetrain/), so both ends
     always run the same version;
  2. sends the profile's manifest and clips;
  3. runs `voicetrain.finetune` there and relays its log;
  4. brings back model-mlx/ and report.json, and swaps them into the profile
     (for a Whisper base, into the profile's <base>/ folder: stt.models.trained_dir).
     A model already there is replaced only by one whose cross-check says
     "better": a run that isn't clearly better leaves the model you have (and
     may be using) as it was, and its report is kept as last-run.json.

The GPU machine is yours and is named only in local configuration, never in
the repository. Set it in the environment, or in <data dir>/train-host.json
(the data dir is git-ignored) as {"host": ..., "dir": ..., "python": ..., "wrap": ...}:

  VOXWIRE_TRAIN_HOST    what you would type after `ssh` (a host alias or
                        user@host). Key-based login; nothing here ever prompts.
  VOXWIRE_TRAIN_DIR     a folder on that machine (default voxwire-train, in the
                        home folder). Each run's code goes in <dir>/code/<run>
                        (removed afterwards), data in <dir>/profiles/<profile>,
                        readable by you alone.
  VOXWIRE_TRAIN_PYTHON  the Python there that has the [train] extra installed
                        (default <dir>/.venv/bin/python)
  VOXWIRE_TRAIN_WRAP    optional: a command put in front of the trainer, for a
                        job queue or a GPU lock (for example `srun --gres=gpu:1`)

Your clips go to that one machine and nowhere else. Only stdlib is imported.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from stt.models import FIRST_TRAIN_BASE, MLX_WEIGHTS, MODELS, TRAIN_BASES, trained_dir
from voicetrain import dataset, publish

CONFIG_FILE = "train-host.json"
DEFAULT_DIR = "voxwire-train"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
CODE_PACKAGES = ("stt", "voicetrain")        # what the trainer imports; nothing else is sent
APP_DIR = Path(__file__).resolve().parent.parent
# An ssh destination: a host alias, host name or user@host. No spaces and no
# leading '-', so it can never be read as an ssh option.
HOST = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.@:-]{0,252}$")
KEEP_LINES = 400
TRAINER_TAG = "[voicetrain]"             # how voicetrain.finetune marks its own log lines
LAST_RUN = "last-run.json"               # the report of a run whose model was not installed


class RemoteError(RuntimeError):
    """The run could not finish. The message says which step failed and why."""


@dataclass(frozen=True)
class Host:
    host: str
    dir: str = DEFAULT_DIR
    python: str = ""
    wrap: str = ""
    ssh: tuple[str, ...] = SSH

    @property
    def python_path(self) -> str:
        return self.python or f"{self.dir.rstrip('/')}/.venv/bin/python"


def load_config(data_dir: Path | None = None, env=None) -> Host | None:
    """The configured GPU machine, or None when there is none. The environment
    wins over train-host.json, key by key. Raises RemoteError for a host name
    that could not be an ssh destination."""
    env = os.environ if env is None else env
    cfg: dict = {}
    path = Path(data_dir or dataset.DATA_DIR) / CONFIG_FILE
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cfg = {k: str(v) for k, v in loaded.items() if isinstance(v, str)}
    except (OSError, ValueError):
        pass
    for key in ("host", "dir", "python", "wrap"):
        value = env.get(f"VOXWIRE_TRAIN_{key.upper()}")
        if value:
            cfg[key] = value
    host = (cfg.get("host") or "").strip()
    if not host:
        return None
    if not HOST.match(host):
        raise RemoteError(f"the training host {host!r} is not an ssh destination "
                          "(a host alias, a host name or user@host)")
    folder = (cfg.get("dir") or DEFAULT_DIR).strip()
    if folder.startswith("-") or not folder:
        raise RemoteError(f"the training folder {folder!r} is not a path")
    return Host(host, folder, (cfg.get("python") or "").strip(), (cfg.get("wrap") or "").strip())


def _q(path: str) -> str:
    """A remote path as a shell word that works from any folder: absolute as it
    is, anything else under the home folder (where an ssh command starts)."""
    if path.startswith("/"):
        return shlex.quote(path)
    return '"$HOME"/' + shlex.quote(path[2:] if path.startswith("~/") else path)


def _ssh(host: Host, command: str) -> list[str]:
    return [*host.ssh, host.host, command]


def _run(host: Host, command: str, what: str) -> str:
    proc = subprocess.run(_ssh(host, command), capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise RemoteError(f"{what} failed: {' / '.join(tail) or f'exit {proc.returncode}'}")
    return proc.stdout


def _send(host: Host, command: str, files: list[tuple[Path, str]], what: str) -> None:
    """Stream `files` (local path, name in the archive) to `command`'s stdin as a tar."""
    proc = subprocess.Popen(_ssh(host, command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|gz") as tar:
            for path, name in files:
                tar.add(path, arcname=name, recursive=False)
    except (OSError, tarfile.TarError):
        pass                                  # the exit status below says what went wrong
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
    out = proc.stdout.read().decode("utf-8", "replace")
    if proc.wait() != 0:
        tail = out.strip().splitlines()[-3:]
        raise RemoteError(f"{what} failed: {' / '.join(tail) or f'exit {proc.returncode}'}")


def code_files(app_dir: Path = APP_DIR) -> list[tuple[Path, str]]:
    """The trainer's code: every .py and .txt under stt/ and voicetrain/."""
    out = []
    for pkg in CODE_PACKAGES:
        for path in sorted((app_dir / pkg).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".txt") and "__pycache__" not in path.parts:
                out.append((path, str(path.relative_to(app_dir))))
    return out


def profile_files(profile: dataset.Profile, entries: dict | None = None) -> list[tuple[Path, str]]:
    """The manifest and the clips it lists (nothing else in the folder is sent).
    `entries` defaults to the manifest as it is on disk now."""
    entries = profile.entries() if entries is None else entries
    if not entries:
        raise RemoteError("nothing recorded yet: read some sentences first")
    out = [(profile.manifest_path, "manifest.jsonl")]
    root = profile.dir.resolve()
    for e in entries.values():
        clip = (profile.dir / e["audio"]).resolve()
        if not clip.is_relative_to(root) or not clip.is_file():
            raise RemoteError(f"clip {e['audio']!r} is missing or outside the profile")
        out.append((clip, str(clip.relative_to(root))))
    return out


def snapshot(profile: dataset.Profile, into: Path) -> list[tuple[Path, str]]:
    """Freeze the profile as it is now: the manifest's entries and their clips,
    hard-linked (or copied) into `into`, with a manifest written from the same
    entries. A take saved while the upload runs then can't put a line in the
    sent manifest whose clip was never sent. Returns `profile_files`' list,
    pointing into the snapshot."""
    entries = profile.entries()              # read once: the manifest and the clips agree
    out = []
    for path, name in profile_files(profile, entries)[1:]:
        dest = into / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, dest)
        except OSError:
            shutil.copy2(path, dest)
        out.append((dest, name))
    manifest = into / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries.values()),
                        encoding="utf-8")
    return [(manifest, "manifest.jsonl"), *out]


def _fetch(host: Host, command: str, dest: Path) -> None:
    """Unpack the tar that `command` writes to stdout into `dest`. Members are
    checked (`filter="data"`): no absolute paths, no links out of `dest`."""
    proc = subprocess.Popen(_ssh(host, command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            tar.extractall(dest, filter="data")
    except (OSError, tarfile.TarError) as exc:
        proc.kill()
        err = proc.stderr.read().decode("utf-8", "replace").strip().splitlines()[-2:]
        raise RemoteError(f"fetching the model failed: {' / '.join(err) or exc}") from None
    finally:
        proc.stdout.close()
    if proc.wait() != 0:
        err = proc.stderr.read().decode("utf-8", "replace").strip().splitlines()[-2:]
        raise RemoteError(f"fetching the model failed: {' / '.join(err) or f'exit {proc.returncode}'}")


# A run renews its lock and its code folder every HEARTBEAT_SECONDS from the
# moment it takes the lock until it lets go (upload, queue, training, fetch,
# install); one not renewed for LOCK_STALE_MINUTES is from a run that died,
# and is cleared.
HEARTBEAT_SECONDS = 120
LOCK_STALE_MINUTES = 60


def _renew(lock: str, token: str, paths: tuple[str, ...] = ()) -> str:
    """The remote command that renews `lock` (and `paths`) while this run owns
    it. It only touches what exists (-c): once the lock is released or taken
    by another run, a late renewal changes nothing."""
    q = _q(lock)
    return f"[ \"$(cat {q}/owner 2>/dev/null)\" = {token} ] && touch -c {q} {' '.join(_q(p) for p in paths)}"


@contextlib.contextmanager
def _local_lock(profile: dataset.Profile):
    """One run per profile on this machine, across processes (the app and the
    command line): an advisory lock on <profile>/.train.lock."""
    try:
        import fcntl
    except ImportError:                       # Windows: the app's Job still runs one at a time
        yield
        return
    with open(profile.dir / ".train.lock", "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RemoteError("a training run for this profile is already going on this machine") from None
        yield


def lock_dir(prof: str) -> str:
    return f"{prof}.lock"


@contextlib.contextmanager
def _remote_lock(host: Host, prof: str, keep: tuple[str, ...] = ()):
    """One run per profile on the training machine, wherever it was started: a
    lock folder made by mkdir (atomic), owned by this run, removed at the end.
    Yields the owner token. While it is held, this process renews the lock and
    the `keep` folders every HEARTBEAT_SECONDS; one not renewed for
    LOCK_STALE_MINUTES is from a run that died, and is cleared."""
    q, token = _q(lock_dir(prof)), secrets.token_hex(8)
    out = _run(host, f"umask 077; if [ -d {q} ] && [ -n \"$(find {q} -maxdepth 0 -mmin +{LOCK_STALE_MINUTES})\" ]; "
                     f"then rm -rf {q}; fi; if mkdir {q} 2>/dev/null; then echo {token} > {q}/owner; "
                     "echo taken; else echo busy; fi", "taking the training machine's lock")
    if out.strip() != "taken":
        raise RemoteError("another training run for this profile is going on the training machine; "
                          "try again when it has finished")
    renew, stop = _renew(lock_dir(prof), token, keep), threading.Event()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                _run(host, renew, "renewing the training machine's lock")
            except RemoteError:
                pass        # one missed beat is fine: the lock goes stale only after LOCK_STALE_MINUTES

    heart = threading.Thread(target=beat, name="voicetrain-lock-heartbeat", daemon=True)
    heart.start()
    try:
        yield token
    finally:
        stop.set()
        heart.join(timeout=30)
        try:
            _run(host, f"[ \"$(cat {q}/owner 2>/dev/null)\" = {token} ] && rm -rf {q}; true",
                 "releasing the training machine's lock")
        except RemoteError:
            pass


def run(profile: dataset.Profile, host: Host, trainer_args: list[str] | None = None,
        on_line=None, on_stage=None, base: str = FIRST_TRAIN_BASE) -> dict:
    """Train `profile` on `host` from `base` (a stt.models.TRAIN_BASES key) and
    install the result. Returns the report.

    `on_stage(name)` is called as each step starts ("check", "send", "train",
    "fetch"), `on_line(text)` for every line the trainer prints.
    """
    say = on_line or (lambda line: None)
    stage = on_stage or (lambda name: None)
    if "--cv-only" in (trainer_args or []):
        raise RemoteError("--cv-only saves no model to bring back: run it on the training "
                          "machine itself (docs/voice-training.md)")
    if base not in TRAIN_BASES:
        raise RemoteError(f"{base!r} is not a model voice training knows ({', '.join(TRAIN_BASES)})")
    if any(a == "--base" or a.startswith("--base=") for a in (trainer_args or [])):
        raise RemoteError("name the model to train with base (--base before the --), not as a trainer option")
    # The trainer's own default is the first base, so its command line (and
    # where it writes) is unchanged for it.
    trainer_args = list(trainer_args or []) + ([] if base == FIRST_TRAIN_BASE else ["--base", base])
    sub = trained_dir(Path("."), base).as_posix()          # "." or the base's folder
    top = host.dir.rstrip("/")
    # The trainer's code goes into a folder of this run's own: a run for
    # another profile can't replace it while this one starts. Folders left by
    # runs that died are cleared after LOCK_STALE_MINUTES.
    code, prof = f"{top}/code/{secrets.token_hex(6)}", f"{top}/profiles/{profile.name}"
    python = host.python_path

    stage("check")
    _run(host, f"umask 077; mkdir -p {_q(code)} {_q(prof)}; find {_q(top + '/code')} -mindepth 1 "
               f"-maxdepth 1 -mmin +{LOCK_STALE_MINUTES} -exec rm -rf {{}} + 2>/dev/null; true",
         "reaching the training machine")
    try:
        _run(host, f"test -x {_q(python)}", "the Python check")
    except RemoteError:
        raise RemoteError(
            f"no Python at {python} on the training machine. Set it up once "
            "(docs/voice-training.md), or point VOXWIRE_TRAIN_PYTHON at it.") from None

    if not profile.entries():
        raise RemoteError("nothing recorded yet: read some sentences first")
    # One run per profile at a time, here and on the training machine, from
    # upload to install: two runs would share the files there and here.
    try:
        with _local_lock(profile), _remote_lock(host, prof, keep=(code,)) as token:
            stage("send")
            frozen = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=profile.dir))
            try:
                files = snapshot(profile, frozen)
                _send(host, f"umask 077; cd {_q(code)} && tar xzf -",
                      code_files(), "sending the trainer")
                _send(host, f"umask 077; cd {_q(prof)} && rm -rf clips manifest.jsonl && tar xzf - "
                            "&& chmod -R go-rwx .", files, "sending the recordings")
            finally:
                shutil.rmtree(frozen, ignore_errors=True)
            say(f"sent {len(files) - 1} clips")

            stage("train")
            args = " ".join(shlex.quote(a) for a in (trainer_args or []))
            # While the trainer waits in a queue (the wrap command) or trains,
            # the training machine renews the lock and this run's code folder
            # itself too, so a sleeping Mac doesn't let them look abandoned.
            # The renewal lives exactly as long as this shell's process ($$,
            # which an `exec` in the wrap command keeps) and stops when the
            # lock is no longer this run's, so it can never outlive the run.
            beat = (f"( while sleep {HEARTBEAT_SECONDS}; do kill -0 $$ 2>/dev/null && "
                    f"{_renew(lock_dir(prof), token, (code,))} || exit 0; done ) "
                    "</dev/null >/dev/null 2>&1 & beat=$!; trap 'kill $beat 2>/dev/null' EXIT; ")
            command = (f"cd {_q(code)} || exit 3; {beat}{host.wrap + ' ' if host.wrap else ''}"
                       f"{_q(python)} -u -m voicetrain.finetune {_q(prof)} {args}").strip()
            proc = subprocess.Popen(_ssh(host, command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, errors="replace")
            tail: list[str] = []
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    tail = (tail + [line])[-8:]
                    say(line)
            if proc.wait() != 0:
                raise RemoteError(f"training failed (exit {proc.returncode}): {' / '.join(tail[-3:])}")

            stage("fetch")
            incoming = Path(tempfile.mkdtemp(prefix=".incoming-", dir=profile.dir))
            try:
                # -h: on the training machine model-mlx is a link to its current version.
                _fetch(host, f"cd {_q(prof + '/' + sub)} && tar chf - model-mlx report.json", incoming)
                model, report_path = incoming / "model-mlx", incoming / "report.json"
                weights = MLX_WEIGHTS[MODELS[base].engine]
                if not (model / "config.json").is_file() or not (model / weights).is_file():
                    raise RemoteError("the training machine returned no converted model")
                report = json.loads(report_path.read_text(encoding="utf-8"))
                home = trained_dir(profile.dir, base)
                home.mkdir(exist_ok=True)
                live = home / "model-mlx"
                if live.exists() and report.get("verdict") != "better":
                    # Keep the model there: it may be the one dictation uses.
                    report["installed"] = False
                    dataset._write_atomic(home / LAST_RUN,
                                          json.dumps(report, indent=2, ensure_ascii=False) + "\n")
                    say(f"[voicetrain] not clearly better ({report.get('verdict')}): kept the model you have")
                    stage("done")
                    return report
                report["installed"] = True
                # The report travels inside the model folder, and report.json is a
                # link into it: one switch of the model-mlx link (voicetrain.publish)
                # changes the model and its scores together, and a failure changes
                # neither. The link is made first, pointing into the model in use
                # (which gets its own report first if it predates versions), so
                # nothing is left to do after the switch.
                dataset._write_atomic(model / "report.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
                link = home / "report.json"
                if live.exists():
                    if not (live / "report.json").is_file() and link.is_file() and not link.is_symlink():
                        dataset._write_atomic(live / "report.json", link.read_text(encoding="utf-8"))
                    publish.link(link, "model-mlx/report.json")
                    publish.publish(model, live)
                else:
                    publish.publish(model, live)
                    try:
                        publish.link(link, "model-mlx/report.json")
                    except OSError:
                        pass        # a first model: its scores are read from inside it anyway
                (home / LAST_RUN).unlink(missing_ok=True)
            except (OSError, ValueError) as exc:
                raise RemoteError(f"installing the model failed: {exc}") from None
            finally:
                shutil.rmtree(incoming, ignore_errors=True)
            stage("done")
            return report
    finally:
        try:
            _run(host, f"rm -rf {_q(code)}", "removing this run's copy of the trainer")
        except RemoteError:
            pass

class Job:
    """One training run in the background, for the /train page to start and
    follow. Only one runs at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state = "idle"                   # idle | running | done | error
        self.stage = ""
        self.lines: list[str] = []            # everything the run printed (the tail is kept)
        self.progress: list[str] = []         # the trainer's own stage lines, for the page
        self.error = ""
        self.report: dict | None = None
        self.profile = ""
        self.base = ""

    def status(self) -> dict:
        with self._lock:
            return {"state": self.state, "stage": self.stage, "profile": self.profile, "base": self.base,
                    "lines": self.lines[-30:], "progress": self.progress[-10:],
                    "error": self.error, "report": self.report}

    def start(self, profile: dataset.Profile, host: Host, trainer_args: list[str] | None = None,
              on_done=None, runner=None, base: str = FIRST_TRAIN_BASE) -> bool:
        """Start a run; False if one is already going."""
        runner = runner or run
        with self._lock:
            if self.state == "running":
                return False
            self.state, self.stage, self.lines, self.error = "running", "check", [], ""
            self.progress, self.report, self.profile, self.base = [], None, profile.name, base

        def line(text: str) -> None:
            with self._lock:
                self.lines = (self.lines + [text])[-KEEP_LINES:]
                # The training libraries log a lot; the trainer's own lines are
                # the ones a person follows.
                if text.startswith(TRAINER_TAG) or text.startswith("sent "):
                    self.progress = (self.progress + [text.removeprefix(TRAINER_TAG).strip()])[-KEEP_LINES:]

        def stage(name: str) -> None:
            with self._lock:
                self.stage = name

        def work() -> None:
            try:
                report = runner(profile, host, trainer_args, on_line=line, on_stage=stage, base=base)
            except Exception as exc:                 # shown on the page, never raised into the server
                with self._lock:
                    self.state = "error"
                    self.error = str(exc) if isinstance(exc, RemoteError) else f"{type(exc).__name__}: {exc}"
                return
            with self._lock:
                self.state, self.stage, self.report = "done", "done", report
            if on_done:
                on_done(report)

        threading.Thread(target=work, daemon=True).start()
        return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m voicetrain.remote", description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", default=dataset.DEFAULT_PROFILE)
    ap.add_argument("--data-dir", type=Path, default=None, help="where profiles live (default: voice-data/)")
    ap.add_argument("--base", default=FIRST_TRAIN_BASE, choices=list(TRAIN_BASES),
                    help="the model to train (default %(default)s)")
    ap.add_argument("trainer_args", nargs="*", help="options passed to voicetrain.finetune (after --)")
    args = ap.parse_args(argv)
    try:
        profile = dataset.Profile(args.profile, args.data_dir)
        host = load_config(args.data_dir)
        if host is None:
            raise RemoteError("no training machine is set: export VOXWIRE_TRAIN_HOST "
                              f"(or write {CONFIG_FILE} in the data folder)")
        report = run(profile, host, args.trainer_args, on_line=print,
                     on_stage=lambda s: print(f"[remote] {s}", flush=True), base=args.base)
    except (RemoteError, ValueError) as exc:
        print(f"remote: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: report.get(k) for k in ("base_wer", "tuned_wer", "verdict", "change_points",
                                                 "change_ci95_points", "n_train", "n_test")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
