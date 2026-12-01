"""Replace a model folder in one step, so nothing ever finds it missing or half there.

A trained model lives at a fixed path (`<profile>/model-mlx`), and dictation may
load it at any moment. Renaming the old folder away and the new one into place
is two steps, with a moment between them where the path does not exist, and a
crash there leaves it gone. Instead:

    model-mlx -> .model-mlx.v1764291234567890123     (a symlink)
    .model-mlx.v1764291234567890123/                  (the folder itself)

`publish` moves the new folder in under a fresh version name and repoints the
link with one `os.replace`, which is atomic: a reader sees the old model or the
new one, never neither. The previous version is kept (a reader may still be
loading it) and older ones are removed. A folder from before versions is turned
into a version the first time; that one switch is the only two-step moment.

One publication at a time per path, across processes: each holds an advisory
lock on .<name>.lock from the version rename through the switch and the
pruning, so one can never prune a version another is about to switch to.

The link target is relative, so a profile folder can be moved or copied whole.
Only stdlib.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import time
from pathlib import Path


def versions(live: Path) -> list[Path]:
    """The version folders behind `live`, oldest first."""
    live = Path(live)
    return sorted((p for p in live.parent.glob(f".{live.name}.v*") if p.is_dir() and not p.is_symlink()),
                  key=lambda p: p.name)


def _point(live: Path, target: str) -> None:
    tmp = live.parent / f".{live.name}.link-{os.getpid()}-{time.time_ns()}"
    os.symlink(target, tmp)
    try:
        os.replace(tmp, live)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def link(path: Path, target: str) -> None:
    """Make `path` a symlink to `target` (relative to its folder) in one step,
    replacing a file or link already there."""
    path = Path(path)
    if path.is_symlink() and os.readlink(path) == target:
        return
    _point(path, target)


@contextlib.contextmanager
def one_at_a_time(live: Path):
    """Wait for any other publication to `live` to finish (an advisory lock on
    .<name>.lock beside it). Not re-entrant: never nest two for one path."""
    try:
        import fcntl
    except ImportError:                       # Windows: no flock; one process publishes
        yield
        return
    with open(live.parent / f".{live.name}.lock", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def publish(staged: Path, live: Path, keep: int = 1) -> Path:
    """Make `live` show the complete folder `staged` (on the same filesystem).
    Returns the version folder it became. On any failure `live` is left as it
    was and `staged` is gone; `keep` earlier versions are kept, older removed."""
    staged, live = Path(staged), Path(live)
    with one_at_a_time(live):
        version = live.parent / f".{live.name}.v{time.time_ns()}"
        staged.rename(version)
        legacy = None
        try:
            if live.is_dir() and not live.is_symlink():
                # A plain folder from before versions becomes a version itself,
                # named to sort before every real version (it is older than all).
                legacy = live.parent / f".{live.name}.v0{time.time_ns()}"
                live.rename(legacy)
            _point(live, version.name)
        except BaseException:
            if legacy is not None and not live.exists() and not live.is_symlink():
                legacy.rename(live)
            shutil.rmtree(version, ignore_errors=True)
            raise
        current = version.name
        older = [v for v in versions(live) if v.name != current]
        for old in older[:max(0, len(older) - keep)]:
            shutil.rmtree(old, ignore_errors=True)
        return version
