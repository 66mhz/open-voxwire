"""Model folders are replaced in one step (voicetrain/publish.py): a reader of
<profile>/model-mlx finds the old model or the new one, never neither."""
import os

import pytest

from voicetrain import publish

pytestmark = pytest.mark.skipif(os.name == "nt", reason="symlinks")


def _folder(path, text):
    path.mkdir()
    (path / "model.safetensors").write_text(text)
    return path


def test_a_folder_from_before_versions_becomes_a_link_to_the_new_version(tmp_path):
    live = _folder(tmp_path / "model-mlx", "old")
    version = publish.publish(_folder(tmp_path / "stage", "new"), live)
    assert live.is_symlink() and os.readlink(live) == version.name          # relative: the folder can move
    assert (live / "model.safetensors").read_text() == "new"
    assert [v.name.startswith(".model-mlx.v0") for v in publish.versions(live)] == [True, False]


def test_each_publish_is_one_switch_and_one_previous_version_is_kept(tmp_path):
    live = tmp_path / "model-mlx"
    seen = []
    for text in ("a", "b", "c"):
        publish.publish(_folder(tmp_path / f"stage-{text}", text), live)
        seen.append((live / "model.safetensors").read_text())
    assert seen == ["a", "b", "c"]
    kept = publish.versions(live)
    assert len(kept) == 2 and (kept[0] / "model.safetensors").read_text() == "b"
    assert not list(tmp_path.glob("stage-*")) and not list(tmp_path.glob(".model-mlx.link-*"))


def test_a_failed_switch_leaves_the_model_there(tmp_path, monkeypatch):
    live = tmp_path / "model-mlx"
    publish.publish(_folder(tmp_path / "s1", "in use"), live)

    def broken(src, dst):
        raise OSError("disk trouble")

    monkeypatch.setattr(publish.os, "replace", broken)
    with pytest.raises(OSError, match="disk trouble"):
        publish.publish(_folder(tmp_path / "s2", "new"), live)
    assert (live / "model.safetensors").read_text() == "in use"
    assert len(publish.versions(live)) == 1 and not list(tmp_path.glob(".model-mlx.link-*"))


def test_a_failed_first_switch_puts_the_plain_folder_back(tmp_path, monkeypatch):
    live = _folder(tmp_path / "model-mlx", "in use")
    monkeypatch.setattr(publish, "_point", lambda live, target: (_ for _ in ()).throw(OSError("no")))
    with pytest.raises(OSError):
        publish.publish(_folder(tmp_path / "s", "new"), live)
    assert not live.is_symlink() and (live / "model.safetensors").read_text() == "in use"
    assert publish.versions(live) == []


def test_link_makes_or_repoints_a_link_in_one_step(tmp_path):
    (tmp_path / "report.json").write_text("a plain file from before")
    publish.link(tmp_path / "report.json", "model-mlx/report.json")
    assert os.readlink(tmp_path / "report.json") == "model-mlx/report.json"
    publish.link(tmp_path / "report.json", "model-mlx/report.json")      # already so: nothing to do
    assert os.readlink(tmp_path / "report.json") == "model-mlx/report.json"


def test_publications_to_one_path_take_turns(tmp_path, monkeypatch):
    # One publication pauses between moving its version in and switching to it;
    # two more arrive meanwhile. They must wait, not prune the paused one's
    # version, so the link never ends up pointing at a deleted folder.
    import threading
    live = tmp_path / "model-mlx"
    publish.publish(_folder(tmp_path / "s0", "first"), live)
    paused, go = threading.Event(), threading.Event()
    real_point = publish._point

    def slow_point(live_, target):
        if threading.current_thread().name == "A":
            paused.set()
            go.wait(5)
        real_point(live_, target)

    monkeypatch.setattr(publish, "_point", slow_point)
    stages = {n: _folder(tmp_path / f"s-{n}", n) for n in "ABC"}
    threads = {n: threading.Thread(target=publish.publish, args=(stages[n], live), name=n) for n in "ABC"}
    threads["A"].start()
    assert paused.wait(5)
    threads["B"].start()
    threads["C"].start()
    threads["B"].join(0.3)
    assert threads["B"].is_alive() and threads["C"].is_alive()        # waiting their turn
    go.set()
    for t in threads.values():
        t.join(5)
    assert live.resolve().is_dir() and (live / "model.safetensors").read_text() in ("B", "C")
    assert len(publish.versions(live)) == 2
