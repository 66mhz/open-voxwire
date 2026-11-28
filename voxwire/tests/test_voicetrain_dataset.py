"""Voice-training data: prompts, the held-out split, and how takes are kept.

The trainer only sees what these functions write, so the contract (ids, split,
16 kHz mono PCM16 clips, one manifest line per clip) is pinned here."""
import json

import numpy as np
import pytest
import soundfile as sf

from voicetrain import dataset as vd

SR = vd.SAMPLE_RATE


def _wav(path, seconds=2.0, amp=0.1, sr=SR, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    if channels == 2:
        x = np.stack([x, x], axis=1)
    sf.write(path, x, sr)
    return path


@pytest.fixture
def prof(tmp_path):
    return vd.Profile("me", root=tmp_path)


def test_builtin_prompts_are_unique_and_plentiful():
    prompts = vd.builtin_prompts()
    assert len(prompts) >= 200
    assert len({p.id for p in prompts}) == len(prompts), "duplicate sentence in prompts.txt"
    assert all(vd.PROMPT_ID.match(p.id) for p in prompts)
    assert not any(p.text.startswith("#") for p in prompts)


def test_ids_and_split_depend_only_on_the_text():
    a, b = vd.prompt_id("Stop the tests."), vd.prompt_id("  Stop the tests.  ")
    assert a == b and vd.split_for(a) == vd.split_for(b)
    assert vd.prompt_id("Stop the test.") != a


def test_about_one_in_ten_prompts_is_held_out():
    splits = [vd.split_for(p.id) for p in vd.builtin_prompts()]
    share = splits.count("test") / len(splits)
    assert 0.05 <= share <= 0.16, share


def test_word_prompts_put_each_word_in_two_sentences(prof):
    prof.dir.mkdir(parents=True)
    prof.words_path.write_text("Kubernetes\n# a comment\n\nkubernetes\nGrafana\n")
    assert prof.words() == ["Kubernetes", "Grafana"]
    words = [p for p in prof.prompts() if p.source == "words"]
    assert len(words) == 4
    assert sum("Kubernetes" in p.text for p in words) == 2


def test_a_take_is_stored_as_16k_mono_pcm16_with_a_manifest_line(prof, tmp_path):
    p = prof.next_prompt()
    entry = prof.add_clip(p, _wav(tmp_path / "take.wav"))
    assert entry["id"] == p.id and entry["text"] == p.text
    assert entry["split"] == vd.split_for(p.id)
    assert entry["duration"] == pytest.approx(2.0, abs=0.01)
    info = sf.info(prof.dir / entry["audio"])
    assert (info.samplerate, info.channels, info.subtype) == (SR, 1, "PCM_16")
    lines = prof.manifest_path.read_text().splitlines()
    assert [json.loads(line)["id"] for line in lines] == [p.id]
    assert {"id", "audio", "text", "split", "duration"} <= set(json.loads(lines[0]))


def test_recording_a_prompt_again_replaces_the_take(prof, tmp_path):
    p = prof.next_prompt()
    prof.add_clip(p, _wav(tmp_path / "a.wav", seconds=2.0))
    prof.add_clip(p, _wav(tmp_path / "b.wav", seconds=3.0))
    assert len(prof.entries()) == 1
    assert prof.entries()[p.id]["duration"] == pytest.approx(3.0, abs=0.01)


def test_next_prompt_moves_past_recorded_and_skipped(prof, tmp_path):
    first, second, third = prof.prompts()[:3]
    prof.add_clip(first, _wav(tmp_path / "a.wav"))
    assert prof.next_prompt() == second
    prof.skip(second.id)
    assert prof.next_prompt() == third
    prof.add_clip(second, _wav(tmp_path / "b.wav"))       # recording a skipped one un-skips it
    assert second.id not in prof.skipped()


def test_redo_removes_the_take_and_brings_the_prompt_back(prof, tmp_path):
    first = prof.next_prompt()
    entry = prof.add_clip(first, _wav(tmp_path / "a.wav"))
    assert prof.remove(first.id) is True
    assert not (prof.dir / entry["audio"]).exists()
    assert prof.next_prompt() == first
    assert prof.remove(first.id) is False


@pytest.mark.parametrize("kwargs,why", [
    ({"amp": 0.0}, "nothing was heard"),
    ({"seconds": 0.3}, "too short"),
    ({"seconds": 31}, "ran long"),
    ({"sr": 48000}, "Hz"),
    ({"channels": 2}, "more than one channel"),
])
def test_bad_takes_are_rejected_and_nothing_is_written(prof, tmp_path, kwargs, why):
    with pytest.raises(vd.ClipRejected, match=why):
        prof.add_clip(prof.next_prompt(), _wav(tmp_path / "bad.wav", **kwargs))
    assert prof.entries() == {}


def test_summary_counts_minutes_per_split(prof, tmp_path):
    prompts = prof.prompts()
    test_p = next(p for p in prompts if vd.split_for(p.id) == "test")
    train_p = next(p for p in prompts if vd.split_for(p.id) == "train")
    prof.add_clip(test_p, _wav(tmp_path / "a.wav", seconds=6.0))
    prof.add_clip(train_p, _wav(tmp_path / "b.wav", seconds=12.0))
    s = prof.summary()
    assert (s["recorded"], s["train_clips"], s["test_clips"]) == (2, 1, 1)
    assert s["test_minutes"] == pytest.approx(0.1, abs=0.01)
    assert s["train_minutes"] == pytest.approx(0.2, abs=0.01)
    assert s["ready"] is False and s["goal_minutes"] == vd.GOAL_MINUTES
    assert s["last"]["id"] == train_p.id


@pytest.mark.parametrize("name", ["", "../x", "a/b", "x" * 41, ".hidden"])
def test_profile_names_cannot_escape_the_data_dir(name, tmp_path):
    with pytest.raises(ValueError):
        vd.Profile(name, root=tmp_path)


# ── corrections: a dictation you fixed becomes a clip ───────────────────────
def test_a_correction_is_a_train_clip_with_your_text_and_what_was_heard(prof, tmp_path):
    e = prof.add_correction(_wav(tmp_path / "d.wav", seconds=3.0), "  Schedule a call  with the team. ",
                            heard="Spanish applause with the team.")
    assert e["id"].startswith("c") and e["source"] == vd.CORRECTION and e["split"] == "train"
    assert e["text"] == "Schedule a call with the team." and e["heard"] == "Spanish applause with the team."
    info = sf.info(prof.dir / e["audio"])
    assert (info.samplerate, info.channels, info.subtype) == (SR, 1, "PCM_16")
    assert json.loads(prof.manifest_path.read_text().splitlines()[0])["id"] == e["id"]


def test_fixing_the_same_dictation_twice_keeps_one_clip(prof, tmp_path):
    wav = _wav(tmp_path / "d.wav", seconds=3.0)
    first = prof.add_correction(wav, "check it device")
    second = prof.add_correction(wav, "check it twice")
    assert first["id"] == second["id"] and len(prof.entries()) == 1
    assert prof.entries()[first["id"]]["text"] == "check it twice"


@pytest.mark.parametrize("text, kwargs, why", [
    ("   ", {}, "type what you said"),
    ("x" * (vd.MAX_TEXT_CHARS + 1), {}, "longer than one dictation"),
    ("a real sentence", {"amp": 0.0}, "nothing was heard"),
    ("a real sentence", {"seconds": 0.2}, "too short"),
])
def test_a_bad_correction_is_refused_and_nothing_is_written(prof, tmp_path, text, kwargs, why):
    with pytest.raises(vd.ClipRejected, match=why):
        prof.add_correction(_wav(tmp_path / "d.wav", **kwargs), text)
    assert prof.entries() == {}


def test_corrections_add_minutes_but_do_not_count_as_prompts_read(prof, tmp_path):
    prof.add_clip(prof.next_prompt(), _wav(tmp_path / "a.wav", seconds=6.0))
    upcoming = prof.next_prompt()
    prof.add_correction(_wav(tmp_path / "b.wav", seconds=6.0, amp=0.2), "Move the meeting to Monday.")
    s = prof.summary()
    assert (s["recorded"], s["corrections"], s["clips"]) == (1, 1, 2)
    assert s["minutes"] == pytest.approx(0.2, abs=0.01)
    assert s["next"]["id"] == upcoming.id and vd.PROMPT_ID.match(s["last"]["id"])


# ── your words ──────────────────────────────────────────────────────────────
def test_set_words_cleans_and_adds_sentences_to_read(prof):
    before = len(prof.prompts())
    kept = prof.set_words(["Voxwire", "  voxwire ", "", "# a comment", "Parakeet  TDT", "x" * 99])
    assert kept == ["Voxwire", "Parakeet TDT"] == prof.words()
    assert prof.words_path.read_text() == "Voxwire\nParakeet TDT\n"
    assert len(prof.prompts()) == before + 4
    assert prof.set_words([]) == [] and len(prof.prompts()) == before


def test_words_are_capped(prof):
    assert len(prof.set_words([f"term{i}" for i in range(vd.MAX_WORDS + 50)])) == vd.MAX_WORDS


def test_a_new_take_gets_a_new_file_and_the_old_one_goes_only_after(prof, tmp_path):
    p = prof.next_prompt()
    first = prof.add_clip(p, _wav(tmp_path / "a.wav", seconds=2.0))
    second = prof.add_clip(p, _wav(tmp_path / "b.wav", seconds=3.0))
    assert first["audio"] != second["audio"] and second["audio"].startswith(f"clips/{p.id}-")
    assert not (prof.dir / first["audio"]).exists() and (prof.dir / second["audio"]).exists()


def test_a_take_that_fails_to_save_leaves_the_previous_one_whole(prof, tmp_path, monkeypatch):
    p = prof.next_prompt()
    first = prof.add_clip(p, _wav(tmp_path / "a.wav", seconds=2.0))
    before = (prof.dir / first["audio"]).read_bytes()

    def full_disk(*a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(prof, "_write_manifest", full_disk)
    with pytest.raises(OSError, match="No space"):
        prof.add_clip(p, _wav(tmp_path / "b.wav", seconds=3.0))
    assert prof.entries()[p.id]["audio"] == first["audio"]
    assert (prof.dir / first["audio"]).read_bytes() == before
    assert sorted(f.name for f in prof.clips_dir.iterdir()) == [first["audio"].split("/")[1]]
