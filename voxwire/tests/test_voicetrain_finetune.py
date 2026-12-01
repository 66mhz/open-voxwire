"""Voice training: the trainer's checks, scorer and run plan (voicetrain/finetune.py).

The training itself needs NeMo and a GPU and isn't run here. What is pinned:
that a profile the recorder writes loads, that a broken or too-small one fails
with a message saying why, that base and tuned models are scored by one rule
(the same as the fusion eval's), and the CLI defaults the docs promise. The
CPU fallback TDT loss is checked against brute force when torch is installed.
"""
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stt.models import TRAIN_BASES
from voicetrain import dataset as vd
from voicetrain import finetune as ft
from voicetrain import nemo_to_mlx as n2m

SR = ft.SAMPLE_RATE


def _wav(path: Path, seconds=1.0, sr=SR, channels=1) -> None:
    t = np.arange(int(seconds * sr)) / sr
    x = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(path, np.stack([x] * channels, axis=1) if channels > 1 else x, sr, subtype="PCM_16")


def _profile(root: Path, n_train=24, n_test=4, extra=None) -> Path:
    """A profile in the recorder's exact format: ids and splits from voicetrain.dataset."""
    (root / "clips").mkdir(parents=True, exist_ok=True)
    want = {"train": n_train, "test": n_test}
    lines = []
    for p in vd.builtin_prompts():
        split = vd.split_for(p.id)
        if want[split] == 0:
            continue
        want[split] -= 1
        _wav(root / "clips" / f"{p.id}.wav")
        lines.append({"id": p.id, "audio": f"clips/{p.id}.wav", "text": p.text, "split": split,
                      "duration": 1.0, "source": "built-in", "recorded_at": 1.0, **(extra or {})})
        if not any(want.values()):
            break
    (root / ft.MANIFEST).write_text("".join(json.dumps(e) + "\n" for e in lines))
    return root


def _rewrite(root: Path, fn) -> None:
    path = root / ft.MANIFEST
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    fn(entries)
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))


# ── manifest ────────────────────────────────────────────────────────────────
def test_loads_a_profile_the_recorder_writes(tmp_path):
    root = _profile(tmp_path / "me", extra={"some_future_key": [1, 2]})
    clips = ft.load_manifest(root)
    train, test = ft.split_clips(clips)
    assert (len(train), len(test)) == (24, 4)
    assert all(c.audio.is_absolute() and c.audio.is_file() for c in clips)
    assert all(vd.PROMPT_ID.match(c.id) and vd.split_for(c.id) == c.split for c in clips)
    assert ft.check_enough(train, test)  # 24 s of speech: runs, with a warning


def test_missing_manifest_says_record_first(tmp_path):
    with pytest.raises(ft.TrainingDataError, match="no manifest"):
        ft.load_manifest(tmp_path)


@pytest.mark.parametrize("mutate, message", [
    (lambda es: es.__setitem__(1, "not json {"), r"line 2: not valid JSON"),
    (lambda es: es[0].pop("text"), r"line 1: missing text"),
    (lambda es: es[0].update(split="dev"), r"split must be 'train' or 'test'"),
    (lambda es: es[0].update(text="  "), r"empty text"),
    (lambda es: es[0].update(duration="long"), r"duration is not a number"),
    (lambda es: es[0].update(duration=0), r"duration must be positive"),
    (lambda es: es[1].update(id=es[0]["id"]), r"line 2: duplicate id"),
    (lambda es: es[0].update(audio="../../elsewhere.wav"), r"leaves the profile folder"),
    (lambda es: es[0].update(audio="/etc/hosts"), r"leaves the profile folder"),
    (lambda es: es[0].update(audio="clips/gone.wav"), r"1 clip file\(s\) .* missing: clips/gone.wav"),
])
def test_a_broken_manifest_fails_with_the_reason(tmp_path, mutate, message):
    root = _profile(tmp_path / "me")
    path = root / ft.MANIFEST
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(entries)
    path.write_text("".join((e if isinstance(e, str) else json.dumps(e)) + "\n" for e in entries))
    with pytest.raises(ft.TrainingDataError, match=message):
        ft.load_manifest(root)


@pytest.mark.parametrize("sr, channels", [(44100, 1), (SR, 2)])
def test_clips_must_be_16k_mono(tmp_path, sr, channels):
    root = _profile(tmp_path / "me")
    first = json.loads((root / ft.MANIFEST).read_text().splitlines()[0])
    _wav(root / first["audio"], sr=sr, channels=channels)
    with pytest.raises(ft.TrainingDataError, match="16000 Hz mono"):
        ft.load_manifest(root)
    assert ft.load_manifest(root, check_audio=False)


def test_blank_lines_are_ignored(tmp_path):
    root = _profile(tmp_path / "me")
    path = root / ft.MANIFEST
    path.write_text("\n" + path.read_text().replace("\n", "\n\n"))
    assert len(ft.load_manifest(root)) == 28


# ── enough data ─────────────────────────────────────────────────────────────
def _clips(n, split, seconds=5.0):
    return [ft.Clip(f"p{i:010x}", Path(f"/x/{i}.wav"), "Hi there.", split, seconds) for i in range(n)]


def test_too_little_data_is_refused_with_the_minimums():
    with pytest.raises(ft.TrainingDataError, match=f"need at least {ft.MIN_TRAIN_CLIPS} / {ft.MIN_TEST_CLIPS}"):
        ft.check_enough(_clips(ft.MIN_TRAIN_CLIPS - 1, "train"), _clips(5, "test"))
    with pytest.raises(ft.TrainingDataError, match="too little data"):
        ft.check_enough(_clips(200, "train"), _clips(ft.MIN_TEST_CLIPS - 1, "test"))


def test_short_but_usable_data_warns_and_a_real_profile_does_not():
    assert ft.check_enough(_clips(30, "train"), _clips(3, "test"))          # 2.5 min
    assert ft.check_enough(_clips(300, "train"), _clips(30, "test")) == []  # 25 min


def test_long_train_clips_are_skipped_but_long_test_clips_are_scored():
    long = ft.MAX_TRAIN_SECONDS + 1
    clips = _clips(2, "train") + _clips(1, "train", long) + _clips(1, "test", long)
    train, test = ft.split_clips(clips)
    assert len(train) == 2 and len(test) == 1


# ── scoring ─────────────────────────────────────────────────────────────────
def test_wer_ignores_case_and_punctuation():
    wer, edits, n = ft.corpus_wer(["Stash the changes, then push."], ["stash the changes then push"])
    assert (wer, edits, n) == (0.0, 0, 5)


def test_wer_is_corpus_level_edits_over_reference_words():
    refs = ["Stop the tests.", "Show me the first failure now."]
    hyps = ["top the test", "Show me the first failure now."]
    # 2 substitutions in 3 words + 0 in 6 words -> 2 / 9, not the mean of 2/3 and 0
    assert ft.corpus_wer(refs, hyps)[:2] == (pytest.approx(2 / 9), 2)
    assert ft.edit_distance("a b c".split(), "a c d e".split()) == 3


def test_wer_rule_matches_the_fusion_eval():
    spec = importlib.util.spec_from_file_location(
        "fusion_eval", Path(__file__).resolve().parents[2] / "scripts" / "fusion_eval.py")
    fe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fe)
    # The trainer's rule is the fusion eval's, with numbers spelled out first, so a
    # model that types "3:30" scores the same as one that writes "three thirty".
    samples = ["Don't stop—it's fine.", "Fifty-five fast foxes / at 3:30!", "Café ’quoted’ text",
               "  spaced   out  ", "UPPER lower", "e-mail the C.E.O. at 9 a.m."]
    for s in samples:
        assert ft.words(s) == fe.words(ft.spell_numbers(s)), s
    assert ft.words("at 3:30") == ft.words("at three thirty") == ["at", "three", "thirty"]
    assert ft.words("It costs $75.60.") == ft.words("It costs seventy-five dollars and sixty cents.")
    assert ft.words("Room 406, March 21") == ft.words("Room four hundred and six, March twenty-first")
    assert ft.words("bread and butter") == ["bread", "and", "butter"]
    assert ft.edit_distance(["a", "b"], ["b"]) == fe.edit_distance(["a", "b"], ["b"])


def test_training_text_keeps_case_and_punctuation_but_makes_it_ascii():
    assert ft.training_text("It’s “fine” — really.") == 'It\'s "fine" - really.'
    assert ft.training_text("Stop the tests.") == "Stop the tests."


def test_nemo_manifest_has_absolute_paths_and_the_cased_text(tmp_path):
    clips = ft.load_manifest(_profile(tmp_path / "me"))
    rows = [json.loads(line) for line in
            ft.write_nemo_manifest(clips, tmp_path / "m.json").read_text().splitlines()]
    assert len(rows) == len(clips)
    assert set(rows[0]) == {"audio_filepath", "duration", "text"}
    assert all(Path(r["audio_filepath"]).is_absolute() for r in rows)
    assert rows[0]["text"] == clips[0].text


# ── run plan + CLI ──────────────────────────────────────────────────────────
def test_auto_steps_is_about_ten_epochs_within_bounds():
    assert ft.auto_steps(300, 4, 4) == math.ceil(300 / 16) * ft.DEFAULT_EPOCHS  # 190
    assert ft.auto_steps(20, 4, 4) == ft.MIN_STEPS
    assert ft.auto_steps(50_000, 4, 4) == ft.MAX_STEPS


def test_lora_runs_at_least_180_steps_on_a_small_profile():
    lora = dict(min_steps=ft.LORA_MIN_STEPS)
    assert ft.LORA_MIN_STEPS == 180 and ft.LORA_LR == 3e-4
    assert ft.auto_steps(48, 4, 4, **lora) == 180            # 5 minutes: the floor
    assert ft.auto_steps(240, 4, 4, **lora) == 180           # 20 minutes: 150 by epochs, still the floor
    assert ft.auto_steps(480, 4, 4, **lora) == 300           # then about ten passes
    assert ft.auto_steps(50_000, 4, 4, **lora) == ft.MAX_STEPS


def test_static_memory_estimate_for_the_default_fits_a_12gb_card():
    # Parakeet TDT 0.6B: 618M parameters; the default trains the upper 12 of 24
    # encoder layers (~302M). Measured counts from the real model.
    assert ft.estimate_static_gb(617_900_000, 302_400_000) == pytest.approx(6.1, abs=0.05)
    assert ft.estimate_static_gb(617_900_000, 302_400_000) + 3 < 11


def test_base_resolves_through_the_registry_or_a_local_file(tmp_path):
    assert ft.resolve_base("parakeet-v2") == (TRAIN_BASES["parakeet-v2"], False)
    nemo = tmp_path / "mine.nemo"
    nemo.write_bytes(b"")
    assert ft.resolve_base(str(nemo)) == (str(nemo.resolve()), True)
    with pytest.raises(ft.TrainingDataError, match="not a known base"):
        ft.resolve_base("whisper-tiny")


# ── cross-check: folds and the before/after verdict ─────────────────────────
def _said(texts, seconds=5.0):
    return [ft.Clip(f"p{i:010x}", Path(f"/x/{i}.wav"), t, "train", seconds) for i, t in enumerate(texts)]


def test_folds_are_even_and_do_not_depend_on_recording_order():
    clips = _said([f"Sentence number {i} goes here." for i in range(53)])
    folds = ft.fold_assignments(clips, 5)
    sizes = sorted(list(folds.values()).count(k) for k in range(5))
    assert sizes == [10, 10, 11, 11, 11]
    shuffled = ft.fold_assignments(list(reversed(clips)), 5)
    assert shuffled == folds


def test_two_takes_of_one_sentence_share_a_fold():
    texts = [f"Unique line {i}." for i in range(20)] + ["Open the settings file.", "open the settings file"]
    clips = _said(texts)
    folds = ft.fold_assignments(clips, 5)
    assert folds[clips[-1].id] == folds[clips[-2].id]      # never trained on and scored at once


def test_a_cross_check_needs_enough_clips_in_every_training_run():
    assert ft.check_enough_folds(_said([f"Line {i}." for i in range(25)]), 5)      # 20 train: runs, warns (2 min)
    assert ft.check_enough_folds(_said([f"Line {i}." for i in range(300)]), 5) == []
    with pytest.raises(ft.TrainingDataError, match="5-fold cross-check needs at least 25"):
        ft.check_enough_folds(_said([f"Line {i}." for i in range(24)]), 5)
    with pytest.raises(ft.TrainingDataError, match="at least 2"):
        ft.check_enough_folds(_said([f"Line {i}." for i in range(40)]), 1)


def test_long_clips_are_scored_but_do_not_count_as_training_data():
    clips = _said([f"Line {i}." for i in range(20)]) + _said([f"Long {i}." for i in range(20)],
                                                           seconds=ft.MAX_TRAIN_SECONDS + 1)
    with pytest.raises(ft.TrainingDataError, match="too little data"):
        ft.check_enough_folds(clips, 5)


def test_clip_errors_counts_edits_and_reference_words_per_clip():
    assert ft.clip_errors(["Stop the tests.", "Run it again at 3:30."],
                          ["stop the test", "Run it again at three thirty"]) == [(1, 3), (0, 6)]
    with pytest.raises(ValueError):
        ft.clip_errors(["a"], [])


def test_a_gain_on_most_clips_is_called_better_and_reports_its_interval():
    base = [(2, 10)] * 40
    tuned = [(1, 10)] * 30 + [(2, 10)] * 10
    c = ft.compare(base, tuned)
    assert (c["base_word_errors"], c["tuned_word_errors"], c["words"]) == (80, 50, 400)
    assert c["base_wer"] == 0.2 and c["tuned_wer"] == 0.125 and c["change_points"] == -7.5
    lo, hi = c["change_ci95_points"]
    assert lo < -7.5 < hi < 0 and c["verdict"] == "better"
    assert (c["clips"], c["clips_better"], c["clips_worse"]) == (40, 30, 0)


def test_a_gain_carried_by_one_clip_is_unclear_not_better():
    base = [(1, 10)] * 19 + [(6, 10)]
    tuned = [(1, 10)] * 19 + [(0, 10)]          # six fewer errors, all in one sentence
    c = ft.compare(base, tuned)
    assert c["tuned_wer"] < c["base_wer"] and c["verdict"] == "unclear"
    assert c["change_ci95_points"][1] == 0


def test_more_errors_on_most_clips_is_worse_and_the_same_is_unclear():
    base = [(1, 10)] * 30
    assert ft.compare(base, [(2, 10)] * 25 + [(1, 10)] * 5)["verdict"] == "worse"
    same = ft.compare(base, base)
    assert same["verdict"] == "unclear" and same["change_points"] == 0


def test_compare_is_repeatable_and_refuses_mismatched_clips():
    base = [(i % 3, 9) for i in range(30)]
    tuned = [((i + 1) % 3, 9) for i in range(30)]
    assert ft.compare(base, tuned) == ft.compare(base, tuned)
    with pytest.raises(ValueError):
        ft.compare(base, tuned[:-1])
    with pytest.raises(ValueError):
        ft.compare([], [])


def test_rate_interval_brackets_the_rate_and_narrows_with_more_clips():
    few = [(i % 4, 10) for i in range(12)]
    many = few * 20
    lo, hi = ft.rate_interval(few)
    assert lo < 0.15 < hi
    lo2, hi2 = ft.rate_interval(many)
    assert lo < lo2 < 0.15 < hi2 < hi


def test_cli_cross_checks_by_default_and_can_fall_back_to_the_single_split():
    assert ft.parse_args(["p"]).folds == ft.DEFAULT_FOLDS == 5
    assert not ft.parse_args(["p"]).cv_only
    assert ft.parse_args(["p", "--folds", "0"]).folds == 0
    assert ft.parse_args(["p", "--cv-only", "--folds", "4"]).cv_only


def test_cli_defaults_are_the_documented_conservative_ones():
    a = ft.parse_args(["/data/me"])
    assert a.profile_dir == Path("/data/me") and a.base == ft.DEFAULT_BASE
    assert (a.method, a.lora_rank, a.lr, a.batch_size, a.accumulate) == ("lora", 16, 3e-4, 4, 4)
    assert a.steps is None and a.device == "cuda" and a.precision == "auto"
    assert a.name == "personal" and not a.train_decoder
    full = ft.parse_args(["/data/me", "--method", "full"])
    assert (full.lr, full.freeze_layers) == (3e-5, 12)            # full keeps its gentler rate
    assert ft.parse_args(["p", "--method", "lora", "--lr", "2e-4"]).lr == 2e-4


def test_cli_overrides():
    a = ft.parse_args(["p", "--method", "full", "--steps", "5", "--lr", "1e-5", "--batch-size", "2",
                       "--accumulate", "8", "--device", "cpu", "--freeze-layers", "0", "--train-decoder",
                       "--name", "v2-me"])
    assert (a.steps, a.lr, a.batch_size, a.accumulate) == (5, 1e-5, 2, 8)
    assert (a.device, a.freeze_layers, a.train_decoder, a.name) == ("cpu", 0, True, "v2-me")


@pytest.mark.parametrize("bad", [["--lora-rank", "0"], ["--steps", "0"], ["--lr", "0"], ["--batch-size", "0"],
                                 ["--method", "full", "--freeze-layers", "-1"], ["--device", "mps"],
                                 ["--name", "../x"], ["--train-decoder"], ["--freeze-layers", "8"],
                                 ["--folds", "1"], ["--folds", "-2"], ["--cv-only", "--folds", "0"]])
def test_cli_rejects_bad_values(bad, capsys):
    with pytest.raises(SystemExit):
        ft.parse_args(["p", *bad])


def test_main_fails_clearly_without_torch_on_an_empty_profile(tmp_path, capsys):
    assert ft.main([str(tmp_path), "--device", "cpu"]) == 2
    assert "no manifest" in capsys.readouterr().err


# ── CPU TDT loss (needs torch; runs on the training machine) ────────────────
def _brute_force_tdt(lp, dp, y, T, blank, durations):
    """log P(y) by enumerating every path. Each emission, at a frame t < T, is a
    token or a blank plus a duration; a blank must advance (duration > 0); a
    path is complete when, all tokens emitted, a blank lands exactly on T."""
    import torch

    U, total = len(y), []

    def walk(t, u, acc):
        for n, d in enumerate(durations):
            if d > 0 and t + d <= T:
                step = acc + lp[t, u, blank] + dp[t, u, n]
                if t + d == T:
                    if u == U:
                        total.append(step)
                else:
                    walk(t + d, u, step)
            if u < U and t + d < T:
                walk(t + d, u + 1, acc + lp[t, u, y[u]] + dp[t, u, n])

    walk(0, 0, torch.tensor(0.0))
    return torch.logsumexp(torch.stack(total), 0)


def test_cpu_tdt_loss_matches_path_enumeration():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    durations, V, T, U = [0, 1, 2], 3, 4, 2
    label_logits = torch.randn(2, T, U + 1, V + 1)
    duration_logits = torch.randn(2, T, U + 1, len(durations))
    labels = torch.tensor([[0, 2], [1, 0]])
    act_lens, label_lens = torch.tensor([T, T - 1]), torch.tensor([U, 1])
    nll = ft.tdt_nll(label_logits, duration_logits, labels, act_lens, label_lens, V, durations)
    lp, dp = torch.log_softmax(label_logits, -1), torch.log_softmax(duration_logits, -1)
    for b, (t_b, u_b) in enumerate(zip(act_lens.tolist(), label_lens.tolist())):
        ref = _brute_force_tdt(lp[b], dp[b], labels[b, :u_b].tolist(), t_b, V, durations)
        assert nll[b].item() == pytest.approx(-ref.item(), abs=1e-4)


def test_fast_tdt_loss_matches_the_reference_and_path_enumeration():
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    durations = [0, 1, 2, 3, 4]
    for T, U in ((4, 2), (9, 5), (13, 7)):
        V = 6
        ll = torch.randn(3, T, U + 1, V + 1, dtype=torch.float64, requires_grad=True)
        dl = torch.randn(3, T, U + 1, len(durations), dtype=torch.float64, requires_grad=True)
        labels = torch.randint(0, V, (3, U))
        act_lens, label_lens = torch.tensor([T, T - 1, T - 2]), torch.tensor([U, U - 1, 0])
        slow = ft.tdt_nll(ll, dl, labels, act_lens, label_lens, V, durations, 0.02)
        g_slow = torch.autograd.grad(slow.sum(), (ll, dl))
        fast = ft.tdt_nll_fast(ll, dl, labels, act_lens, label_lens, V, durations, 0.02)
        g_fast = torch.autograd.grad(fast.sum(), (ll, dl))
        assert torch.allclose(slow, fast, atol=1e-4)
        assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(g_slow, g_fast))
        assert all(torch.isfinite(g).all() for g in g_fast)
    # and against brute force on a lattice small enough to enumerate
    durations, V, T, U = [0, 1, 2], 3, 4, 2
    ll, dl = torch.randn(2, T, U + 1, V + 1), torch.randn(2, T, U + 1, len(durations))
    labels, act_lens, label_lens = torch.tensor([[0, 2], [1, 0]]), torch.tensor([T, T - 1]), torch.tensor([U, 1])
    nll = ft.tdt_nll_fast(ll, dl, labels, act_lens, label_lens, V, durations)
    lp, dp = torch.log_softmax(ll, -1), torch.log_softmax(dl, -1)
    for b, (t_b, u_b) in enumerate(zip(act_lens.tolist(), label_lens.tolist())):
        ref = _brute_force_tdt(lp[b], dp[b], labels[b, :u_b].tolist(), t_b, V, durations)
        assert nll[b].item() == pytest.approx(-ref.item(), abs=1e-4)


def test_a_month_date_scores_the_same_in_any_case_and_lands_in_one_fold():
    assert ft.words("march 21") == ft.words("March 21") == ft.words("MARCH 21") == ["march", "twenty", "first"]
    a = ft.Clip("a", Path("a.wav"), "Ship it by March 21.", "train", 2.0)
    b = ft.Clip("b", Path("b.wav"), "ship it by march 21", "train", 2.0)
    assert ft.fold_assignments([a, b], 5)["a"] == ft.fold_assignments([a, b], 5)["b"]


# ── saving: each run's own checkpoint, promotion takes turns ────────────────
class _Saves:
    """A stand-in model whose checkpoint is just its own label."""
    def __init__(self, label):
        self.label = label

    def save_to(self, path):
        Path(path).write_text(self.label)


def test_a_run_converts_its_own_checkpoint_and_then_installs_it(tmp_path, monkeypatch):
    seen = []

    def convert(nemo_path, out_dir, extra=None):
        seen.append((Path(nemo_path).name, Path(nemo_path).read_text(), json.loads(extra[ft.REPORT])))
        return {"out_dir": str(out_dir), "tensors": 1}

    monkeypatch.setattr(n2m, "convert", convert)
    monkeypatch.setattr(ft.publish, "link", lambda path, target: None)
    ft.save_and_publish(_Saves("run A"), tmp_path, "parakeet-v2-voice", {"run": "A"})
    (_, weights, report), = seen
    assert (weights, report) == ("run A", {"run": "A"})                 # this run's weights, this run's scores
    model_dir = tmp_path / ft.MODEL_DIR
    assert (model_dir / "parakeet-v2-voice.nemo").read_text() == "run A"
    assert not list(model_dir.glob("*.tmp"))


def test_a_failed_conversion_leaves_the_installed_checkpoint_alone(tmp_path, monkeypatch):
    model_dir = tmp_path / ft.MODEL_DIR
    model_dir.mkdir()
    (model_dir / "v.nemo").write_text("installed")

    def broken(*a, **k):
        raise ValueError("bad tensor")

    monkeypatch.setattr(n2m, "convert", broken)
    with pytest.raises(ValueError):
        ft.save_and_publish(_Saves("new"), tmp_path, "v", {})
    assert (model_dir / "v.nemo").read_text() == "installed"
    assert not [p for p in model_dir.glob(".v.nemo.*") if p.suffix in (".tmp", ".prev")]


def test_two_runs_at_once_take_turns_and_end_with_one_runs_set(tmp_path, monkeypatch):
    import threading

    inside, most, mlx = [0], [0], {}
    guard = threading.Lock()

    def convert(nemo_path, out_dir, extra=None):
        with guard:
            inside[0] += 1
            most[0] = max(most[0], inside[0])
        weights = Path(nemo_path).read_text()
        time.sleep(0.2)                               # long enough for the other run to arrive
        assert json.loads(extra[ft.REPORT])["run"] == weights   # this run's weights, this run's report
        mlx["weights"] = weights
        with guard:
            inside[0] -= 1
        return {"out_dir": str(out_dir), "tensors": 1}

    monkeypatch.setattr(n2m, "convert", convert)
    monkeypatch.setattr(ft.publish, "link", lambda path, target: None)
    errors = []

    def run(label):
        try:
            ft.save_and_publish(_Saves(label), tmp_path, "v", {"run": label})
        except BaseException as exc:                  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(x,)) for x in ("A", "B")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and most[0] == 1
    assert (tmp_path / ft.MODEL_DIR / "v.nemo").read_text() == mlx["weights"]


def _installed(tmp_path, legacy=False):
    """A profile with a model in use: a checkpoint, a Mac model and its report."""
    model_dir = tmp_path / ft.MODEL_DIR
    model_dir.mkdir()
    (model_dir / "v.nemo").write_text("installed")
    if legacy:                                    # from before versions: a plain folder
        (tmp_path / ft.MLX_DIR).mkdir()
        (tmp_path / ft.MLX_DIR / "model.safetensors").write_text("installed")
        (tmp_path / ft.REPORT).write_text('{"run": "installed"}')
    else:
        stage = tmp_path / "stage"
        stage.mkdir()
        (stage / "model.safetensors").write_text("installed")
        (stage / ft.REPORT).write_text('{"run": "installed"}')
        ft.publish.publish(stage, tmp_path / ft.MLX_DIR)
        ft.publish.link(tmp_path / ft.REPORT, f"{ft.MLX_DIR}/{ft.REPORT}")
    return model_dir


def _publishing_convert(nemo_path, out_dir, extra=None):
    """Stands in for nemo_to_mlx.convert: publishes the checkpoint's 'weights'
    with the report inside, the way write_mlx_dir does."""
    stage = Path(out_dir).parent / f".stage-{time.time_ns()}"
    stage.mkdir()
    (stage / "model.safetensors").write_text(Path(nemo_path).read_text())
    for name, text in (extra or {}).items():
        (stage / name).write_text(text)
    ft.publish.publish(stage, Path(out_dir))
    return {"out_dir": str(out_dir), "tensors": 1}


def _as_was(tmp_path, model_dir):
    assert (model_dir / "v.nemo").read_text() == "installed"
    assert (tmp_path / ft.MLX_DIR / "model.safetensors").read_text() == "installed"
    assert json.loads((tmp_path / ft.REPORT).read_text()) == {"run": "installed"}
    assert not [p for p in model_dir.glob(".v.nemo.*") if p.suffix in (".tmp", ".prev")]


@pytest.mark.parametrize("legacy", [False, True])
def test_a_new_run_replaces_the_checkpoint_the_model_and_its_scores_together(tmp_path, monkeypatch, legacy):
    model_dir = _installed(tmp_path, legacy)
    monkeypatch.setattr(n2m, "convert", _publishing_convert)
    ft.save_and_publish(_Saves("new"), tmp_path, "v", {"run": "new"})
    assert (model_dir / "v.nemo").read_text() == "new"
    assert (tmp_path / ft.MLX_DIR / "model.safetensors").read_text() == "new"
    assert (tmp_path / ft.REPORT).is_symlink()
    assert json.loads((tmp_path / ft.REPORT).read_text()) == {"run": "new"}
    assert not [p for p in model_dir.glob(".v.nemo.*") if p.suffix in (".tmp", ".prev")]


@pytest.mark.parametrize("fail_at", ["checkpoint", "report link", "switch"])
@pytest.mark.parametrize("legacy", [False, True])
def test_a_failure_at_any_step_leaves_everything_as_it_was(tmp_path, monkeypatch, fail_at, legacy):
    model_dir = _installed(tmp_path, legacy)
    monkeypatch.setattr(n2m, "convert", _publishing_convert)

    def broken(*a, **k):
        raise OSError("No space left on device")

    if fail_at == "checkpoint":
        real_replace = os.replace

        def replace(src, dst):
            if str(src).endswith(".tmp") and Path(dst).name == "v.nemo":
                broken()
            return real_replace(src, dst)

        monkeypatch.setattr(ft.os, "replace", replace)
    elif fail_at == "report link":
        monkeypatch.setattr(ft.publish, "link", broken)
    else:
        monkeypatch.setattr(ft.publish, "publish", broken)
    with pytest.raises(OSError, match="No space left"):
        ft.save_and_publish(_Saves("new"), tmp_path, "v", {"run": "new"})
    _as_was(tmp_path, model_dir)
