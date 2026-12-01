"""Whisper voice training (voicetrain/whisper_train.py) and its converter to the
Mac's format (voicetrain/hf_whisper_to_mlx.py).

The pure parts run everywhere. The parts that need torch + transformers (and,
for the round trip, mlx-whisper) build a tiny random Whisper instead of
downloading one, so they stay fast and offline."""
import json

import numpy as np
import pytest

from voicetrain import finetune as ft
from voicetrain import hf_whisper_to_mlx as conv
from voicetrain import whisper_train as wt

SPECIAL = {"sot": 50258, "en": 50259, "transcribe": 50360, "notimestamps": 50364, "eot": 50257}


# ── labels, schedule, batches (pure) ────────────────────────────────────────
def test_labels_with_and_without_timestamps():
    text = [10, 11, 12]
    begin = SPECIAL["notimestamps"] + 1
    assert wt.label_ids(text, SPECIAL, 2.345, timestamps=False) == \
        [SPECIAL["en"], SPECIAL["transcribe"], SPECIAL["notimestamps"], 10, 11, 12, SPECIAL["eot"]]
    assert wt.label_ids(text, SPECIAL, 2.345, timestamps=True) == \
        [SPECIAL["en"], SPECIAL["transcribe"], begin, 10, 11, 12, begin + 117, SPECIAL["eot"]]


def test_timestamps_are_whisper_steps_of_20_ms_and_stay_in_the_window():
    assert wt.timestamp_token(0.0, 100) == 100
    assert wt.timestamp_token(1.0, 100) == 150
    assert wt.timestamp_token(-1, 100) == 100 and wt.timestamp_token(99, 100) == 100 + 1500


def test_the_rate_ramps_up_then_falls_to_a_twentieth():
    f = [wt.lr_factor(s, 100) for s in range(100)]
    assert f[0] == pytest.approx(0.1) and f[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[9:], f[10:]))
    assert f[-1] == pytest.approx(1 / 20, abs=0.01)


def test_every_clip_is_seen_equally_often_and_the_plan_is_repeatable():
    plan = wt.plan_batches(10, steps=5, batch=4, accumulate=2, seed=3)
    assert len(plan) == 5 and all(len(step) == 2 and all(len(mb) == 4 for mb in step) for step in plan)
    seen = [i for step in plan for mb in step for i in mb]
    assert len(seen) == 40 and all(seen.count(i) == 4 for i in range(10))
    assert plan == wt.plan_batches(10, steps=5, batch=4, accumulate=2, seed=3)
    assert wt.plan_batches(3, steps=1, batch=8, accumulate=1, seed=0)[0][0] != []   # a batch never exceeds the clips


# ── the trainer's options ───────────────────────────────────────────────────
def test_a_whisper_base_gets_its_own_defaults_and_parakeet_keeps_its_own(tmp_path):
    w = ft.parse_args([str(tmp_path), "--base", "whisper-large-v3"])
    assert (w.batch_size, w.accumulate, w.lr, w.lora_decoder, w.grad_checkpoint) == \
        (wt.BATCH, wt.ACCUMULATE, wt.LORA_LR, False, True)
    p = ft.parse_args([str(tmp_path)])
    assert (p.batch_size, p.accumulate, p.lr) == (ft.DEFAULT_BATCH, ft.DEFAULT_ACCUMULATE, ft.LORA_LR)
    assert ft.is_whisper("whisper-large-v3") and not ft.is_whisper("parakeet-v2")
    with pytest.raises(SystemExit):
        ft.parse_args([str(tmp_path), "--base", "whisper-large-v3", "--method", "full"])


def test_a_whisper_base_is_trained_by_the_whisper_trainer(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(wt, "train", lambda args: seen.append(args.base) or {"verdict": "better"})
    assert ft.train(ft.parse_args([str(tmp_path), "--base", "whisper-large-v3"])) == {"verdict": "better"}
    assert seen == ["whisper-large-v3"]


# ── names: Hugging Face -> mlx-whisper (pure) ───────────────────────────────
@pytest.mark.parametrize("hf, mlx", [
    ("model.encoder.conv1.weight", "encoder.conv1.weight"),
    ("model.encoder.layer_norm.bias", "encoder.ln_post.bias"),
    ("model.encoder.layers.3.self_attn.q_proj.weight", "encoder.blocks.3.attn.query.weight"),
    ("model.encoder.layers.0.fc2.bias", "encoder.blocks.0.mlp2.bias"),
    ("model.decoder.layers.1.encoder_attn.k_proj.weight", "decoder.blocks.1.cross_attn.key.weight"),
    ("model.decoder.layers.1.encoder_attn_layer_norm.weight", "decoder.blocks.1.cross_attn_ln.weight"),
    ("model.decoder.layers.0.final_layer_norm.weight", "decoder.blocks.0.mlp_ln.weight"),
    ("model.decoder.embed_tokens.weight", "decoder.token_embedding.weight"),
    ("model.decoder.embed_positions.weight", "decoder.positional_embedding"),
    ("model.decoder.layer_norm.weight", "decoder.ln.weight"),
    ("model.encoder.embed_positions.weight", None),
    ("proj_out.weight", None),
])
def test_names_map_to_mlx_whisper(hf, mlx):
    assert conv.mlx_name(hf) == mlx


@pytest.mark.parametrize("hf", ["model.encoder.layers.0.encoder_attn.q_proj.weight",
                                "model.encoder.layers.0.adapter.weight", "model.lm_head.weight"])
def test_an_unknown_tensor_stops_the_conversion(hf):
    with pytest.raises(conv.ConversionError):
        conv.mlx_name(hf)


def test_convs_are_transposed_and_everything_is_float16():
    state = {"model.encoder.conv1.weight": np.ones((8, 4, 3), np.float32),
             "model.decoder.embed_tokens.weight": np.ones((5, 8), np.float32),
             "model.decoder.embed_positions.weight": np.ones((6, 8), np.float32),
             "proj_out.weight": np.ones((5, 8), np.float32)}
    out = conv.convert_state_dict(state, alignment_heads=[[1, 0], [1, 2]])
    assert out["encoder.conv1.weight"].shape == (8, 3, 4)
    assert {v.dtype for k, v in out.items() if k != "alignment_heads"} == {np.dtype(np.float16)}
    assert out["alignment_heads"].dtype == np.int64 and out["alignment_heads"].tolist() == [[1, 0], [1, 2]]
    assert "proj_out.weight" not in out
    with pytest.raises(conv.ConversionError, match="not a Whisper model"):
        conv.convert_state_dict({"model.encoder.layer_norm.weight": np.ones(3)})


# ── the command line replaces a model in one step (pure) ────────────────────
def _fake_convert(content, fail=False):
    def convert_model(model, out_dir, state=None):
        (out_dir / conv.WEIGHTS).write_text(content)
        if fail:                                 # e.g. the disk fills before config.json
            raise OSError("No space left on device")
        (out_dir / conv.CONFIG).write_text("{}")
        return {"out_dir": str(out_dir), "tensors": 1}
    return convert_model


def test_converting_over_a_model_never_leaves_it_half_written(tmp_path, monkeypatch):
    out = tmp_path / "model-mlx"
    out.mkdir()
    (out / conv.WEIGHTS).write_text("old")
    (out / conv.CONFIG).write_text('{"old": true}')
    monkeypatch.setattr(conv, "convert_model", _fake_convert("new", fail=True))
    with pytest.raises(OSError, match="No space left"):
        conv.convert_into(None, out)
    assert (out / conv.WEIGHTS).read_text() == "old" and (out / conv.CONFIG).read_text() == '{"old": true}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model-mlx"]       # no staging left behind
    monkeypatch.setattr(conv, "convert_model", _fake_convert("new"))
    assert conv.convert_into(None, out)["out_dir"] == str(out)
    assert out.is_symlink() and (out / conv.WEIGHTS).read_text() == "new"


# ── with torch + transformers: a tiny random Whisper ────────────────────────
def _tiny():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.WhisperConfig(
        vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
        max_source_positions=20, max_target_positions=16, pad_token_id=1, bos_token_id=2,
        eos_token_id=2, decoder_start_token_id=3)
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).eval()
    with torch.no_grad():                    # weights that float16 stores exactly
        for p in model.parameters():
            p.copy_(p.half().float())
    return torch, model


def test_lora_starts_as_the_base_and_comes_off_cleanly():
    torch, model = _tiny()
    x = torch.randn(1, 16, 40)
    ids = torch.tensor([[3, 5, 7]])
    before = model(input_features=x, decoder_input_ids=ids).logits
    wrapped = wt._add_lora(model, rank=4, alpha=8.0, decoder=False)
    assert len(wrapped) == 2 * len(wt.LORA_TARGETS)                   # every target in both encoder layers
    assert all(name.startswith("model.encoder.layers.") for *_, name in wrapped)
    assert [p for p in model.parameters() if p.requires_grad] and \
        all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    assert torch.equal(model(input_features=x, decoder_input_ids=ids).logits, before)
    wt._remove_lora(wrapped)
    assert not any("lora_" in n for n, _ in model.named_parameters())
    with_decoder = wt._add_lora(model, rank=4, alpha=8.0, decoder=True)
    assert len(with_decoder) == 2 * len(wt.LORA_TARGETS) + 2 * len(wt.DECODER_TARGETS)
    wt._remove_lora(with_decoder)


def test_a_merged_update_matches_the_adapted_model():
    torch, model = _tiny()
    x = torch.randn(1, 16, 40)
    ids = torch.tensor([[3, 5, 7]])
    wrapped = wt._add_lora(model, rank=4, alpha=8.0, decoder=False)
    with torch.no_grad():
        for *_, lora, _ in wrapped:
            lora.lora_b.normal_(0, 0.05)
    adapted = model(input_features=x, decoder_input_ids=ids).logits
    deltas = {name + ".weight": (lora.lora_b @ lora.lora_a) * lora.scale for *_, lora, name in wrapped}
    wt._remove_lora(wrapped)
    state = model.state_dict()
    with torch.no_grad():
        for key, d in deltas.items():
            state[key] += d
    assert torch.allclose(model(input_features=x, decoder_input_ids=ids).logits, adapted, atol=1e-5)


def test_the_converted_model_gives_the_same_output_on_mlx(tmp_path):
    torch, model = _tiny()
    pytest.importorskip("mlx_whisper")
    import mlx.core as mx
    from mlx_whisper.load_models import load_model

    out = tmp_path / "model-mlx"
    summary = conv.convert_model(model, out)
    assert (out / conv.WEIGHTS).is_file() and summary["tensors"] > 0
    cfg = json.loads((out / conv.CONFIG).read_text())
    assert (cfg["n_mels"], cfg["n_audio_ctx"], cfg["n_text_layer"]) == (16, 20, 2)
    mlx_model = load_model(str(out), dtype=mx.float32)
    x = torch.randn(1, 16, 40)
    ids = torch.tensor([[3, 5, 7, 9]])
    with torch.no_grad():
        ref = model(input_features=x, decoder_input_ids=ids).logits.numpy()
    got = np.array(mlx_model(mx.array(x.numpy().transpose(0, 2, 1)), mx.array(ids.numpy())))
    assert got.shape == ref.shape
    assert np.allclose(got, ref, atol=2e-3), float(np.abs(got - ref).max())
