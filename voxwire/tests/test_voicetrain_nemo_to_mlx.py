"""NeMo -> MLX conversion (voicetrain/nemo_to_mlx.py).

A wrong layout loads fine and transcribes garbage, so the renames and
transposes are pinned on a small state dict with the real model's key names.
The full-size proof (bit-identical to the public MLX conversion of the base
model, identical transcripts) is in docs/voice-training.md; it needs a 2.5 GB
download, so it is not a unit test.
"""
import io
import json
import tarfile

import numpy as np
import pytest

from voicetrain import nemo_to_mlx as n2m

TDT = "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel"
LSTM = "decoder.prediction.dec_rnn.lstm"


def _state(rng=np.random.default_rng(0)):
    r = lambda *shape: rng.standard_normal(shape).astype(np.float32)  # noqa: E731
    return {
        "preprocessor.featurizer.window": r(400),
        "preprocessor.featurizer.fb": r(1, 8, 257),
        "encoder.pre_encode.conv.0.weight": r(4, 1, 3, 3),          # Conv2d
        "encoder.pre_encode.conv.3.weight": r(4, 4, 1, 1),
        "encoder.pre_encode.out.weight": r(16, 32),
        "encoder.layers.0.conv.depthwise_conv.weight": r(16, 1, 9),  # Conv1d
        "encoder.layers.0.conv.pointwise_conv1.weight": r(32, 16, 1),
        "encoder.layers.0.conv.batch_norm.running_mean": r(16),
        "encoder.layers.0.conv.batch_norm.num_batches_tracked": np.array(7, dtype=np.int64),
        "encoder.layers.0.self_attn.pos_bias_u": r(2, 8),
        f"{LSTM}.weight_ih_l0": r(40, 10), f"{LSTM}.weight_hh_l0": r(40, 10),
        f"{LSTM}.bias_ih_l0": r(40), f"{LSTM}.bias_hh_l0": r(40),
        f"{LSTM}.weight_ih_l1": r(40, 10), f"{LSTM}.weight_hh_l1": r(40, 10),
        f"{LSTM}.bias_ih_l1": r(40), f"{LSTM}.bias_hh_l1": r(40),
        "joint.joint_net.2.weight": r(12, 10),
    }


def _config(**over):
    cfg = {"target": TDT, "sample_rate": 16000,
           "preprocessor": {"sample_rate": 16000, "features": 128},
           "joint": {"num_classes": 3, "vocabulary": ["<unk>", "▁a", "b"]}}
    cfg.update(over)
    return cfg


# ── tensors ─────────────────────────────────────────────────────────────────
def test_keys_are_renamed_dropped_and_merged_like_parakeet_mlx():
    out = n2m.convert_state_dict(_state())
    assert not any(k.startswith("preprocessor.") or k.endswith("num_batches_tracked") for k in out)
    assert {k for k in out if k.startswith(LSTM)} == {
        f"{LSTM}.{n}.{p}" for n in (0, 1) for p in ("Wx", "Wh", "bias")}
    assert len(out) == len(_state()) - 2 - 1 - 2  # preprocessor, counter, 2 merged biases


def test_lstm_weights_keep_their_layout_and_biases_are_summed():
    s = _state()
    out = n2m.convert_state_dict(s)
    np.testing.assert_array_equal(out[f"{LSTM}.0.Wx"], s[f"{LSTM}.weight_ih_l0"])
    np.testing.assert_array_equal(out[f"{LSTM}.1.Wh"], s[f"{LSTM}.weight_hh_l1"])
    np.testing.assert_allclose(out[f"{LSTM}.1.bias"], s[f"{LSTM}.bias_ih_l1"] + s[f"{LSTM}.bias_hh_l1"])


def test_convolutions_move_input_channels_last():
    s = _state()
    out = n2m.convert_state_dict(s)
    dw = "encoder.layers.0.conv.depthwise_conv.weight"
    assert out[dw].shape == (16, 9, 1)
    np.testing.assert_array_equal(out[dw], s[dw].transpose(0, 2, 1))
    c2 = "encoder.pre_encode.conv.0.weight"
    assert out[c2].shape == (4, 3, 3, 1)
    np.testing.assert_array_equal(out[c2], s[c2].transpose(0, 2, 3, 1))
    assert out["encoder.pre_encode.conv.3.weight"].shape == (4, 1, 1, 4)
    assert all(v.flags.c_contiguous for v in out.values())


def test_everything_else_passes_through_untouched():
    s = _state()
    out = n2m.convert_state_dict(s)
    for k in ("encoder.pre_encode.out.weight", "encoder.layers.0.self_attn.pos_bias_u",
              "encoder.layers.0.conv.batch_norm.running_mean", "joint.joint_net.2.weight"):
        np.testing.assert_array_equal(out[k], s[k])


def test_unplaceable_tensors_fail_loudly():
    with pytest.raises(ValueError, match="not a convolution"):
        n2m.convert_state_dict({"encoder.layers.0.mystery.weight": np.zeros((2, 2, 2))})
    with pytest.raises(ValueError, match="needs both bias_ih and bias_hh"):
        n2m.convert_state_dict({f"{LSTM}.bias_ih_l0": np.zeros(4)})


# ── config ──────────────────────────────────────────────────────────────────
def test_config_is_the_nemo_config_as_is():
    assert n2m.convert_config(_config()) == _config()


def test_config_references_are_resolved():
    cfg = _config(preprocessor={"sample_rate": "${model.sample_rate}", "rate2": "${sample_rate}"})
    out = n2m.convert_config(cfg)
    assert out["preprocessor"] == {"sample_rate": 16000, "rate2": 16000}
    with pytest.raises(ValueError, match="cannot resolve"):
        n2m.convert_config(_config(preprocessor={"x": "${nowhere.at_all}"}))


def test_config_parakeet_mlx_cannot_build_is_refused():
    with pytest.raises(ValueError, match="unsupported NeMo model class"):
        n2m.convert_config(_config(target="nemo.collections.asr.models.EncDecCTCModel"))
    with pytest.raises(ValueError, match="joint.vocabulary"):
        n2m.convert_config(_config(joint={"num_classes": 3}))


# ── files ───────────────────────────────────────────────────────────────────
def test_write_replaces_a_previous_conversion_atomically(tmp_path):
    pytest.importorskip("safetensors")
    from safetensors.numpy import load_file

    out = tmp_path / "model-mlx"
    out.mkdir()
    (out / "stale.txt").write_text("old")
    weights = n2m.convert_state_dict(_state())
    n2m.write_mlx_dir(out, _config(), weights)
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors"]
    assert json.loads((out / "config.json").read_text()) == _config()
    loaded = load_file(str(out / "model.safetensors"))
    assert loaded.keys() == weights.keys()
    assert all(np.array_equal(loaded[k], weights[k]) for k in weights)
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(".")) == ["model-mlx"]
    assert out.is_symlink() and not list(tmp_path.glob(".model-mlx-*"))   # no staging left behind


def _fake_nemo(path, state, cfg):
    import torch
    import yaml

    buf = io.BytesIO()
    torch.save({k: torch.from_numpy(np.asarray(v)) for k, v in state.items()}, buf)
    with tarfile.open(path, "w") as tar:
        for name, data in (("./model_config.yaml", yaml.safe_dump(cfg).encode()),
                           ("./model_weights.ckpt", buf.getvalue()),
                           ("./tokenizer.model", b"unused")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_converts_a_nemo_archive_end_to_end(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    nemo = _fake_nemo(tmp_path / "personal.nemo", _state(), _config())
    summary = n2m.convert(nemo, tmp_path / "model-mlx")
    assert summary["tensors"] == len(n2m.convert_state_dict(_state()))
    assert summary["target"] == "EncDecRNNTBPEModel"
    assert json.loads((tmp_path / "model-mlx" / "config.json").read_text()) == _config()


def test_cli_reports_a_missing_or_bogus_checkpoint(tmp_path, capsys):
    assert n2m.main([str(tmp_path / "nope.nemo"), str(tmp_path / "out")]) == 1
    assert "no such checkpoint" in capsys.readouterr().err
    pytest.importorskip("torch")
    bogus = tmp_path / "bogus.nemo"
    with tarfile.open(bogus, "w") as tar:
        tar.addfile(tarfile.TarInfo("readme.txt"), io.BytesIO(b""))
    assert n2m.main([str(bogus), str(tmp_path / "out")]) == 1
    assert "no model_config.yaml inside" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_failed_swap_puts_the_previous_model_back(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    out = tmp_path / "model-mlx"
    out.mkdir()
    (out / "model.safetensors").write_text("the model in use")
    real_rename = type(out).rename

    def rename(self, target):
        if self.name.startswith(".model-mlx-") and not self.name.endswith("-old"):
            raise OSError("disk trouble")              # the staged model can't move into place
        return real_rename(self, target)

    monkeypatch.setattr(type(out), "rename", rename)
    with pytest.raises(OSError, match="disk trouble"):
        n2m.write_mlx_dir(out, _config(), n2m.convert_state_dict(_state()))
    assert (out / "model.safetensors").read_text() == "the model in use"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != ".model-mlx.lock") == ["model-mlx"]


def test_extra_files_such_as_the_report_go_into_the_same_version(tmp_path):
    pytest.importorskip("safetensors")
    out = tmp_path / "model-mlx"
    n2m.write_mlx_dir(out, _config(), n2m.convert_state_dict(_state()), extra={"report.json": '{"v": 1}'})
    n2m.write_mlx_dir(out, _config(), n2m.convert_state_dict(_state()), extra={"report.json": '{"v": 2}'})
    assert json.loads((out / "report.json").read_text()) == {"v": 2}
    for bad in ("../x", "config.json"):
        with pytest.raises(ValueError):
            n2m.write_mlx_dir(out, _config(), n2m.convert_state_dict(_state()), extra={bad: "x"})
    assert json.loads((out / "report.json").read_text()) == {"v": 2}
