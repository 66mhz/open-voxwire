"""Convert a NeMo Parakeet checkpoint (`.nemo`) into the directory parakeet-mlx loads.

A `.nemo` file is a tar archive holding `model_config.yaml` (the model's NeMo
config) and `model_weights.ckpt` (a PyTorch state dict), plus tokenizer files.
parakeet-mlx loads a directory with two files:

  config.json         the same NeMo config, as JSON. parakeet-mlx reads the
                      architecture from it and the token list from
                      `joint.vocabulary`, so the tokenizer files are not needed.
  model.safetensors   the weights, renamed and re-laid-out for MLX:
                      - `preprocessor.*` buffers (mel filterbank, window) are
                        dropped; parakeet-mlx builds its own.
                      - BatchNorm `num_batches_tracked` counters are dropped.
                      - PyTorch LSTM tensors `weight_ih_l{n}` / `weight_hh_l{n}`
                        become `lstm.{n}.Wx` / `lstm.{n}.Wh`, and the two biases
                        `bias_ih_l{n}` + `bias_hh_l{n}` are summed into
                        `lstm.{n}.bias` (MLX's LSTM has one bias).
                      - Convolution weights move the input channels last:
                        Conv1d (out, in, k) -> (out, k, in) and
                        Conv2d (out, in, kh, kw) -> (out, kh, kw, in).

The result matches the public MLX conversion of the base model tensor for tensor
(see docs/voice-training.md). Needs only numpy, pyyaml, safetensors and torch
(CPU is enough, to read the checkpoint), so it runs on the training machine; it
never imports MLX.

    python -m voicetrain.nemo_to_mlx model/personal.nemo model-mlx/
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from voicetrain import publish

CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"

# NeMo model classes parakeet-mlx can build (parakeet_mlx.utils.from_config).
SUPPORTED_TARGETS = (
    "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
    "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel",
    "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE",
)

_LSTM = re.compile(r"^(?P<prefix>.+\.lstm)\.(?P<kind>weight_ih|weight_hh|bias_ih|bias_hh)_l(?P<layer>\d+)$")
_LSTM_WEIGHT = {"weight_ih": "Wx", "weight_hh": "Wh"}
_INTERPOLATION = re.compile(r"^\$\{([\w.]+)\}$")


# ── pure conversion (arrays in, arrays out) ─────────────────────────────────
def convert_state_dict(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map a NeMo Parakeet state dict (numpy arrays) to parakeet-mlx names and
    layouts. Raises ValueError on a tensor it does not know how to place, rather
    than guessing: a wrong layout would load fine and transcribe garbage."""
    out: dict[str, np.ndarray] = {}
    lstm_biases: dict[str, dict[str, np.ndarray]] = {}
    for key, value in state.items():
        if key.startswith("preprocessor.") or key.endswith(".num_batches_tracked"):
            continue
        value = np.asarray(value)
        m = _LSTM.match(key)
        if m:
            base = f"{m['prefix']}.{m['layer']}"
            if m["kind"] in _LSTM_WEIGHT:
                out[f"{base}.{_LSTM_WEIGHT[m['kind']]}"] = value
            else:
                lstm_biases.setdefault(base, {})[m["kind"]] = value
            continue
        if value.ndim in (3, 4):
            if "conv" not in key:
                raise ValueError(f"{key}: {value.ndim}-D tensor that is not a convolution")
            axes = (0, 2, 1) if value.ndim == 3 else (0, 2, 3, 1)
            value = np.ascontiguousarray(np.transpose(value, axes))
        elif value.ndim > 4:
            raise ValueError(f"{key}: unexpected {value.ndim}-D tensor")
        out[key] = value
    for base, parts in lstm_biases.items():
        if set(parts) != {"bias_ih", "bias_hh"}:
            raise ValueError(f"{base}: LSTM needs both bias_ih and bias_hh, got {sorted(parts)}")
        out[f"{base}.bias"] = parts["bias_ih"] + parts["bias_hh"]
    return out


def _lookup(root: dict, dotted: str):
    node = root
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def _resolve(node, root: dict):
    """Resolve whole-value `${a.b}` references (NeMo writes them as
    `${model.x}` from the training script's root, or `${x}` from the model's)."""
    if isinstance(node, dict):
        return {k: _resolve(v, root) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(v, root) for v in node]
    if isinstance(node, str) and "${" in node:
        m = _INTERPOLATION.match(node)
        if m:
            ref = m.group(1)
            for candidate in (ref, ref.removeprefix("model.")):
                try:
                    return _resolve(_lookup(root, candidate), root)
                except KeyError:
                    pass
        raise ValueError(f"cannot resolve config reference {node!r}")
    return node


def convert_config(cfg: dict) -> dict:
    """The parakeet-mlx config.json for a NeMo model config: the same tree, with
    any `${...}` references resolved, after checking parakeet-mlx can build it."""
    if not isinstance(cfg, dict):
        raise ValueError("model config is not a mapping")
    target = cfg.get("target")
    if target not in SUPPORTED_TARGETS:
        raise ValueError(f"unsupported NeMo model class {target!r}; parakeet-mlx builds "
                         f"{', '.join(t.rsplit('.', 1)[1] for t in SUPPORTED_TARGETS)}")
    out = _resolve(cfg, cfg)
    if "rnnt" in target and not (out.get("joint") or {}).get("vocabulary"):
        raise ValueError("config has no joint.vocabulary; parakeet-mlx decodes tokens from it")
    json.dumps(out)  # fail here, not half-way through writing, if it is not JSON-safe
    return out


# ── I/O ─────────────────────────────────────────────────────────────────────
def _member(tar: tarfile.TarFile, name: str) -> tarfile.TarInfo:
    for info in tar.getmembers():
        if info.isfile() and Path(info.name).name == name:
            return info
    raise ValueError(f"{tar.name}: no {name} inside; is this a .nemo checkpoint?")


def read_nemo(nemo_path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    """(config, state dict as float32 numpy arrays) from a `.nemo` archive.

    Members are streamed to files this function names itself (never extracted by
    their archive paths), and the weights load with `weights_only=True`."""
    nemo_path = Path(nemo_path)
    if not nemo_path.is_file():
        raise FileNotFoundError(f"{nemo_path}: no such checkpoint")
    import torch
    import yaml

    with tempfile.TemporaryDirectory(prefix="nemo2mlx-") as tmp, tarfile.open(nemo_path, "r:*") as tar:
        cfg_file = tar.extractfile(_member(tar, "model_config.yaml"))
        cfg = yaml.safe_load(cfg_file.read().decode("utf-8"))
        weights = Path(tmp) / "model_weights.ckpt"
        with tar.extractfile(_member(tar, "model_weights.ckpt")) as src, open(weights, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(state.get("state_dict"), Mapping):  # a Lightning checkpoint
            state = state["state_dict"]
        arrays = {k: (v.detach().to(torch.float32) if v.is_floating_point() else v.detach()).numpy().copy()
                  for k, v in state.items()}
    return cfg, arrays


def write_mlx_dir(out_dir: str | Path, config: dict, weights: Mapping[str, np.ndarray],
                  extra: Mapping[str, str] | None = None) -> Path:
    """Write config.json + model.safetensors to `out_dir`, replacing any previous
    conversion in one step once the new one is complete (`voicetrain.publish`:
    `out_dir` becomes a link to a version folder), so nothing ever finds it
    missing or half-written. `extra` files (name -> text, such as the training
    report) go into the same version, so they change with the weights."""
    from safetensors.numpy import save_file

    # Absolute, but not resolved: out_dir may already be the link to a version.
    out_dir = Path(os.path.abspath(out_dir))
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}-", dir=out_dir.parent))
    try:
        (stage / CONFIG_FILE).write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        save_file({k: np.ascontiguousarray(v) for k, v in weights.items()}, str(stage / WEIGHTS_FILE))
        for name, text in (extra or {}).items():
            if Path(name).name != name or name in (CONFIG_FILE, WEIGHTS_FILE):
                raise ValueError(f"not an extra file name: {name!r}")
            (stage / name).write_text(text, encoding="utf-8")
        publish.publish(stage, out_dir)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return out_dir


def convert(nemo_path: str | Path, out_dir: str | Path, extra: Mapping[str, str] | None = None) -> dict:
    """Convert `nemo_path` into an MLX model directory at `out_dir` (with `extra`
    files, see `write_mlx_dir`). Returns a small summary (tensor count,
    parameter count, model class)."""
    cfg, state = read_nemo(nemo_path)
    config = convert_config(cfg)
    weights = convert_state_dict(state)
    write_mlx_dir(out_dir, config, weights, extra)
    return {"out_dir": str(Path(out_dir).resolve()), "tensors": len(weights),
            "params": int(sum(v.size for v in weights.values())),
            "target": config["target"].rsplit(".", 1)[1]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m voicetrain.nemo_to_mlx", description=__doc__.split("\n\n")[0])
    ap.add_argument("nemo", type=Path, help="input .nemo checkpoint")
    ap.add_argument("out_dir", type=Path, help="output directory (config.json + model.safetensors)")
    args = ap.parse_args(argv)
    try:
        summary = convert(args.nemo, args.out_dir)
    except ImportError as exc:
        print(f"nemo_to_mlx: {exc.name or exc} is missing; install the training extra: "
              "pip install -e '.[train]'", file=sys.stderr)
        return 1
    except (OSError, ValueError, tarfile.TarError) as exc:
        print(f"nemo_to_mlx: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {summary['out_dir']}: {summary['tensors']} tensors, "
          f"{summary['params'] / 1e6:.1f}M params ({summary['target']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
