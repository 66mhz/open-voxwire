"""Convert a Hugging Face Whisper checkpoint into the folder mlx-whisper loads.

    python -m voicetrain.hf_whisper_to_mlx <hf repo or folder> <out_dir>

The trainer (`voicetrain.whisper_train`) fine-tunes the Hugging Face copy of a
Whisper model on the GPU machine; the Mac runs it with mlx-whisper, which
wants a folder holding `config.json` (the model's dimensions) and
`weights.safetensors` under the original OpenAI parameter names. This maps one
to the other:

- names: `model.encoder.layers.N.self_attn.q_proj` -> `encoder.blocks.N.attn.query`,
  `fc1`/`fc2` -> `mlp1`/`mlp2`, `encoder_attn` -> `cross_attn`, and so on;
- the two input convolutions are transposed to MLX's (out, kernel, in) layout;
- the encoder's positional table is left out (mlx-whisper computes the same
  sinusoids itself), and so is `proj_out`, which is the token embedding;
- the alignment heads come from the generation config, as in the published
  conversions;
- every tensor is stored as float16, like the published MLX conversions.

Converting the "whisper-large-v3" training base (stt/models.py, TRAIN_BASES)
this way gives the same tensors, bit for bit, as the MLX model of the same key
(docs/voice-training.md). Any name this table does not know is an error rather
than a silent skip.

Only numpy and safetensors are needed to convert a state dict; torch and
transformers are imported by the command-line entry point alone.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from voicetrain import publish

WEIGHTS = "weights.safetensors"
CONFIG = "config.json"

# Per-layer names, Hugging Face -> OpenAI/MLX. Decoder layers use all of them,
# encoder layers all but the cross-attention ones.
_LAYER = {
    "self_attn.q_proj": "attn.query",
    "self_attn.k_proj": "attn.key",
    "self_attn.v_proj": "attn.value",
    "self_attn.out_proj": "attn.out",
    "self_attn_layer_norm": "attn_ln",
    "encoder_attn.q_proj": "cross_attn.query",
    "encoder_attn.k_proj": "cross_attn.key",
    "encoder_attn.v_proj": "cross_attn.value",
    "encoder_attn.out_proj": "cross_attn.out",
    "encoder_attn_layer_norm": "cross_attn_ln",
    "fc1": "mlp1",
    "fc2": "mlp2",
    "final_layer_norm": "mlp_ln",
}
_TOP = {
    "encoder.conv1": "encoder.conv1",
    "encoder.conv2": "encoder.conv2",
    "encoder.layer_norm": "encoder.ln_post",
    "decoder.embed_tokens": "decoder.token_embedding",
    "decoder.layer_norm": "decoder.ln",
}
# Not carried over: mlx-whisper computes the encoder's sinusoidal positions
# itself, and the output projection is tied to the token embedding.
_DROP = {"encoder.embed_positions.weight", "proj_out.weight"}
_LAYER_KEY = re.compile(r"^(encoder|decoder)\.layers\.(\d+)\.(.+)\.(weight|bias)$")


class ConversionError(ValueError):
    """The checkpoint has a tensor this converter does not know where to put."""


def mlx_name(hf_name: str) -> str | None:
    """The mlx-whisper name for one Hugging Face parameter name, or None for a
    tensor that is deliberately left out. Raises ConversionError for anything
    unknown, so a checkpoint with extra parts never converts half-right."""
    name = hf_name.removeprefix("model.")
    if name in _DROP:
        return None
    if name == "decoder.embed_positions.weight":
        return "decoder.positional_embedding"
    m = _LAYER_KEY.match(name)
    if m:
        side, index, part, kind = m.groups()
        if part in _LAYER and (side == "decoder" or not part.startswith("encoder_attn")):
            return f"{side}.blocks.{index}.{_LAYER[part]}.{kind}"
        raise ConversionError(f"unknown layer tensor {hf_name!r}")
    stem, _, kind = name.rpartition(".")
    if stem in _TOP and kind in ("weight", "bias"):
        return f"{_TOP[stem]}.{kind}"
    raise ConversionError(f"unknown tensor {hf_name!r}")


def dims(config: dict) -> dict:
    """mlx-whisper's ModelDimensions from a Hugging Face WhisperConfig dict."""
    try:
        return {
            "n_mels": int(config["num_mel_bins"]),
            "n_audio_ctx": int(config["max_source_positions"]),
            "n_audio_state": int(config["d_model"]),
            "n_audio_head": int(config["encoder_attention_heads"]),
            "n_audio_layer": int(config["encoder_layers"]),
            "n_vocab": int(config["vocab_size"]),
            "n_text_ctx": int(config["max_target_positions"]),
            "n_text_state": int(config["d_model"]),
            "n_text_head": int(config["decoder_attention_heads"]),
            "n_text_layer": int(config["decoder_layers"]),
        }
    except KeyError as exc:
        raise ConversionError(f"the model config has no {exc.args[0]!r}") from None


def convert_state_dict(state: dict, alignment_heads=None, dtype=np.float16) -> dict[str, np.ndarray]:
    """Map a Hugging Face Whisper state dict (name -> array-like) to mlx-whisper's
    names, layouts and dtype. `alignment_heads` is a list of [layer, head]
    pairs (the generation config's), stored as int64 like the published
    conversions; None leaves it out (mlx-whisper then uses its own default)."""
    out: dict[str, np.ndarray] = {}
    for hf_name, value in state.items():
        name = mlx_name(hf_name)
        if name is None:
            continue
        arr = np.asarray(value)
        if name in ("encoder.conv1.weight", "encoder.conv2.weight"):
            arr = arr.transpose(0, 2, 1)       # torch (out, in, kernel) -> MLX (out, kernel, in)
        if name in out:
            raise ConversionError(f"two tensors map to {name!r}")
        out[name] = np.ascontiguousarray(arr.astype(dtype))
    for need in ("encoder.conv1.weight", "decoder.token_embedding.weight", "decoder.positional_embedding"):
        if need not in out:
            raise ConversionError(f"the checkpoint has no tensor for {need!r}: not a Whisper model?")
    if alignment_heads is not None:
        heads = np.asarray(alignment_heads, dtype=np.int64).reshape(-1, 2)
        out["alignment_heads"] = heads
    return out


def write(out_dir: str | Path, weights: dict[str, np.ndarray], dimensions: dict) -> Path:
    """Write config.json + weights.safetensors into `out_dir`. The weights go in
    under a temporary name first, so a crash never leaves a loadable half."""
    from safetensors.numpy import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=f".{WEIGHTS}.")
    os.close(fd)
    try:
        save_file(weights, tmp)
        os.replace(tmp, out_dir / WEIGHTS)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    (out_dir / CONFIG).write_text(json.dumps({**dimensions, "model_type": "whisper"}, indent=2) + "\n")
    return out_dir


def convert_model(model, out_dir: str | Path, state: dict | None = None) -> dict:
    """Convert a loaded transformers WhisperForConditionalGeneration (or just its
    `state`, when given, with `model` supplying the configs). Returns a summary."""
    import torch

    state = model.state_dict() if state is None else state
    arrays = {}
    for k, v in state.items():
        if hasattr(v, "detach"):
            v = v.detach().cpu()
            if v.dtype == torch.bfloat16:      # numpy has no bfloat16
                v = v.to(torch.float32)
            v = v.numpy()
        arrays[k] = v
    heads = getattr(getattr(model, "generation_config", None), "alignment_heads", None)
    weights = convert_state_dict(arrays, heads)
    write(out_dir, weights, dims(model.config.to_dict()))
    return {"out_dir": str(out_dir), "tensors": len(weights)}


def convert_into(model, out_dir: str | Path, state: dict | None = None) -> dict:
    """`convert_model` into `out_dir` without ever leaving it half written: the
    new folder is completed beside it and swapped in, in one step
    (voicetrain.publish), as the trainer installs its models. A model already
    at `out_dir` stays usable until then, and stays as it was on a failure."""
    out = Path(os.path.abspath(out_dir))      # not resolved: out_dir may be a version link
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        summary = convert_model(model, staging, state=state)
        publish.publish(staging, out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {**summary, "out_dir": str(out)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m voicetrain.hf_whisper_to_mlx",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="a Hugging Face repo id or a local folder")
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args(argv)
    import torch
    from transformers import WhisperForConditionalGeneration

    # float16 is what gets written; the published checkpoints are float16 too,
    # so loading them this way changes no bit.
    model = WhisperForConditionalGeneration.from_pretrained(args.source, dtype=torch.float16)
    print(json.dumps(convert_into(model, args.out_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
