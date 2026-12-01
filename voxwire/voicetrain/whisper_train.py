"""Fine-tune Whisper on one speaker's recordings: the Whisper half of voice training.

    python -m voicetrain.finetune <profile_dir> --base whisper-large-v3 [options]

`voicetrain.finetune` hands a Whisper base to `train()` here. Everything a
person sees is shared with the Parakeet trainer: the manifest check, the
folds, the scoring rule, the before/after verdict and the report. What differs
is the library (Hugging Face transformers instead of NeMo) and these choices,
each argued at its constant below:

- LoRA on every Linear in the encoder's layers, nothing else trained, as for
  Parakeet. The encoder is where a voice and a mic are heard; the decoder is
  Whisper's language model, and training it on a few hundred prompts teaches
  it those sentences (`--lora-decoder` adds it anyway, for trying).
- Half the training examples carry timestamps and half don't. Dictation on the
  Mac (mlx-whisper's `transcribe`) decodes with timestamps; OpenAI trained
  Whisper on both forms, and training on one would wear the other away.
- Scoring runs the way dictation does: one clip at a time, greedy, with
  timestamps, and the language left for the model to detect.
- The frozen base is held in bfloat16 on the GPU, with the LoRA weights in
  float32. The saved model is the original float16 checkpoint plus the update,
  added in float32 and rounded once, then converted for the Mac by
  `voicetrain.hf_whisper_to_mlx`.

Output goes to <profile_dir>/<base>/ (`stt.models.trained_dir`): model-mlx/
and report.json, beside the Parakeet model rather than over it.

Only stdlib + numpy at import time, like finetune.py; torch and transformers
load inside `train()`.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import tempfile
import time
from pathlib import Path
from datetime import datetime, timezone
from stt.models import TRAIN_BASES, trained_dir
from voicetrain import finetune as ft
from voicetrain import publish

# ── defaults (see the module docstring; numbers measured are in docs/voice-training.md) ──
# Whisper large-v3 always encodes a 30 s window, so a clip costs the same
# however short it is. 4 clips per pass x 2 passes = 8 clips per step, the
# most that fits beside the frozen base on a 12 GB card with checkpointing.
BATCH = 4
ACCUMULATE = 2
# Chosen like Parakeet's: a 5-fold cross-check on 45 sentences of one throat-mic
# voice (63 word errors for the base), 120 steps: 1e-4 gave 46 (unclear),
# 3e-4 gave 36 (better). The 15 sentences kept out of that choice are the fair
# check (docs/voice-training.md).
LORA_LR = 3e-4
MIN_STEPS = 120
EPOCHS = 20
TIMESTAMP_SHARE = 0.5           # share of training examples written with timestamps
TIME_PRECISION = 0.02           # seconds per timestamp token, as Whisper defines them
MAX_NEW_TOKENS = 200            # a 30 s clip is well under this; the context is 448
LORA_TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
                "fc1", "fc2")
DECODER_TARGETS = LORA_TARGETS + ("encoder_attn.q_proj", "encoder_attn.k_proj",
                                  "encoder_attn.v_proj", "encoder_attn.out_proj")


# ── pure helpers (testable without torch) ───────────────────────────────────
def timestamp_token(seconds: float, timestamp_begin: int, max_seconds: float = 30.0) -> int:
    """The id of Whisper's <|t.tt|> token for `seconds`, rounded to 0.02 s."""
    seconds = min(max(seconds, 0.0), max_seconds)
    return timestamp_begin + int(round(seconds / TIME_PRECISION))


def label_ids(text_ids: list[int], special: dict, duration: float, timestamps: bool) -> list[int]:
    """The decoder's target tokens for one clip, without the start token (the
    model puts <|startoftranscript|> in front itself):

        <|en|> <|transcribe|> <|0.00|> text <|end|> <|endoftext|>     (timestamps)
        <|en|> <|transcribe|> <|notimestamps|> text <|endoftext|>    (no timestamps)

    `special` holds the ids of en, transcribe, notimestamps and eot; a
    timestamp token is notimestamps + 1 + seconds / 0.02, as Whisper defines it.
    """
    head = [special["en"], special["transcribe"]]
    begin = special["notimestamps"] + 1
    if timestamps:
        return head + [timestamp_token(0.0, begin)] + list(text_ids) + \
            [timestamp_token(duration, begin), special["eot"]]
    return head + [special["notimestamps"]] + list(text_ids) + [special["eot"]]


def lr_factor(step: int, steps: int, warmup_ratio: float = ft.WARMUP_RATIO, floor: float = 1 / 20) -> float:
    """The learning-rate multiplier at `step` (0-based): a linear ramp over the
    first `warmup_ratio` of the run, then a cosine down to `floor`, the same
    shape as the Parakeet trainer's schedule."""
    warm = max(1, int(round(steps * warmup_ratio)))
    if step < warm:
        return (step + 1) / warm
    t = (step - warm) / max(1, steps - warm)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def plan_batches(n: int, steps: int, batch: int, accumulate: int, seed: int) -> list[list[list[int]]]:
    """Which clips each step trains on: `steps` lists of `accumulate` batches of
    `batch` indices, walking a fresh shuffle of range(n) for every pass, so
    every clip is seen equally often."""
    rng = random.Random(seed)
    order: list[int] = []
    plan = []
    for _ in range(steps):
        step = []
        for _ in range(accumulate):
            mb = []
            while len(mb) < min(batch, n):
                if not order:
                    order = list(range(n))
                    rng.shuffle(order)
                mb.append(order.pop())
            step.append(mb)
        plan.append(step)
    return plan


# ── training (torch + transformers, lazy) ───────────────────────────────────
def _add_lora(model, rank: int, alpha: float, decoder: bool) -> list:
    """Wrap the target Linears with a low-rank update next to the frozen weight.
    Returns [(parent, attribute, lora module, qualified name)]."""
    import torch

    class LoRALinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.scale = alpha / rank
            self.lora_a = torch.nn.Parameter(torch.zeros(rank, base.in_features, device=base.weight.device))
            self.lora_b = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
            torch.nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))   # B = 0: starts as the base

        def forward(self, x):
            return self.base(x) + (x @ self.lora_a.to(x.dtype).t() @ self.lora_b.to(x.dtype).t()) * self.scale

    for p in model.parameters():
        p.requires_grad_(False)
    stacks = [("model.encoder.layers", model.model.encoder.layers, LORA_TARGETS)]
    if decoder:
        stacks.append(("model.decoder.layers", model.model.decoder.layers, DECODER_TARGETS))
    wrapped = []
    for prefix, layers, targets in stacks:
        for i, layer in enumerate(layers):
            for target in targets:
                owner_path, _, attr = target.rpartition(".")
                owner = layer.get_submodule(owner_path) if owner_path else layer
                child = getattr(owner, attr)
                lora = LoRALinear(child)
                setattr(owner, attr, lora)
                wrapped.append((owner, attr, lora, f"{prefix}.{i}.{target}"))
    return wrapped


def _remove_lora(wrapped: list) -> None:
    for owner, attr, lora, _ in wrapped:
        setattr(owner, attr, lora.base)


SPECIAL_TOKENS = (("sot", "<|startoftranscript|>"), ("en", "<|en|>"), ("transcribe", "<|transcribe|>"),
                  ("notimestamps", "<|notimestamps|>"), ("eot", "<|endoftext|>"))


def _special_ids(tokenizer) -> dict:
    """The ids of the special tokens `label_ids` needs. Each must map back to
    its own name (Whisper's unknown token is <|endoftext|>, so comparing with
    the unknown id would reject a real one)."""
    ids = {name: tokenizer.convert_tokens_to_ids(tok) for name, tok in SPECIAL_TOKENS}
    for name, tok in SPECIAL_TOKENS:
        if ids[name] is None or tokenizer.convert_ids_to_tokens(ids[name]) != tok:
            raise ft.TrainingDataError(f"the tokenizer has no {tok} token: not a Whisper tokenizer?")
    return ids


def train(args) -> dict:
    """Run the Whisper trainer for `args` (parsed by voicetrain.finetune)."""
    profile = args.profile_dir.resolve()
    clips = ft.load_manifest(profile)
    folds = args.folds
    if folds:
        warnings = ft.check_enough_folds(clips, folds)
        fold_of = ft.fold_assignments(clips, folds)
        final_train = [c for c in clips if c.duration <= ft.MAX_TRAIN_SECONDS]
        scored = clips
    else:
        final_train, scored = ft.split_clips(clips)
        warnings = ft.check_enough(final_train, scored)
        fold_of = {}
    for w in warnings:
        ft._log(f"warning: {w}")
    hf_id = TRAIN_BASES[args.base]
    out = trained_dir(profile, args.base)

    import numpy as np
    import soundfile as sf
    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from voicetrain import hf_whisper_to_mlx

    transformers.logging.set_verbosity_error()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ft.TrainingDataError("--device cuda but torch sees no CUDA GPU (a CPU smoke test: --device cpu)")
    cuda = args.device == "cuda"
    device = torch.device("cuda" if cuda else "cpu")
    precision = args.precision
    if precision == "auto":
        precision = "bf16-mixed" if cuda and torch.cuda.is_bf16_supported() else "32"
    if not cuda:
        precision = "32"
    compute = {"bf16-mixed": torch.bfloat16, "16-mixed": torch.float16}.get(precision, torch.float32)

    if folds:
        ft._log(f"{len(clips)} clips ({ft.minutes(clips):.1f} min), cross-checked in {folds} folds")
    else:
        ft._log(f"{len(final_train)} train clips ({ft.minutes(final_train):.1f} min), "
                f"{len(scored)} test clips ({ft.minutes(scored):.1f} min)")
    ft._log(f"loading base {hf_id}")
    processor = WhisperProcessor.from_pretrained(hf_id)
    tok = processor.tokenizer
    special = _special_ids(tok)
    model = WhisperForConditionalGeneration.from_pretrained(hf_id, dtype=compute, attn_implementation="sdpa")
    model.to(device)
    model.config.use_cache = False
    # SpecAugment as the model card configures it (time masks only); it acts in
    # train mode alone, so scoring sees clean audio.
    model.config.apply_spec_augment = True
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Log-mel features once per clip (CPU), reused by every fold and every pass.
    ft._log(f"computing features for {len(clips)} clips")
    feats = {}
    for c in clips:
        audio, sr = sf.read(str(c.audio), dtype="float32")
        f = processor.feature_extractor(audio, sampling_rate=sr, return_tensors="np").input_features[0]
        feats[c.id] = torch.from_numpy(np.ascontiguousarray(f)).to(torch.float16)
    text_ids = {c.id: tok.encode(" " + ft.training_text(c.text), add_special_tokens=False) for c in clips}
    begin = special["notimestamps"] + 1

    def transcribe(batch_clips: list) -> list[str]:
        """One clip at a time, greedy, with timestamps, language detected: how
        dictation decodes on the Mac."""
        model.eval()
        model.config.use_cache = True
        hyps = []
        with torch.no_grad():
            for c in batch_clips:
                x = feats[c.id][None].to(device, compute)
                ids = model.generate(input_features=x, task="transcribe", return_timestamps=True,
                                     do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS)
                seq = ids.sequences if hasattr(ids, "sequences") else ids
                kept = [t for t in seq[0].tolist() if t < begin]
                hyps.append(tok.decode(kept, skip_special_tokens=True).strip())
        model.config.use_cache = False
        return hyps

    t_run = time.time()
    refs = [c.text for c in scored]
    ft._log(f"scoring the base model on {len(scored)} clips")
    base_hyps = transcribe(scored)
    base_errors = ft.clip_errors(refs, base_hyps)
    sizes: dict = {}

    def fit(train_clips: list, tag: str, seed: int) -> tuple[list, list, int, float]:
        steps = args.steps or ft.auto_steps(len(train_clips), args.batch_size, args.accumulate,
                                            epochs=EPOCHS, min_steps=MIN_STEPS)
        torch.manual_seed(seed)
        wrapped = _add_lora(model, args.lora_rank, args.lora_alpha, args.lora_decoder)
        params = [p for _, _, lora, _ in wrapped for p in (lora.lora_a, lora.lora_b)]
        if not sizes:
            sizes["total"] = sum(p.numel() for p in model.parameters())
            sizes["trainable"] = sum(p.numel() for p in params)
            ft._log(f"training {sizes['trainable'] / 1e6:.1f}M of {sizes['total'] / 1e6:.0f}M parameters "
                    f"(LoRA rank {args.lora_rank} on {len(wrapped)} layers)")
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=ft.WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps))
        rng = random.Random(seed)
        plan = plan_batches(len(train_clips), steps, args.batch_size, args.accumulate, seed)
        every = max(1, steps // 10)
        window: list[float] = []
        curve: list[list[float]] = []
        ft._log(f"{tag}fine-tuning (lora, rank {args.lora_rank}) on {len(train_clips)} clips: {steps} steps, "
                f"lr {args.lr:g}, batch {args.batch_size} x {args.accumulate}, {precision}, {args.device}")
        model.train()
        t0 = time.time()
        for step, micro in enumerate(plan):
            total = 0.0
            for mb in micro:
                cs = [train_clips[i] for i in mb]
                x = torch.stack([feats[c.id] for c in cs]).to(device, compute)
                labels = [label_ids(text_ids[c.id], special, c.duration, rng.random() < TIMESTAMP_SHARE)
                          for c in cs]
                width = max(len(lab) for lab in labels)
                y = torch.full((len(cs), width), -100, dtype=torch.long)
                for r, lab in enumerate(labels):
                    y[r, :len(lab)] = torch.tensor(lab)
                with torch.autocast(device.type, dtype=compute, enabled=compute != torch.float32):
                    loss = model(input_features=x, labels=y.to(device)).loss / len(micro)
                loss.backward()
                total += float(loss)
            torch.nn.utils.clip_grad_norm_(params, ft.GRAD_CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            window.append(total)
            done = step + 1
            if done % every == 0 or done == steps:
                mean = sum(window) / len(window)
                curve.append([done, round(mean, 4)])
                window.clear()
                ft._log(f"{tag}step {done}/{steps}  loss {mean:.4f}")
        seconds = time.time() - t0
        model.eval()
        return wrapped, curve, steps, seconds

    train_s = 0.0
    fold_results = []
    tuned_hyps: list[str] = [""] * len(scored)
    if folds:
        for k in range(folds):
            held = [i for i, c in enumerate(scored) if fold_of[c.id] == k]
            fold_train = [c for c in final_train if fold_of[c.id] != k]
            wrapped, _, steps_k, secs = fit(fold_train, f"fold {k + 1}/{folds}: ", args.seed + k)
            train_s += secs
            hyps = transcribe([scored[i] for i in held])
            for i, h in zip(held, hyps):
                tuned_hyps[i] = h
            errs = ft.clip_errors([refs[i] for i in held], hyps)
            fold_results.append({
                "fold": k + 1, "n_train": len(fold_train), "n_scored": len(held), "steps": steps_k,
                "words": sum(base_errors[i][1] for i in held),
                "base_word_errors": sum(base_errors[i][0] for i in held),
                "tuned_word_errors": sum(e for e, _ in errs)})
            ft._log(f"fold {k + 1}/{folds}: {fold_results[-1]['base_word_errors']} -> "
                    f"{fold_results[-1]['tuned_word_errors']} word errors on "
                    f"{len(held)} clips it did not train on")
            _remove_lora(wrapped)
            if cuda:
                torch.cuda.empty_cache()

    curve, steps, wrapped = [], None, []
    if not args.cv_only:
        wrapped, curve, steps, secs = fit(final_train, "", args.seed)
        train_s += secs
        if not folds:
            ft._log("scoring the tuned model on the test clips")
            tuned_hyps = transcribe(scored)

    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None
    if peak_gb is not None:
        ft._log(f"peak GPU memory (torch.cuda.max_memory_allocated): {peak_gb} GB")

    result = ft.compare(base_errors, ft.clip_errors(refs, tuned_hyps), seed=args.seed)
    lo, hi = result["change_ci95_points"]
    ft._log(f"word errors {result['base_wer']:.2%} -> {result['tuned_wer']:.2%} "
            f"({result['base_word_errors']} -> {result['tuned_word_errors']} of {result['words']} words, "
            f"{result['clips']} clips): {result['change_points']:+.1f} points, 95% interval "
            f"{lo:+.1f} to {hi:+.1f}: {result['verdict']}")

    report = {
        "base_key": args.base, "engine": "whisper",
        "base_model": hf_id, "base_wer": result["base_wer"], "tuned_wer": result["tuned_wer"],
        "improved": result["verdict"] == "better", "verdict": result["verdict"],
        "change_points": result["change_points"], "change_ci95_points": result["change_ci95_points"],
        "clips_better": result["clips_better"], "clips_worse": result["clips_worse"],
        "eval": f"{folds}-fold cross-check" if folds else "single split", "folds": folds,
        "method": "lora", "lora_rank": args.lora_rank, "lora_decoder": args.lora_decoder,
        "n_train": len(final_train), "n_test": len(scored),
        "train_minutes": round(ft.minutes(final_train), 2), "test_minutes": round(ft.minutes(scored), 2),
        "test_words": result["words"], "base_word_errors": result["base_word_errors"],
        "tuned_word_errors": result["tuned_word_errors"],
        "steps": steps, "lr": args.lr, "batch_size": args.batch_size, "accumulate": args.accumulate,
        "timestamp_share": TIMESTAMP_SHARE,
        "trainable_params": sizes.get("trainable"), "total_params": sizes.get("total"),
        "peak_vram_gb": peak_gb, "device": args.device, "precision": precision, "seed": args.seed,
        "train_seconds": round(train_s, 1), "loss_curve": curve, "fold_results": fold_results,
        "wer_rule": ft.WER_RULE,
        "transformers_version": transformers.__version__, "torch_version": torch.__version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_clips": [{"id": c.id, "ref": c.text, "base": b, "tuned": t,
                        **({"fold": fold_of[c.id] + 1} if folds else {})}
                       for c, b, t in zip(scored, base_hyps, tuned_hyps)],
    }
    out.mkdir(parents=True, exist_ok=True)
    if args.cv_only:
        report["total_seconds"] = round(time.time() - t_run, 1)
        path = out / f"cv-{args.name}.json"
        ft._write_json_atomic(path, report)
        ft._log(f"wrote {path} (no model saved: --cv-only)")
        return report

    # The saved model: the float16 checkpoint as published, plus each update
    # added in float32 and rounded once. The GPU copy is bfloat16, which would
    # round every weight a second time.
    ft._log("merging the update into the float16 checkpoint and converting it for the Mac")
    deltas = {name + ".weight": (lora.lora_b.detach().float() @ lora.lora_a.detach().float()).cpu()
              * lora.scale for _, _, lora, name in wrapped}
    _remove_lora(wrapped)
    cpu_model = WhisperForConditionalGeneration.from_pretrained(hf_id, dtype=torch.float16)
    state = cpu_model.state_dict()
    for key, delta in deltas.items():
        state[key] = (state[key].float() + delta).to(torch.float16)
    report.update({"mlx_dir": ft.MLX_DIR, "total_seconds": round(time.time() - t_run, 1)})
    staging = Path(tempfile.mkdtemp(prefix=".model-mlx-", dir=out))
    try:
        summary = hf_whisper_to_mlx.convert_model(cpu_model, staging, state=state)
        # The report goes into the version with the weights, and report.json
        # links into it: both change in one switch (voicetrain/publish.py).
        (staging / ft.REPORT).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
        live = out / ft.MLX_DIR
        publish.publish(staging, live)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    ft._log(f"converted for the Mac: {live} ({summary['tensors']} tensors)")
    publish.link(out / ft.REPORT, f"{ft.MLX_DIR}/{ft.REPORT}")
    ft._log(f"wrote {out / ft.REPORT}")
    if result["verdict"] != "better":
        ft._log("the tuned model is NOT clearly better than the base on clips it did not train on "
                f"({result['tuned_wer']:.2%} vs {result['base_wer']:.2%}, {result['verdict']}); "
                "keep using the base and record more")
    return report
