# Train Voxwire on your voice

Speech recognition is trained mostly on native speakers through ordinary
microphones. If you have an accent, or dictate through a throat mic (which
loses the hiss of s, t, k, ch and sh), the base model mishears you more than it
should. Voice training fixes that for you: you read a set of sentences, a GPU
machine fine-tunes Parakeet on your recordings, and Voxwire then uses a model
that knows your voice and your mic.

Nothing here asks you to trust it. Every sentence you record has its text, so
your recordings are also a test set in your voice, through your mic, and
Voxwire uses them three ways:

- **Check which model hears you best** today, before any training
  ([below](#check-which-model-hears-you-best)).
- **Cross-check the training**: every sentence is scored by a model that never
  trained on it, and the report says whether the gain is larger than chance
  ([Read the result](#read-the-result)).
- **Keep learning from use**: a dictation you fix becomes a training clip
  ([Fix a dictation](#fix-a-dictation)).

The whole loop runs from the **Train my voice…** page:

1. read sentences (and add your own words);
2. check which model hears you best;
3. press **Train now**: your GPU machine trains and the model comes back;
4. pick the trained model in the Model menu if the report says it is better;
5. fix dictations as you work, and train again when a few minutes have piled up.

## Record (on the Mac, about 20 minutes)

Open **Train my voice…** from the Voxwire menu (or http://127.0.0.1:8123/train).
The page shows one sentence at a time:

- **Space** starts and stops a take, **S** skips a sentence, **R** records the
  last one again, **P** plays it back.
- It records through the same device, channels and fusion mode as dictation, so
  the model learns exactly what it will hear. Change the mic on the main page.
- Read at your everyday pace, in your normal voice. Careful, slow speech
  teaches the model a voice you don't use.
- A silent take, a mis-press or a take that runs past 30 seconds is refused with
  the reason, and you read the sentence again.
- Your own names and terms (people, projects, jargon) go in the **Your words**
  box on the page, one per line (the file is `voice-data/<profile>/words.txt`).
  Two sentences are added for each. Dictation also spells them your way from
  then on: a heard word that is the term letter for letter, or two heard words
  that are nearly it ("box wire" for "Voxwire"), is written as the term. That
  is a fixed rule, not a model, and it never adds or drops a word
  (`voicetrain/words.py`). Terms under five letters are left alone.

The built-in sentences are in `voxwire/voicetrain/prompts.txt`. They are written
the way dictation should type them (digits for times, money, measurements and
numbers over ten; words for small numbers in ordinary sentences), because the
model learns the text as written.

Recordings stay on your Mac, in `voxwire/voice-data/<profile>/` (git-ignored):
`clips/*.wav` (16 kHz mono) and `manifest.jsonl`. Voxwire sends them nowhere
on its own: they reach a GPU machine only when you press **Train now** (over
SSH, to the one machine you set) or copy them there yourself (below). They are
your voice: keep them like any other personal recording.

Aim for 20-30 minutes. Fewer still works, with a smaller gain; the page shows
your progress and says when you have enough.

### Fix a dictation

Reading prompts is not the only way to add data. The page lists your recent
dictations (since Voxwire started). When one came out wrong, type what you
really said and press **Save**: the audio and your text become a training clip
(`"source": "correction"` in the manifest, with what the model wrote kept as
`"heard"`). When it came out right, save it as it is. These clips are the
words you actually dictate, said the way you say them while working, which is
what the model most needs.

A saved dictation is a recording of real work. It stays in the same git-ignored
profile folder as the prompts, and goes only where you send the profile.

## Check which model hears you best

Before training anything, find out which of the models you already have makes
the fewest mistakes on your voice. Press **Check on my recordings** on the page,
or run:

```sh
cd voxwire && .venv/bin/python -m voicetrain.bench
```

It runs every downloaded model over every recorded sentence on this machine,
the way dictation does, and counts the wrong words (the scoring rule is under
[Read the result](#read-the-result)). For each model it shows the error rate,
the range that rate would likely fall in with a different set of sentences,
and the time per sentence. It recommends switching only when a model beats the
one you use now by more than chance on these sentences; with a few dozen
sentences, gaps of two or three points usually are not. The result is saved as
`voice-data/<profile>/bench.json`.

A model trained on a profile is left out: it has seen these recordings, so its
score here would flatter it. Its cross-check is its score. While such a model is
the one you dictate with, the check suggests no switch: none of the others was
measured against it.

Whisper models retry a hard sentence with random sampling, so one sentence can
come out differently from run to run and move the total by a few words.

## Train on a GPU machine

Recording happens on the Mac. Training happens on a Linux machine with an
NVIDIA GPU (called `<gpu-host>` below): the trainer fine-tunes the original
NeMo version of Parakeet TDT 0.6B v2 on your clips, scores it against the base
model on clips it never trained on, and converts the result to the MLX format
the Mac app runs.

### What you need

- **An NVIDIA GPU with about 11 GB free.** The defaults are sized for a 12 GB
  card (see [Memory](#memory)). A larger card just runs faster.
- **Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/).** No Python 3.12
  installed? `uv venv -p 3.12` downloads one.
- **About 12 GB of disk**: 6.5 GB for the environment (torch + NeMo), 2.4 GB
  for the base model (downloaded on the first run) and 5 GB for the outputs
  (the `.nemo` checkpoint and its MLX conversion, 2.5 GB each).
- **A recorded profile**: aim for 20-30 minutes of speech. The trainer refuses
  fewer than 25 clips (20 to train on in each cross-check run), and warns below
  10 minutes.

### Set up (once)

```sh
git clone https://github.com/66mhz/open-voxwire && cd open-voxwire
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -e ".[train]"
```

The `train` extra is NeMo 2.x (`nemo_toolkit[asr]`, which brings torch and
Lightning) plus `safetensors` and `pyyaml`. It is only for this machine; the
Mac app never needs it.

### Train from the Mac

Name the GPU machine once, on the Mac, and training is one button (**Train
now** on the page) or one command:

```sh
export VOXWIRE_TRAIN_HOST=<gpu-host>                         # what you type after `ssh`
export VOXWIRE_TRAIN_PYTHON=open-voxwire/.venv/bin/python   # the Python set up above
cd voxwire && .venv/bin/python -m voicetrain.remote
```

It sends the trainer's code (so both ends run the same version) and your
manifest and clips over SSH, runs the trainer there, relays its log, and brings
`model-mlx/` and `report.json` back into the profile. The model in use is
replaced only after the new one has arrived whole, in one step (`model-mlx` is a
link to a version folder, with the report inside it, so the model and its
scores always change together), and only by one whose
cross-check says **better**: a run that isn't clearly better than the base
leaves the model you have as it was (you may be dictating with it) and keeps
its report as `last-run.json`. A first model is installed whatever its verdict,
labeled with it, and used only if you pick it. Dictation reloads a model whose
files changed on disk, however they were replaced. One run per profile goes at a
time, on the Mac and on the training machine: a second one (the page and the
command line, say) is refused until the first has finished. A run renews its
lock every two minutes from upload to install (the training machine renews it
too while the trainer waits in a queue or trains, in case the Mac sleeps); a
lock not renewed for an hour is from a run that died, and is cleared. Trainer options go after
`--`, for example `python -m voicetrain.remote -- --steps 60`.

| Setting | Meaning |
|---|---|
| `VOXWIRE_TRAIN_HOST` | The ssh destination: a host alias or `user@host`. Login must work without a prompt (a key); nothing here ever asks for a password. |
| `VOXWIRE_TRAIN_DIR` | A folder on that machine, default `voxwire-train` in the home folder. Each run's copy of the trainer goes in a folder of its own under `<dir>/code/` (removed when the run ends), your clips in `<dir>/profiles/<profile>`, readable by your user only. |
| `VOXWIRE_TRAIN_PYTHON` | The Python there with the `[train]` extra. Default `<dir>/.venv/bin/python`. |
| `VOXWIRE_TRAIN_WRAP` | Optional. A command put in front of the trainer, for a job queue or a GPU lock, for example `srun --gres=gpu:1`. |

The same four keys can live in `voxwire/voice-data/train-host.json`
(`{"host": ..., "dir": ..., "python": ..., "wrap": ...}`), which is what the
menu-bar app reads when it was not started from a shell. That folder is
git-ignored: the machine's name stays on your Mac and never enters the
repository. The page's button can only use the machine configured there; a web
request cannot name another one.

Your clips are your voice. They go to that one machine, over SSH, and nowhere
else; the trainer reads them there and uploads nothing (its only network
traffic is the base model download from Hugging Face).

### Or by hand

```sh
# on the Mac, from the repository root
rsync -a voxwire/voice-data/<profile>/ <gpu-host>:voxwire-train/<profile>/

# on <gpu-host>, in the clone
.venv/bin/python -m voicetrain.finetune ~/voxwire-train/<profile>
```

### What a run does

It prints each stage:

1. **Check the data.** Reads `manifest.jsonl`, checks every clip exists, is
   inside the profile folder and is 16 kHz mono, and stops with the reason if
   anything is off.
2. **Score the base model** on every clip (word error rate), one clip at a
   time, as dictation runs.
3. **Cross-check.** Split the sentences into 5 folds. Five times: fine-tune a
   fresh copy on four folds, and score the fifth. Every sentence ends up scored
   once, by a model that never trained on it.
4. **Compare** base and tuned, sentence by sentence, and decide whether the
   difference is larger than chance ([Read the result](#read-the-result)).
5. **Train the model you will use** on every clip, the same way.
6. **Save and convert**: `model/personal.nemo`, then `model-mlx/` (for the
   Mac), then `report.json`, all inside the profile folder.

Why not just hold some sentences out, as `--folds 0` still does? With a few
minutes of speech, a tenth of it is five or six sentences and about 60 words:
one word is 1.5 points, so a real gain and a lucky one look the same. The
cross-check scores every recorded word, and the saved model still trains on
everything. It costs five short extra runs.

`--cv-only` runs the cross-check alone and writes `cv-<name>.json`, without
training or replacing a model: use it to try a setting. Run it on the training
machine itself; **Train now** and `voicetrain.remote` refuse it, since there is
no model to bring back.

### Defaults, and why

Twenty to thirty minutes of one speaker is very little data for a 600M
parameter model. Trained the wrong way, it memorises the prompts and forgets
general English. The defaults train a small add-on (LoRA) and leave the model
itself as shipped:

| Setting | Default | Why |
|---|---|---|
| Method (`--method`) | `lora`, rank 16 | about 12M new weights next to the encoder's Linear layers; nothing else trains |
| Learning rate (`--lr`) | 3e-4 peak, 10% warm-up, cosine decay | chosen by cross-check (below) |
| Steps (`--steps`) | ~10 passes over your clips, at least 180, at most 600 | the new weights start from zero and need the run |
| Batch (`--batch-size`, `--accumulate`) | 4 clips x 4 accumulated = 16 per step | batch-16 gradients at batch-4 memory |
| Prediction network + joint | frozen | the prediction network is the model's internal language model; training it on a few hundred prompts makes it expect those sentences |
| Tokenizer | kept | outputs stay cased and punctuated, like the base |
| Precision | bf16 mixed on the GPU | half the activation memory; weights stay fp32 |
| SpecAugment, dropout | on, as in the base model | regularisation |
| Train clips over 20 s | skipped | bounds memory; a prompt is one sentence |

BatchNorm statistics and every base weight stay exactly as shipped during
training. Afterwards the LoRA updates are folded into the weights, so the saved
model has the base architecture and converts to MLX like any other.

### What was measured

One speaker with an accent, through a Bluetooth throat mic, 60 sentences (5.4
minutes), all recorded in one afternoon. This is one voice; your own report
is what counts for you.

- **Full fine-tuning made it worse.** Retraining the upper half of the encoder
  took 12 held-out sentences from 10.7% to 13.7% word errors, and the lower
  half to 20.6%. `--method full` is still there for much larger profiles.
- **LoRA helped, and more of it helped more.** Settings were chosen on 45 of
  the sentences by 5-fold cross-check (word errors on sentences left out, of
  467 words; the base model made 63):

  | Steps | 1e-4 | 3e-4 |
  |---|---|---|
  | 30 | 57 | 50 |
  | 90 | 48 | 39 |
  | 180 | not run | 36 |

- **The check on sentences never used for choosing.** The other 15 sentences
  (162 words) were set aside before any setting was tried. A model trained on
  the 45 with the defaults above, scored on those 15:

  | | Words wrong | Rate |
  |---|---|---|
  | Base, on the trainer (NeMo) | 32 | 19.8% |
  | Trained, on the trainer | 8 | 4.9% |
  | Base, on the Mac (MLX) | 28 | 17.3% |
  | Trained, on the Mac | 9 | 5.6% |

  On the Mac the change is 11.7 points, with a 95% interval of 5.8 to 18.4
  points; 9 sentences got better and none got worse.

- **The whole profile, cross-checked.** With the defaults, on all 60 sentences
  (629 words, each scored by a model that did not train on it): 15.1% to 6.5%
  on the trainer, 95 words wrong to 41, a change of 8.6 points with a 95%
  interval of 5.1 to 11.7; 30 sentences better, 4 worse.

Two limits. The 15 sentences were recorded the same afternoon as the 45, so
this says nothing yet about another day, another mic position, or free speech
instead of read prompts; saved dictations ([Fix a dictation](#fix-a-dictation))
are the way to find out. And five settings were tried on 45 of the sentences,
so the cross-check numbers (the first table, and the whole-profile figure) are
a little flattering; the 15-sentence check is the fair one.

### Memory

With `--method lora` (the default) the run needs about 6 GB: 6.0 GB peak
measured on a 12 GB laptop card. A fit of 180 steps takes about 110 seconds
there; a whole run is six fits (five for the cross-check, one for the saved
model), so about 11 minutes for a 60-clip profile, and 13 from pressing **Train
now** to the model being installed on the Mac. The numbers below are for
`--method full`.

`--method full` trains 302M of the model's 618M parameters. Before any
activations, the fp32 weights (2.5 GB), gradients (1.2 GB) and AdamW state
(2.4 GB) take **about 6.1 GB**. bf16 activations at batch 4 add roughly 1-3 GB
depending on clip length, so the expected peak is **about 7-9 GB**. Measured on
a 12 GB card with the defaults: **7.35 GB** peak, 30 steps in 12 seconds (a
short test profile; 20-30 minutes of speech means a few hundred steps, a few
minutes). Every run prints the measured peak (`torch.cuda.max_memory_allocated()`)
at the end and records it as `peak_vram_gb` in `report.json`; it also warns at
the start if the GPU has less free memory than the run needs (another process
holding the card, say).

**No CUDA toolkit needed.** The trainer uses its own PyTorch implementation of
the TDT loss (it matches NeMo's to within 2e-6, gradients included) instead of
NeMo's numba kernel, which compiles at run time and needs a CUDA toolkit
(libNVVM) that matches your driver. It also scores with plain greedy decoding
rather than NeMo's CUDA-graph decoder, which fails on drivers older than the
CUDA version torch was built for. The driver that came with your torch install
is all it needs. One difference: the auxiliary `omega` term of NeMo's TDT loss
(a small regulariser) is left out.

If it runs out of memory, `--batch-size 2 --accumulate 8` keeps the same
effective batch with less activation memory. With `--method full`,
`--freeze-layers 16` trains fewer layers and `--freeze-layers 0` trains the
whole encoder, which needs about 12-13 GB; LoRA refuses both options.

There is no activation checkpointing: NeMo's Conformer encoder has no switch
for it, and it would barely help, since the budget here is weights and
optimizer state rather than activations.

### All options

```
python -m voicetrain.finetune PROFILE_DIR
  --base parakeet-v2      a base from stt/models.py TRAIN_BASES, or a .nemo file
  --name personal         writes model/<name>.nemo
  --folds 5               cross-check folds; 0 = the manifest's single train/test split
  --cv-only               cross-check only: write cv-<name>.json, save no model
  --method lora           lora, or full (retrain the upper encoder layers)
  --lora-rank 16          size of the LoRA update
  --steps N               optimizer steps (default: ~10 epochs, 180-600 for lora, 30-600 for full)
  --lr 3e-4               peak learning rate (3e-5 for --method full)
  --batch-size 4          clips per forward pass
  --accumulate 4          batches per optimizer step
  --freeze-layers 12      freeze the lower N encoder layers (0 trains all 24)
  --train-decoder         also train the prediction network and joint
  --device cuda           cuda, or cpu for a smoke test
  --precision auto        bf16-mixed on a GPU that supports it, else 32
  --workers 2             data-loader workers
  --seed 0
  --lora-decoder          Whisper only: LoRA on the decoder too (off; see below)
  --no-grad-checkpoint    Whisper only: keep activations (faster; does not fit 12 GB)
```

`--base whisper-large-v3` sets its own defaults for `--lr` (3e-4), `--batch-size`
(4), `--accumulate` (2) and the step count (at least 120); `--method full`,
`--freeze-layers` and `--train-decoder` are Parakeet's.

### Smoke test without a GPU

```sh
.venv/bin/python -m voicetrain.finetune ~/voxwire-train/<profile> --device cpu --steps 5
```

This runs every stage on the CPU in about a minute after the base model has
downloaded, and writes a real `report.json` and `model-mlx/`. It proves the
pipeline, not the model: NeMo's TDT loss is CUDA-only, so on the CPU the
trainer swaps in a plain-PyTorch version of the same loss (checked against
NeMo's own reference implementation; it leaves out TDT's small auxiliary
`omega` term). Never train for real on the CPU. Set `CUDA_VISIBLE_DEVICES=` to
keep a smoke test off a GPU that something else is using.

## Train Whisper large-v3 instead

Parakeet is the default: it is fast (about 0.08 s a sentence on an M-series
Mac) and trains in about 15 minutes. Whisper large-v3 is the most accurate stock
model on many voices, so the same loop trains it too. Pick **Whisper large-v3**
next to **Train now**, or:

```sh
cd voxwire && .venv/bin/python -m voicetrain.remote --base whisper-large-v3
# or on the GPU machine itself
.venv/bin/python -m voicetrain.finetune ~/voxwire-train/<profile> --base whisper-large-v3
```

Everything you see is the same as for Parakeet: the cross-check, the verdict,
the report, the Model menu row (**Whisper large-v3, trained on your voice**).
What differs:

- **The library.** `voicetrain/whisper_train.py` trains the Hugging Face
  (`transformers`) copy of the model, which the `[train]` extra installs, and
  `voicetrain/hf_whisper_to_mlx.py` converts it for mlx-whisper. Converting the
  stock large-v3 this way gives the published MLX model bit for bit (all 1259
  tensors).
- **Where it goes.** `voice-data/<profile>/whisper-large-v3/` (`model-mlx/`,
  `report.json`), beside the Parakeet model, never over it.
- **What trains.** LoRA (rank 16) on every Linear in the encoder's 32 layers,
  as for Parakeet; the decoder is Whisper's language model and stays as
  shipped. Half the training examples carry timestamps and half don't, because
  dictation on the Mac decodes with timestamps and OpenAI trained Whisper on
  both forms.
- **Scoring** runs the way dictation does: one clip at a time, greedy, with
  timestamps, the language left for the model to detect.
- **Cost.** Whisper encodes a 30-second window whatever the clip's length, so a
  step costs the same for every sentence: about 2.2 s for 8 clips on a 12 GB
  laptop card, 4.3 GB peak with activation checkpointing (without it, batch 4
  does not fit in 12 GB). A 5-fold run on 45 clips took 22 minutes. On the Mac
  a sentence takes about 0.57 s, seven times Parakeet. It also needs about 6.5 GB
  more disk on the GPU machine (the base model and the converted output) and
  3.1 GB on the Mac.

### What was measured (Whisper)

The same voice, the same 60 sentences and the same split as for Parakeet.
Settings were chosen on the 45 sentences by 5-fold cross-check (467 words; the
base made 63 errors), 120 steps each:

| Setting | Word errors |
|---|---|
| LoRA, rate 1e-4 | 46 (not a clear gain) |
| LoRA, rate 3e-4 | 36 (better: 16 sentences better, 5 worse) |
| LoRA on the decoder too, rate 3e-4 | 42 |

The 15 sentences never used for choosing (162 words), with a model trained on
the 45 at the chosen setting, scored on the Mac by mlx-whisper:

| | Words wrong | Rate |
|---|---|---|
| Whisper large-v3, stock | 17 | 10.5% |
| Whisper large-v3, trained | 8 | 4.9% |
| Parakeet, trained (above) | 9 | 5.6% |

5 sentences got better and 1 worse. The trainer's own score on the same 15 was
18 to 8. On this voice the two trained models are level, and Parakeet is seven
times faster, so it stays the default; the limits under
[What was measured](#what-was-measured) apply here too.

The whole profile, cross-checked: at the chosen setting, on all 60 sentences
(629 words, each scored by a model that did not train on it), 12.9% to 6.0% on
the trainer, 81 words wrong to 38, a change of 6.8 points with a 95% interval
of 3.5 to 10.2; 25 sentences better, 5 worse.

## Read the result

The page shows it under **Train on your voice**: the error rate before and
after, a verdict, and every sentence that changed. The same numbers are in
`report.json` in the profile folder:

| Field | Meaning |
|---|---|
| `base_wer`, `tuned_wer` | word error rate before and after (0.05 = 5%), on clips the scoring model never trained on |
| `verdict` | `better`, `unclear` or `worse`: is the change larger than chance? (below) |
| `improved` | `true` only when the verdict is `better`. Otherwise keep the base. |
| `change_points`, `change_ci95_points` | the change in percentage points (negative = fewer errors) and its 95% interval |
| `clips_better`, `clips_worse` | sentences with fewer / more errors after training |
| `base_word_errors`, `tuned_word_errors`, `test_words` | the counts behind the two rates |
| `eval`, `folds`, `fold_results` | how it was scored, and each fold's counts |
| `n_train`, `n_test`, `train_minutes`, `test_minutes` | clips the saved model trained on, and clips scored |
| `steps`, `lr`, `batch_size`, `accumulate`, `method`, `lora_rank` | the run's settings |
| `loss_curve` | `[step, mean loss]` every 10% of the final run; it should drift down, not jump |
| `peak_vram_gb`, `est_static_vram_gb` | measured peak GPU memory, and the estimate before activations |
| `test_clips` | every scored sentence with what the base and the tuned model wrote, and its fold |
| `base_model`, `created`, `nemo_version`, `torch_version`, `device`, `precision`, `seed` | provenance |

**The verdict.** A few sentences carry most of the errors, so a different set
of sentences would give a different number. To see how different, the trainer
resamples the scored clips 2,000 times (a paired bootstrap: each resample
scores both models on the same clips) and keeps the middle 95% of the
before/after differences. If that whole interval is below zero the verdict is
`better`; if it is all above, `worse`; if it straddles zero, `unclear`: the
change is within what chance alone would produce, however good the headline
number looks. An `unclear` model is not broken. It means: record more, then
train again.

**What the cross-check measures.** The scored models trained on four fifths of
your clips; the saved model trained on all of them, so if anything it is a
little better than its score. The score comes from the trainer's own inference
(NeMo, on the GPU machine). The Mac runs the same weights through MLX, whose
audio front end differs slightly, so the same clip can come out with a word
different. Compare models on the Mac with the check above, and judge the
training by the cross-check.

**How the word error rate is computed.** Both models are scored by one rule,
the same as [the fusion eval](fusion-eval.md): lowercase both texts, straighten
curly apostrophes, split words at hyphens, dashes and slashes, drop every other
character except a-z, 0-9 and apostrophes, then drop the apostrophes. So
"Stash the changes." and "stash the changes" match, and "don't" matches "dont".
The rate is corpus-level: word edits (substitutions + deletions + insertions)
summed over all scored clips, divided by the reference words summed over the
same clips. Both models transcribe with NeMo's default greedy decoding in fp32,
one clip at a time.

**Numbers are spelled out before comparing**, so "at 3:30" and "at three
thirty" score the same, as do "$75.60" and "seventy-five dollars and sixty
cents", "406" and "four hundred and six", "March 21" and "March twenty-first".
The rate measures what the model heard, not how it formats numbers. The model
does learn your sentences' number style (that's what it types afterwards); read
`test_clips` to see both.

## Use it on the Mac

**Train now** (or `voicetrain.remote`) installs the model for you. If you
trained by hand, copy the converted model and its report back into the profile:

```sh
# on the Mac, from the repository root
rsync -a <gpu-host>:voxwire-train/<profile>/model-mlx/ voxwire/voice-data/<profile>/model-mlx/
rsync -a <gpu-host>:voxwire-train/<profile>/report.json voxwire/voice-data/<profile>/
```

Voxwire picks it up without a restart: open the **Model** menu (or the web
page's model list) and choose **Parakeet TDT 0.6B v2, trained on your voice**.
Its label shows the cross-checked word error rates, before and after, and says
so when the gain is not clear yet or the model is no better than the base; in
either case stay on the base model.

`model-mlx/` holds `config.json` and `model.safetensors`, the same layout as
the public MLX Parakeet models. To use it outside Voxwire, parakeet-mlx loads it
with:

```python
from parakeet_mlx import from_pretrained

model = from_pretrained("/absolute/path/to/voxwire/voice-data/<profile>/model-mlx")
print(model.transcribe("clip.wav").text)
```

Pass an absolute path. `from_pretrained` tries Hugging Face first and falls
back to a local folder only when that fails; a relative path such as
`voice-data/me/model-mlx` is a valid-looking repository id, so it would be
looked up online first.

## Convert a checkpoint by hand

The trainer converts automatically. To convert any NeMo Parakeet TDT `.nemo`
yourself (it needs torch, `safetensors` and `pyyaml`, not MLX, so it runs on the
GPU machine):

```sh
python -m voicetrain.nemo_to_mlx model/personal.nemo model-mlx/
```

`config.json` is the checkpoint's `model_config.yaml` as JSON (parakeet-mlx
reads the architecture and the token list from it). The weights are renamed and
re-laid-out for MLX: the preprocessor's filterbank buffers and BatchNorm step
counters are dropped, each LSTM layer's two biases are summed into one, and
convolution weights move their input channels last.

Checked on the base model: converting NVIDIA's `parakeet-tdt-0.6b-v2.nemo`
gives the same 697 tensors as the public `mlx-community` conversion, every one
bit-identical, and an identical `config.json`; parakeet-mlx transcribes test
clips identically with both.
