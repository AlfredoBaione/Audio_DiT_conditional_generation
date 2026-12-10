# Conditioned Audio DiT

Generates music and sound that follows a set of **controls**: a melody line, a loudness curve,
harmony, rhythm, MIDI notes, a text or an image. The controls can be drawn by hand or extracted
from an existing recording, so you can, for example, keep the melody and dynamics of a piece and
let the model choose the sound.

The model is a **Diffusion Transformer (DiT)** trained with **Rectified Flow**. It does not work on
the waveform but on the latents of an audio codec (DAC at 44.1 kHz or EnCodec at 32 kHz), which
have 512 (DAC) or 640 (EnCodec) times fewer time steps than the audio, so 10 s clips are cheap to train on.

What a trained model can do:

| Mode | What it does | Typical use |
|---|---|---|
| `generate` | a new clip from the controls only | composing from a melody or a loudness curve |
| `edit` | re-generates an existing file, keeping part of it | changing the timbre of a recording, keeping its shape |
| `inpaint` | re-generates only a time span, the rest stays as it is | replacing a bar, filling a gap, continuing a clip |

---

## How it works, in three steps

```bash
# 1) audio -> codec latents + controls (once per dataset)
python preprocess_stream.py <SRC> <OUT> --device cuda --codec encodec \
    --conditions f0,energy,chroma --chunk_duration 10

# 2) training
python training_cond.py paths.dataset_root=<OUT>/latents paths.condition_root=<OUT>/conditions \
    'conditioning.enabled_frame=[f0,energy]' model.kind=B

# 3) generation from a checkpoint
python sampling_cond.py <ckpt> generate --condition_wav reference.wav --output out/
```

The train / validation / test split is decided once, at step 1, over the source files (all the
chunks of one file stay in the same split), and written to `<OUT>/splits.json`. Training and test
only read it, so a test set never leaks into training.

---

## The controls (conditions)

**Frame conditions** have one value per latent frame: they say *what happens when*.

| Name | What it is | Extracted with | Useful for |
|---|---|---|---|
| `f0` | pitch of the main melody, plus voiced / unvoiced | CREPE | imposing a melody |
| `energy` | loudness curve (A-weighted) | RMS of the spectrum | dynamics: crescendos, accents, silences |
| `chroma` | energy of the 12 pitch classes | spectrum | harmony and colour, including overtones |
| `chord` | which pitch classes belong to the chord | crema (ported to PyTorch) | harmony only, without melody and drums |
| `rhythm` | beats and downbeats | beat_this | tempo and metre |
| `midi` | notes and drums, from the dataset's own MIDI file | (not extracted, read) | exact note-level control |

**Global conditions** are one vector for the whole clip: they say *what it sounds like*.

| Name | What it is | Useful for |
|---|---|---|
| `text` | CLAP embedding of a label or a description | choosing the instrument or the style ("piano", "drum") |
| `image` | CLIP embedding of an image | cross-modal experiments (image -> sound) |

Any subset can be used. With none, the same code trains an **unconditional** model.

During training each condition is sometimes dropped (replaced by a null value). This is what
allows **classifier-free guidance** at generation time: the model is run with and without the
controls, and the difference is amplified by `guidance_scale` to make it follow them more closely.

---

## Model sizes

| `model.kind` | blocks | width | heads | parameters |
|---|---|---|---|---|
| `S` | 6 | 512 | 8 | 36 M |
| `B` | 12 | 768 | 12 | 158 M |
| `G` | 18 | 1024 | 16 | 419 M |
| `L` | 24 | 1024 | 16 | 558 M |
| `XL` | 28 | 1152 | 18 | 823 M |

Parameters are for DAC without conditions; conditions, cross-attention and inpainting add a few
percent. On `XL` with EnCodec and 10 s clips, weights + optimizer take about 16 GiB and every sample
of the batch about 2.2 GiB more: on a 24 GB GPU, batch 2 or 3.

Start with `S` to check that a dataset and a set of controls work; move to `L` or `XL` for results.

---

## Configuration

Everything is in `configs/training_cond_default.yaml`. Any key can be changed on the command line,
e.g. `model.kind=XL training.lr=5e-5`. Only the keys you are likely to change are listed here.

### Model — `model.*`

| Key | Default | What it is for |
|---|---|---|
| `kind` | `S` | the size (table above) |
| `frame_reinject_every` | `1` | `0`: the frame controls enter only at the input. `N`: they are added again every N blocks. Re-injecting makes the model follow them more closely, at almost no cost |
| `text_conditioning` | `ada` | `ada`: the text is one vector for the whole clip. `cross_att`: the text is read word by word through cross-attention (more precise with long descriptions). `all`: both |
| `attention` | `standard` | `differential`: two attention maps subtracted, which removes attention spread uniformly over the clip. More parameters |
| `qk_norm` | `true` | keeps the attention stable in long trainings (without it an XL run collapsed after 380k steps) |
| `adaln` | `per_block` | how time and global controls modulate the blocks: `per_block` (one modulation per block, as in DiT) or `shared` (one for all, about 25% fewer parameters) |
| `drop` | `0.0` | dropout in the feed-forward layers, against overfitting on small datasets |
| `memory_tokens` | `0` | extra learned tokens that every frame can attend to |
| `gated_attention`, `cross_adaln`, `init` | off | options taken from MusicBox, to compare the two projects on the same code |

### Training — `training.*`

| Key | Default | What it is for |
|---|---|---|
| `num_steps` | 1M | length of the run |
| `optimizer` | `adamw` | `muon`: Muon on the weight matrices, AdamW on the rest |
| `lr`, `lr_schedule` | 1e-4, `inverse_power` | learning rate and how it decays (`cosine`, `constant` also available) |
| `use_amp` | `false` | `bf16` or `fp16`: about half the memory and faster on recent GPUs |
| `grad_checkpointing` | `false` | recomputes activations in the backward pass: less memory, one more forward pass per step. To fit a bigger batch or model |
| `use_ema`, `ema_decay` | `true`, 0.9999 | an averaged copy of the weights, used for generation; usually better than the raw weights |
| `t_sampler` | `uniform` | which noise levels the training sees most. `truncated_logit` (Stable Audio) spends more time where the overall content of the clip is decided |
| `ot_coupling` | `false` | pairs each clip with the closest noise in the batch, to make the generation paths straighter |
| `inpainting` | `false` | also trains the model to regenerate a span given the rest of the clip. Needed for the `inpaint` mode |
| `grad_clip`, `weight_decay` | off | the usual stabilisers |

### Data — `data.*`

| Key | Default | What it is for |
|---|---|---|
| `train_batch_size` | 8 | batch **per GPU** |
| `grad_accum` | 1 | accumulates gradients over several batches: a large effective batch on small GPUs. Effective batch = `train_batch_size x grad_accum x GPUs` |
| `normalize_latents` | `true` | scales every latent channel to mean 0, std 1; helps the training |
| `num_workers` | 4 | data loading processes (`0` on Windows) |

### Conditioning — `conditioning.*`

| Key | Default | What it is for |
|---|---|---|
| `enabled_frame` | `[f0]` | which frame controls the model uses |
| `enabled_global` | `[]` | `text`, `image` |
| `p_drop_all`, `p_drop_frame`, `p_drop_global` | 0.10, 0.05, 0.05 | how often controls are dropped in training; needed for guidance |
| `guidance_scale` | 3.0 | how strongly the controls are followed at generation; above ~5, artefacts |
| `text_source` | `label` | what the text slot receives: the label of the file, its description (`text`), or the CLAP embedding of the audio itself (`audio`) |

### Generation and evaluation — `sampling.*`, `metrics.*`, `intervals.*`

| Key | Default | What it is for |
|---|---|---|
| `sampling.euler_steps` | 100 | steps of the generations made during training. More = better, slower |
| `sampling.t_schedule` | `uniform` | where the steps go; `logsnr_uniform` puts more of them near pure noise |
| `sampling.guidance_type` | `cfg` | `apg` (or `mix`) is meant to reduce the over-saturation of strong guidance |
| `sampling.n_metrics_samples` | 512 | how many clips are generated to compute the metrics |
| `metrics.enabled` | FD, KL, FAD | distance between generated and real audio (lower = closer) |
| `metrics.influence_family` | ours | how well each control is followed: our measures or `mir_influence_metrics` (mir_eval's standard ones) |
| `intervals.val`, `.audio`, `.metrics`, `.ckpt` | 1k, 25k, 50k, 50k | how often validation, audio examples, metrics and checkpoints are written |

### Fine-tuning — `lora.*`

`lora.adapter=lora` (or `dora-rows`) freezes a trained model (`paths.init_from`) and trains only
small adapters on a new dataset. Useful to adapt a large model to a small corpus (a composer's own
recordings, a new instrument) in a few thousand steps, without retraining it.

---

## What you see during training (TensorBoard)

- **Losses**: training, validation, and validation of the EMA weights.
- **Metrics**: FD / KL in the codec's latent space, FAD with VGGish, each with and without controls.
- **Condition_influence table** (Text tab): for every control, how close the generated audio is
  to the control it was given, with the control and without it. The difference shows whether the
  model really uses that control.
- **Audio**: for some validation clips, the original, the controls extracted from it and what the
  model generated from them. **Probe** clips (synthetic scales, crescendos, chords, click tracks)
  check each control on unambiguous material.

---

## Generation and test

```bash
# generate from the controls of a reference file
python sampling_cond.py <ckpt> generate --condition_wav reference.wav --label piano \
    --guidance 3.0 --steps 100 --output out/

# change an existing file; --strength from 0 (unchanged) to 1 (all new)
python sampling_cond.py <ckpt> edit --source in.wav --condition_wav reference.wav \
    --strength 0.4 --output out/

# regenerate 1.5-3.0 s, the rest unchanged (checkpoint trained with training.inpainting)
python sampling_cond.py <ckpt> inpaint --source in.wav --inpaint_start 1.5 --inpaint_end 3.0 \
    --output out/

# metrics of a checkpoint on the test split
python test_cond.py --ckpt runs/<run>/checkpoints/best_model_step<N>.pt
```

The checkpoint carries its config: codec, size and controls are read from it.

---

## Several GPUs and IRCAM servers

On IRCAM servers every script goes through a GPU lock:

```bash
python launch_training_cond.py --num-gpus 3 [overrides]          # training
python launch_test_cond.py --num-gpus 3 --ckpt <ckpt>              # test
python_gpu_lock -n 2 -- python preprocess_stream.py ... --num_gpus 2   # preprocessing
```

With N GPUs one process runs per GPU (DistributedDataParallel); `train_batch_size` stays per GPU.
A checkpoint can be resumed with any number of GPUs:
`--resume runs/<run>/checkpoints/checkpoint_step<N>.pt`.

Set `paths.runs_dir` and `paths.cache_dir` to the machine's data disk
(`/data/anasynth_nonbp/<login>/...`), not to the home.

---

## Installation

```bash
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu121  # your CUDA
pip install -r requirements.txt
pip install "beat_this @ git+https://github.com/CPJKU/beat_this.git"   # only for rhythm
```

`ffmpeg` is needed only for `--acoustic_rules` (silence trimming and loudness normalisation at
preprocessing).

---

## Files

| File | Role |
|---|---|
| `preprocess_stream.py` | audio -> latents + controls + split |
| `conditions.py`, `crema_chord.py`, `midi_transcriber.py` | the control extractors |
| `network_cond.py` | the DiT |
| `training_cond.py`, `launch_training_cond.py` | training (one GPU / several GPUs on IRCAM) |
| `sampling_cond.py` | generate, edit, inpaint |
| `test_cond.py`, `launch_test_cond.py` | test of a checkpoint |
| `metrics.py`, `condition_metrics.py`, `probe_conditions.py` | metrics and probe stimuli |
| `lora.py`, `muon.py` | LoRA adapters, Muon optimizer |
| `audio_dataset_cond.py`, `dataset_utils.py`, `extract_conditions.py` | dataset, split, adding a control to an existing dataset |
| `configs/` | default configs of preprocessing, training and test |
| `test_functions/` | unit tests |
