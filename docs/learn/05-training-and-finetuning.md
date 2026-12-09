# 5. Training and fine-tuning

## 5.1 One training step (`training/train.py: Trainer.train_step`)

GAN training alternates two updates on every batch:

```mermaid
sequenceDiagram
    participant G as Generator (SynthesizerTrn)
    participant D as Discriminators (MPD + S)
    Note over G: forward: encoders, flow, MAS, decode a 32-frame window → y_hat
    G->>D: y (real window), y_hat.detach()
    Note over D: loss_D = Σ(1−D(y))² + D(y_hat)²  → backward → step opt_D
    G->>D: y, y_hat (with gradient)
    Note over G: loss_G = adv + feature-matching + 45·mel + duration + KL → backward → step opt_G
```

- **Detach for the D step:** the discriminator must not push gradients into the generator.
- The generator step re-runs D on `y_hat` *with* gradients, so the adversarial and
  feature-matching losses reach the generator.
- Clip gradients only to **log** the norm (`clip_grad_norm_(…, 1e6)`). A spike in `grad/g` is
  an early warning of instability.

## 5.2 Optimization settings (`training/configs/base.yaml`)

| Setting | Value | Why |
|---|---|---|
| Optimizer | AdamW, betas (0.8, 0.99), eps 1e-9 | HiFi-GAN/VITS defaults. Lower β1 reacts faster, which suits GANs |
| Learning rate | 2e-4 | Same for G and D |
| Schedule | ExponentialLR, ×0.999875 per **epoch** | Slow decay over thousands of epochs |
| Batch size | 16 (T4: 8, A100: 32) | Limited by GPU memory, mostly because of the discriminators |
| Segment | 8,192 samples (32 frames) | Decoder window. Larger costs memory and gains slightly more context |

## 5.3 Mixed precision

| Mode | When | Notes |
|---|---|---|
| **bf16** | Ampere and newer (A100, L4) | Same exponent range as fp32, so no loss scaling is needed. Kural's default on these GPUs |
| **fp16** + `GradScaler` | T4 / older GPUs | Small gradients underflow in fp16. The scaler multiplies the loss, then unscales before the step |
| fp32 | CPU, debugging | Slow but simplest |

Numerically sensitive parts stay in fp32 even under autocast: the KL, the MAS likelihoods
(`.float()`), and the spectrograms.

## 5.4 Data loading

- **Bucketing** (`dataset.py: BucketBatchSampler`): shuffle, cut into large buckets, sort each
  bucket by length, form batches, then shuffle the batches. Similar lengths mean less padding,
  so less wasted compute, while still being random across epochs.
- **Phonemize once at dataset construction**, using the exact same frontend as the package.
- **Spectrograms on the fly** from the waveform. This is cheap and avoids stale caches when STFT
  settings change.
- **Copy data to local disk on Colab.** Reading thousands of small WAVs from Google Drive is
  very slow.

## 5.5 Checkpointing for unreliable machines (`training/checkpoint.py`)

Colab sessions disconnect. The design:
- **Save everything:** G and D weights, **both optimizers, both schedulers, the AMP scaler**,
  step, epoch and config. Restoring only the weights resets Adam's moment estimates and causes a
  loss spike.
- **Atomic writes:** write `ckpt_N.pt.tmp`, then `os.replace` it to `ckpt_N.pt`. A disconnect
  in the middle of a write never corrupts the latest checkpoint.
- **Rotation:** keep the newest *k* checkpoints.
- **Auto-resume:** rerunning the same command finds the newest checkpoint and continues.
  This is tested in `tests/training/test_train_smoke.py`.

## 5.6 What a healthy run looks like

| Phase (roughly) | Steps | What you hear and see |
|---|---|---|
| Alignment forms | 0–20k | The attention/path becomes a diagonal. Eval audio goes from noise to "speech-like babble" |
| Intelligible | 20k–80k | Words become understandable. `loss/mel` falls steadily |
| Natural | 80k–300k | Prosody and timbre sharpen, buzz disappears |
| Plateau | — | Eval audio stops improving. Pick checkpoints **by listening**, not by loss |

**GAN losses don't decrease monotonically.** D and G are adversaries, so `loss/d` and
`loss/g_adv` oscillate. Watch `loss/mel` (main quality proxy), `loss/dur`, `loss/kl`, and above
all **the eval audio**. Kural logs four fixed sentences (Tamil, English, code-switched, Tanglish)
to TensorBoard at every evaluation.

## 5.7 Failure modes and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| Babble, no words, after 50k+ steps | Alignment never formed: transcript/audio mismatch, very long utterances, or wrong sample rate | Check `qc_report`, filter utterances over 15 s, verify the manifest `sr`, listen to random samples next to their text |
| Words skipped or repeated | Durations wrong for rare tokens | More data with those phones (coverage), check frontend output for those words |
| One language sounds accented | Language ids wrong, or not enough data in that language | `--phonemes` to verify the tags, rebalance the data mix |
| Metallic or buzzy | Early training, or discriminator too weak or strong | Train longer, check for clipped training audio, keep the default loss weights |
| Muffled / over-smooth | Mel loss dominating, noisy data, or low `noise_scale` | Clean data, a higher `noise_scale` at inference |
| Robotic, monotone | Deterministic durations plus a flat prior sample | Raise `noise_scale`; consider the stochastic duration predictor |
| Loss becomes NaN | fp16 overflow, or a bad utterance (silence, empty text) | Use bf16, check `grad/*`, filter by phoneme count and duration |
| Mispronounces a specific word | Frontend / G2P, not the model | Fix the lexicon or rule, **no retraining needed** for future inputs |
| Voice drifts between sessions | Recording inconsistency | Anchor sentences; compare speaker embeddings per session |

## 5.8 Fine-tuning vs training from scratch

**Fine-tuning** means starting from weights trained on other data, then continuing on your data.
It converges faster and needs less data, because the network already knows "how speech works".

### Warm start in Kural (`--init-from`, `checkpoint.load_matching`)

Kural copies every tensor whose **name and shape** match:

```bash
python -m training.train --config training/configs/base.yaml --run-dir runs/full \
    --init-from runs/pilot/ckpt_60000.pt
```

Typical uses:
1. **Pilot → full:** train on the 1 h pilot, then warm-start the full 15 h run.
2. **More sessions:** continue from the last model when new recordings arrive.
3. **New symbols:** if the inventory grows, the embedding shape changes. Those rows are skipped
   (re-initialized) and everything else transfers.

### Fine-tuning recipes by model family

| Family | Typical method | Data for a new voice | Notes |
|---|---|---|---|
| **VITS** (Kural, Piper, Coqui) | Full fine-tune of all weights, lower LR (e.g. 1e-4 → 5e-5) | 1–5 h for a new voice in a known language | **New language:** extend the phoneme embedding table and initialize new rows from the closest existing phones; add language embeddings |
| **Multi-speaker VITS / YourTTS** | Train a new speaker embedding, optionally the decoder | 10–60 min | Adaptation instead of full training |
| **XTTS / F5-TTS / IndicF5** | Zero-shot from a reference clip; or fine-tune on 1–10 h for better similarity | 6–30 s zero-shot | Check the license (Kural's reason for not using them) |
| **Codec LMs** (Orpheus, svara-TTS) | **LoRA** adapters on the LLM backbone | 1–10 h | Parameter-efficient: train small rank-*r* matrices and freeze the 3B base |
| **Parler-TTS** | Fine-tune on (text, description, audio) | Hours | Voice is controlled by a natural-language description |

### Key fine-tuning concepts

- **Catastrophic forgetting:** training only on new data erases old abilities (e.g. English
  quality degrades while learning Tamil). Mitigate with **data replay** (mix in some original
  data), a lower LR, or fewer steps.
- **Freezing layers:** with very little data, freeze the text encoder or flow and train only
  the decoder or speaker embedding. That reduces overfitting.
- **Learning rate:** fine-tuning LRs are typically 2–10× lower than from-scratch LRs.
- **LoRA (Low-Rank Adaptation):** replace a weight update ΔW with `B·A`, where A and B are thin
  (rank 8–64). Only those train, so a 3B model adapts on one GPU.
- **Overfitting signals:** training mel loss keeps falling while val audio gets worse or the
  duration loss rises. Use early stopping chosen by listening.
- **Vocabulary extension:** when adding a script or language, new token embeddings start
  random. Initializing them from the nearest existing phone (e.g. Tamil `t̪` from English `t`)
  speeds convergence.

## 5.9 Compute planning

| Item | Estimate |
|---|---|
| Base Kural-VITS, A100 | roughly 4–6 steps/s at batch 16–32 |
| Good 15 h voice | 150k–300k steps ≈ 10–30 A100 hours ≈ 3–6 Colab Pro sessions |
| T4 | roughly 3× slower; use batch 8 and fp16 |
| CPU | Only the tiny config, for smoke tests |

Always run the **smoke tests first**: a dataloader epoch, overfitting 10 utterances, and a kill
and resume. They catch most bugs in minutes instead of after a wasted GPU day.

## 5.10 Experiment hygiene

- One change per experiment. Log the git SHA, config hash, data manifest hash and metrics.
- Keep checkpoints from every stage (pilot, Tamil-only, bilingual, code-switched).
- Fix seeds (`seed_everything`) so differences come from your change, not from luck.
- Compare checkpoints with the **same frozen eval set** and blind listening (chapter 6).
