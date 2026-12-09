# 4. Inside VITS (Kural-VITS)

**VITS** (*Variational Inference with adversarial learning for end-to-end Text-to-Speech*, Kim,
Kong & Son, ICML 2021) generates waveforms directly from phonemes in one network. It combines
four ideas:

| Idea | Borrowed from | What it solves |
|---|---|---|
| **Variational autoencoder (VAE)** | Kingma & Welling 2014 | Learn a latent speech representation instead of hand-designing mels |
| **Normalizing flow prior** | Glow-TTS (2020) | Make the text-conditioned prior expressive enough to match real speech |
| **Monotonic Alignment Search (MAS)** | Glow-TTS | Learn which phoneme maps to which frames, with no external aligner |
| **Adversarial training (GAN)** | HiFi-GAN (2020) | Sharp, realistic waveforms instead of blurry averages |

Code: `training/models/vits/`. The orchestration is in `synthesizer.py`.

## 4.1 The two paths

```mermaid
flowchart TB
    subgraph TRAIN[Training path]
        X1[phoneme ids + lang ids] --> TE1[Text encoder] --> MP1[m_p, logs_p per token]
        S[linear spectrogram] --> PE[Posterior encoder] --> Z[z ~ q z given x]
        Z --> FL[Flow f] --> ZP[z_p]
        ZP --> MAS[MAS: best monotonic alignment]
        MP1 --> MAS
        MAS --> DUR[durations → train duration predictor]
        MAS --> KL[KL loss]
        Z --> SL[random window slice] --> DEC1[HiFi-GAN decoder] --> W1[waveform segment]
        W1 --> D[Discriminators] & MEL[mel L1 loss]
    end
    subgraph INFER[Inference path]
        X2[phoneme ids + lang ids] --> TE2[Text encoder] --> DP[Duration predictor] --> EXP[expand m_p, logs_p by durations]
        EXP --> SAMP[z_p = m_p + ε·σ_p·noise_scale] --> FINV[Flow f⁻¹] --> DEC2[HiFi-GAN decoder] --> W2[waveform]
    end
```

The **posterior encoder, MAS and discriminators exist only for training.** The ONNX export
contains just the text encoder, duration predictor, inverse flow and decoder (chapter 7).

## 4.2 The VAE view (why there is a KL term)

We want to model `p(x | c)`, the speech `x` given text `c`. VITS introduces a latent `z` and
maximizes the **evidence lower bound (ELBO)**:

```
log p(x|c) ≥  E_q(z|x)[ log p(x|z) ]   −   KL( q(z|x) ‖ p(z|c) )
              ─────────────────────────     ─────────────────────
              reconstruction                prior matching
              (mel L1 loss)                 (KL loss)
```

- **Posterior `q(z|x)`.** The *posterior encoder* sees the real audio (linear spectrogram) and
  outputs a Gaussian per frame. It knows exactly how this utterance sounded.
- **Prior `p(z|c)`.** The *text encoder* sees only the text and must predict a distribution that
  covers what the posterior produces. At inference time we only have the prior.
- **Decoder `p(x|z)`.** HiFi-GAN turns `z` into a waveform. Reconstruction is measured as L1
  between mel spectrograms of real and generated audio (equivalent to a Laplace likelihood),
  weighted ×45.

The KL loss pulls the prior and posterior together. That is how text learns to produce the
latents that audio produces.

## 4.3 Text encoder (`encoders.py: TextEncoder`, `attentions.py`)

```
h = (phoneme_embedding[x] + language_embedding[lang]) · √hidden     # [B, T_x, 192]
h = TransformerEncoder(h)          # 6 layers, 2 heads, relative position attention
m_p, logs_p = Conv1x1(h).split()   # prior mean and log-std per token, [B, 192, T_x] each
```

- **Kural's key modification is the per-phoneme language embedding.** Original multilingual VITS
  adds one language id per *sentence*. Kural adds it per *token*, so the encoder knows that
  "meeting" inside a Tamil sentence is English. Code-switching becomes a first-class input.
- **Relative position attention** (window ±4) gives each token an embedding for "how far away"
  every other token is, rather than an absolute position. That generalizes to sentences longer
  than those seen in training. Kural's version always pads the relative embeddings by the
  sequence length, which avoids Python `max()` on tensor sizes and keeps ONNX shapes dynamic.

## 4.4 Posterior encoder (`encoders.py: PosteriorEncoder`)

```
linear spectrogram [B, 513, T_y] → Conv1x1 → WaveNet stack (16 layers, gated, dilated)
  → m_q, logs_q → z = m_q + ε · exp(logs_q)          # reparameterization trick
```

The **reparameterization trick** writes a random sample as `mean + noise × std`, so gradients
flow through `m_q` and `logs_q` even though `z` is random.

## 4.5 Normalizing flow (`encoders.py: ResidualCouplingBlock`, `modules.py`)

A per-token Gaussian is too simple to describe real speech latents. A **normalizing flow** is
an invertible network `f`, so the prior becomes:

```
p(z|c) = N( f(z) ; μ(c), σ(c) ) · |det ∂f/∂z|
```

Kural uses **affine coupling layers** (mean-only):
1. Split channels into halves `[x0, x1]`.
2. `x1 ← x1 + NN(x0)`, where NN is a WaveNet. Inverting it is exact: `x1 ← x1 − NN(x0)`.
3. **Flip** the channels so the other half gets transformed next. Repeat 4 times.

The transform is mean-only (additive), so the Jacobian determinant is 1 (`log det = 0`). The
KL formula then needs no log-det term. **Training** uses `z_p = f(z)` and **inference** uses
`z = f⁻¹(z_p)`. Invertibility is what makes the same network usable in both directions.

## 4.6 Monotonic Alignment Search (`mas.py`)

The problem: we have `T_x` token distributions and `T_y` latent frames. Which frames belong to
which token? Speech is **monotonic** (you never go back to an earlier phoneme) and **non-skipping**
(every phoneme gets at least one frame).

MAS picks the alignment `A` that maximizes the likelihood of the flowed latents under the prior:

```
log-likelihood of frame j under token i:
  L[j, i] = log N( z_p[:, j] ; m_p[:, i], σ_p[:, i] )        # summed over channels

Dynamic programming (Viterbi-style):
  Q[0, 0] = L[0, 0]
  Q[j, i] = L[j, i] + max( Q[j−1, i],      # stay on the same token
                           Q[j−1, i−1] )   # move to the next token
Backtrack from (T_y−1, T_x−1) to recover the path.
```

The Gaussian log-likelihood for all `(frame, token)` pairs is computed with **four matrix
multiplications** instead of a loop. Expanding `−0.5·(z−m)²/σ²` gives the terms `neg_cent1..4`
in `synthesizer.py`.

- MAS runs under `torch.no_grad()`. It is a discrete search, not differentiable. The alignment is
  then treated as fixed, and gradients flow through the KL using that alignment.
- Kural's MAS is **NumPy, vectorized over the batch**: an `O(T_y)` loop of array operations over
  `[B, T_x]`. Original VITS used Cython. Kural's version is tested against a brute-force reference
  (`tests/training/test_vits.py`).

## 4.7 Duration predictor (`encoders.py: DurationPredictor`)

At inference there is no audio, so no MAS. A small conv network learns to predict the durations
MAS found:

```
d_i       = number of frames MAS assigned to token i        # target
logw      = DurationPredictor(h.detach())                   # prediction (log-domain)
L_dur     = Σ (logw − log(d + 1e-6))² / Σ mask
inference: frames_i = ceil( exp(logw_i) · length_scale )
```

- The input is **detached**, so the duration loss does not distort the text encoder.
- **Log domain:** durations are skewed (most phones are short, a few are long), and log makes
  the regression better behaved.
- Original VITS uses a **stochastic** duration predictor (a flow over durations) for more
  varied rhythm. Kural uses the simpler **deterministic** one because it is robust and exports
  cleanly to ONNX. Switching to stochastic is a documented upgrade path.
- `length_scale` scales speed: `speed=1.25` means `length_scale = 0.8`.

## 4.8 Decoder: the HiFi-GAN generator (`generator.py`)

```
z [B, 192, T]  → Conv(7) → 512 ch
  → [LeakyReLU → ConvTranspose ×8 → MRF] → 256 ch, ×8 time
  → [… ×8] → 128 ch,  → [… ×2] → 64 ch,  → [… ×2] → 32 ch    # total upsampling 256 = hop
  → Conv(7) → tanh → waveform [B, 1, T·256]
```

**MRF (multi-receptive-field fusion):** after each upsampling, several residual blocks with
different kernel sizes (3, 7, 11) and dilations (1, 3, 5) run in parallel and are averaged. That
captures patterns at many time scales.

**Training on windows:** decoding a whole utterance every step is too costly, so VITS decodes
a **random 32-frame window** of `z` (8,192 samples) and compares it with the same window of the
real audio (`rand_slice_segments`, `slice_segments(wav, ids*hop, 8192)`). This is why frames
and samples have to line up exactly.

**Weight normalization** (`w = g · v/‖v‖`) stabilizes GAN training. It is folded away before
export (`remove_weight_norm`).

## 4.9 Discriminators (`discriminator.py`)

| Discriminator | Looks at | Catches |
|---|---|---|
| **Multi-period** (periods 2, 3, 5, 7, 11) | The waveform reshaped into a 2-D grid of `period` columns | Periodic structure: pitch harmonics, buzz |
| **Scale** (DiscriminatorS) | The raw waveform with strided 1-D convs | Overall texture and smoothness |

Using several prime periods means each discriminator sees different periodic patterns.

## 4.10 Losses (`losses.py`)

| Loss | Formula | Weight | Purpose |
|---|---|---|---|
| Discriminator | `Σ (1−D(real))² + D(fake)²` | (D step) | LSGAN: least-squares GAN, more stable than log-loss |
| Generator adversarial | `Σ (1−D(fake))²` | 1 | Fool the discriminators: realistic waveforms |
| Feature matching | `Σ |D_l(real) − D_l(fake)|₁` | 2 | Match the discriminators' intermediate features. Stabilizes GANs |
| Mel reconstruction | `|mel(real) − mel(fake)|₁` | **45** | The ELBO reconstruction term; the main learning signal early on |
| KL | `logσ_p − logσ_q − ½ + ½ (z_p−m_p)²/σ_p²` (masked mean) | 1 | Prior ↔ posterior matching |
| Duration | MSE in log domain | 1 | Train the duration predictor |

The KL expression is the **single-sample estimate** of `log q(z|x) − log p(f(z)|c)`. Taking the
expectation of the posterior's own squared term gives the constant `½`, which is where `− ½` comes from.

## 4.11 Tensor shapes for one batch (base config)

| Tensor | Shape | Notes |
|---|---|---|
| phoneme ids, lang ids | `[B, T_x]` | Padded, with `x_lengths` |
| `h, m_p, logs_p` | `[B, 192, T_x]` | Text encoder |
| linear spectrogram | `[B, 513, T_y]` | `T_y = samples // 256` |
| `z, z_p, m_q, logs_q` | `[B, 192, T_y]` | Posterior and flow |
| `attn` (alignment) | `[B, 1, T_y, T_x]` | One-hot per frame |
| decoder input slice | `[B, 192, 32]` | 32 frames |
| generated audio | `[B, 1, 8192]` | 32 × 256 samples |

## 4.12 Inference knobs

| Knob | Effect | Typical |
|---|---|---|
| `noise_scale` | Std multiplier for the prior sample (a "temperature") | 0.667. Use 0.3–0.5 for a stable, flat read and 0.8+ for more expressive (riskier) speech |
| `length_scale` | Multiplies durations | 1.0. Above 1 is slower |
| `noise_w` | Noise for the *stochastic* duration predictor | Not used in Kural (deterministic DP) |

## 4.13 Model size

The base config's generator is about 36M parameters, and the discriminators add a similar
amount during training only. The ONNX file holds just the inference subgraph, tens of MB, which
is small enough to ship in a pip-downloadable bundle and run in real time on a laptop CPU.

## 4.14 Kural-VITS vs original VITS, summarized

| Aspect | Original VITS | Kural-VITS |
|---|---|---|
| Language conditioning | Single-language (or sentence-level id) | **Per-phoneme language embedding** |
| Duration predictor | Stochastic (flow) | Deterministic (export-friendly) |
| MAS | Cython | NumPy, vectorized over the batch, tested against a reference |
| Weight norm | `torch.nn.utils.weight_norm` (deprecated) | `parametrizations.weight_norm` with correct init |
| Relative attention | Conditional padding (`max()` on sizes) | Always-pad, ONNX-dynamic |
| Frontend | espeak phonemizer (GPL) | Custom Tamil rules + CMUdict + Tanglish |
