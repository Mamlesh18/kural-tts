# 8. The model landscape: what to use and when

## 8.1 Families at a glance

| Family | Examples | Alignment | Output | Inference | Strength | Weakness |
|---|---|---|---|---|---|---|
| Seq2seq + attention | Tacotron 2 | Soft attention | Mel → vocoder | Autoregressive (slow) | Natural prosody | Skips and repeats on long text |
| Explicit duration (FastSpeech 2) | FastSpeech 2, FastPitch | External aligner (MFA) | Mel → vocoder | Parallel | Fast, controllable pitch/energy | Needs alignments, can sound flat |
| Flow + MAS | Glow-TTS | MAS | Mel → vocoder | Parallel | Learns alignment, fast | Two models |
| **End-to-end VAE + GAN** | **VITS, VITS2, Piper** | MAS | Waveform | Parallel | High quality, fast, small, ONNX-friendly | Sentence-level, GAN training fiddly |
| Style diffusion | StyleTTS 2 | Aligner | Waveform | Few steps | Very natural, style control | More complex training |
| Flow matching | Matcha-TTS, F5-TTS, E2-TTS | MAS or none (F5: filler tokens) | Mel → vocoder | ODE solver (5–32 steps) | Very natural, zero-shot (F5) | Slower than VITS; F5 base weights non-commercial |
| Description-conditioned | Parler-TTS, Indic Parler | Cross-attention | Codec tokens | Autoregressive | Voice from a text description | 0.9B+, slower |
| Codec language models | VALL-E, XTTS, Orpheus, svara-TTS, CosyVoice | Implicit (LM) | Codec tokens → codec decoder | Autoregressive, **true streaming** | Zero-shot cloning, expressive | Large, GPU, hallucinations, harder to control |

## 8.2 Key concepts behind the newer models

### Flow matching

Instead of a GAN or many diffusion steps, train a network to predict a **velocity field** that
moves noise to data along (nearly) straight paths. **Conditional flow matching / optimal
transport (OT-CFM)** keeps the paths straight, so a few ODE steps suffice at inference.
Matcha-TTS uses it on mels. F5-TTS uses it with a diffusion transformer and **no explicit
durations**: text is padded with filler tokens to the target length.

### Neural audio codecs

Models like **EnCodec, DAC and SNAC** compress audio into a few streams of **discrete tokens** with
**residual vector quantization (RVQ)**: quantize, then quantize the residual, and so on. A
language model can then "write audio" the way it writes text. SNAC is hierarchical (coarse to fine
at different frame rates). Orpheus-style models emit 7 tokens per SNAC frame across 3 levels.

### Zero-shot voice cloning

The model conditions on a short **reference clip** (prompt audio plus its transcript) and continues
"in that voice". No training is needed, but quality and consistency are below a dedicated
fine-tuned voice, and the ethics and consent risks are higher.

## 8.3 Choosing for a project

| Requirement | Prefer |
|---|---|
| One dedicated voice, CPU/edge deployment, commercial open release | **VITS family** (Kural's choice) |
| Clone many voices from seconds of audio | Codec LM / flow matching zero-shot (check licenses) |
| True token-level streaming for voice agents on GPU | Codec LM (Orpheus-style) |
| Very expressive, emotional speech | Flow matching / StyleTTS 2 / large codec LMs |
| Control the voice by description | Parler-TTS |
| Tiny on-device (Raspberry Pi) | Piper-style small VITS |

## 8.4 Why Kural chose VITS (the reasoning to give in an interview)

1. **Data:** we record 10–20 h of one speaker. That's the sweet spot for VITS. Zero-shot cloning
   adds nothing when you own the voice.
2. **Deployment:** a pip package that runs on a laptop CPU. VITS exports to a single ONNX graph
   with RTF far below 1, while 0.5–3B codec LMs need GPUs.
3. **Code-switching control:** per-phoneme language embeddings are an explicit, testable input.
4. **Licensing:** every component is permissive. Several strong Tamil models were ruled out
   (MMS: CC-BY-NC; XTTS: non-commercial; IndicF5: disputed data lineage).
5. **Trade-off accepted:** sentence-level streaming only, and somewhat flatter prosody than LLM
   TTS. Mitigated by short first sentences and `noise_scale`, with the stochastic duration
   predictor as an upgrade path.

## 8.5 Baselines in this repo

`scripts/baseline/` runs MMS-TTS Tamil, Indic Parler-TTS, IndicF5, Coqui VITS English and
svara-TTS on the same 80 sentences, then scores them identically. **Always measure candidates on
your own sentences before choosing.** Published demos are cherry-picked.
