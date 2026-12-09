# Learning TTS with Kural-TTS

This guide teaches you how modern text-to-speech systems are built, using this repository as the
worked example. Every concept points to the file where Kural-TTS implements it, so you can read the
theory and then the code.

The guide does not assume you know speech processing. It does assume you know Python and basic
deep learning: tensors, gradients, loss functions, and what a convolution or a transformer layer is.

## The big picture

```mermaid
flowchart LR
    A[Voice talent<br/>+ consent] --> B[Recording script<br/>coverage-selected]
    B --> C[Studio recordings<br/>48 kHz / 24-bit]
    C --> D[Data pipeline<br/>QC, trim, loudness, split]
    D --> E[Text frontend<br/>normalize, LID, G2P]
    E --> F[Kural-VITS training<br/>VAE + flow + GAN]
    D --> F
    F --> G[ONNX export<br/>parity-checked]
    G --> H[pip package runtime<br/>CPU / GPU]
    H --> I[Server / LiveKit<br/>voice agents]
    F --> J[Evaluation<br/>MOS, CER, similarity]
```

## Chapters

| # | Chapter | You will learn |
|---|---|---|
| 1 | [TTS fundamentals](01-tts-fundamentals.md) | What sound is digitally, spectrograms and mel scale, vocoders, how TTS architectures evolved |
| 2 | [Data: collecting and preparing a TTS dataset](02-data.md) | Dataset types, how much data you need, script design, recording, QC, alignment, splits |
| 3 | [The text frontend](03-text-frontend.md) | Normalization, language ID, code-switching, Tanglish, G2P, phoneme inventories |
| 4 | [Inside VITS (Kural-VITS)](04-vits-architecture.md) | VAE, normalizing flows, monotonic alignment search, duration, HiFi-GAN, every loss |
| 5 | [Training and fine-tuning](05-training-and-finetuning.md) | GAN training loop, mixed precision, checkpoints, fine-tuning strategies, failure modes |
| 6 | [Evaluation](06-evaluation.md) | MOS, ASR-based CER/WER, speaker similarity, listening tests, avoiding leakage |
| 7 | [Inference and deployment](07-inference-and-deployment.md) | ONNX export and its traps, RTF and latency, streaming, servers, voice agents |
| 8 | [The model landscape](08-model-landscape.md) | Tacotron → FastSpeech → VITS → flow matching → codec language models; what to fine-tune when |
| 9 | [Libraries and tools](09-libraries.md) | What each library does and why this project uses it |
| 10 | [Interview questions](10-interview-questions.md) | About 90 questions with model answers, from fundamentals to system design |

## Suggested learning path

1. Read chapters 1–3 and run the frontend yourself:
   `uv run kural-tts "naalaikku 10:30 ku meeting, ok ah?" --phonemes`
2. Read chapter 4 with `training/models/vits/synthesizer.py` open beside it, then run
   `uv run pytest tests/training/test_vits.py -v`.
3. Read chapter 5 and run the CPU smoke training test (`tests/training/test_train_smoke.py`). It
   trains, saves, "disconnects", and resumes.
4. Read chapter 7 and export a tiny model: `tests/training/test_export_runtime.py` does
   checkpoint → ONNX → `KuralTTS(model_path=...)`.
5. Go through chapter 10 and answer each question out loud before reading the answer.

## Notation used throughout

| Symbol | Meaning |
|---|---|
| `T_x` | number of input tokens (phonemes) |
| `T_y` | number of acoustic frames (spectrogram frames) |
| `sr` | sample rate in Hz (Kural: 22,050) |
| `hop` | samples between consecutive frames (Kural: 256, so one frame is about 11.6 ms) |
| `B` | batch size |
| `[B, C, T]` | tensor shape: batch, channels, time |
