# 1. TTS fundamentals

## 1.1 What a TTS system has to do

Text-to-speech maps a **sequence of symbols** (text) to a **waveform** (tens of thousands of numbers
per second). That mapping is hard for three reasons:

1. **Length mismatch.** "Hello" is 5 characters but about 0.4 s of audio, or roughly 9,000 samples
   at 22.05 kHz. The model must decide **how long** each sound lasts.
2. **One-to-many.** The same sentence can be spoken with many rhythms, pitches and emphases. A
   model that predicts the *average* sounds flat and muffled. Good models capture the *distribution*.
3. **Text is ambiguous.** "Dr." can mean doctor or drive, "₹1,50,000" has to become words, and
   "read" has two pronunciations. That is the **frontend's** job (chapter 3).

Every TTS system splits the problem into stages:

```mermaid
flowchart LR
    T[Raw text] --> F[Text frontend<br/>normalize + G2P]
    F --> P[Phonemes]
    P --> A[Acoustic model<br/>predicts durations + features]
    A --> S[Intermediate representation<br/>mel spectrogram or latent]
    S --> V[Vocoder<br/>features to waveform]
    V --> W[Waveform]
```

**End-to-end** models like VITS (which Kural uses) train the acoustic model and vocoder
**jointly**, so there is no hand-designed intermediate. A latent variable takes the place of the
mel spectrogram. The frontend still exists.

## 1.2 Digital audio basics

| Concept | Meaning | Kural value | Why it matters |
|---|---|---|---|
| **Sample rate** | Samples per second | 48 kHz for recording, 22.05 kHz for training | Higher means more high-frequency detail, but longer sequences and more compute |
| **Nyquist frequency** | Highest representable frequency, `sr/2` | 11,025 Hz at 22.05 kHz | Speech intelligibility lives below about 8 kHz. Brightness and "air" sit above it |
| **Bit depth** | Precision per sample | 24-bit recording, 16-bit training | 24-bit gives headroom in the studio. 16-bit (96 dB dynamic range) is enough for training |
| **Channels** | Mono or stereo | Mono | Voice is a point source. Stereo adds nothing |
| **dBFS** | Decibels relative to full scale (0 dBFS is the maximum) | Peaks around −6 dBFS | Anything at 0 dBFS has **clipped**, and clipped audio teaches the model distortion |
| **LUFS** | Perceived loudness (ITU-R BS.1770) | −23 LUFS target | Normalizing loudness makes utterances consistent for training |

> Why record at 48 kHz/24-bit and train at 22.05 kHz/16-bit? The raw files are your archive.
> You can always downsample later (for example to 24 kHz for another model), but never upsample
> real information back. See `training/data_pipeline/audio_qc.py: load_mono`.

## 1.3 From waveform to spectrogram

A waveform is hard for a network to model directly: it oscillates hundreds of times per second
and its phase is almost random. So we usually work with the **short-time Fourier transform (STFT)**:

1. Slide a **window** (1,024 samples ≈ 46 ms) along the signal, moving by a **hop** (256 samples
   ≈ 11.6 ms).
2. For each window, the FFT gives `n_fft/2 + 1 = 513` frequency bins, each with a **magnitude**
   and a **phase**.
3. Stack the magnitudes over time to get a **linear spectrogram** `[513, T_y]`.

```python
# training/audio.py: spectrogram()
spec = torch.stft(wav, n_fft=1024, hop_length=256, win_length=1024,
                  window=hann_window, center=False, return_complex=True)
magnitude = sqrt(real² + imag² + 1e-6)
```

Kural pads by `(n_fft − hop) / 2` on each side, so **frames = samples // hop exactly**. That
alignment matters later, when we slice the same segment out of the waveform and the latent.

### The mel scale

Human hearing resolves low frequencies finely and high frequencies coarsely. The **mel scale**
models this: `mel = 2595 · log10(1 + f/700)`. A **mel filterbank** (80 triangular filters) maps the
513 linear bins to 80 mel bins. A log then compresses dynamic range, the way loudness perception
does:

```
log-mel = log(clamp(mel_filterbank @ |STFT|, min=1e-5))      # [80, T_y]
```

The log-mel spectrogram is the most common "intermediate representation" in TTS. Kural uses it
for the **mel reconstruction loss** (chapter 4), while the posterior encoder reads the
**linear** spectrogram.

### Phase and why vocoders exist

A spectrogram throws away phase. Turning magnitudes back into a waveform means **estimating
phase**:

| Approach | Example | Quality | Speed |
|---|---|---|---|
| Iterative phase estimation | Griffin-Lim | Robotic, metallic | Fast-ish |
| Autoregressive neural | WaveNet (2016), WaveRNN | Excellent | Very slow (one sample at a time) |
| Flow-based | WaveGlow (2018) | Good | Fast on GPU, very large |
| **GAN-based** | MelGAN, **HiFi-GAN (2020)** | Excellent | Very fast, small |
| Neural codec decoders | EnCodec, SNAC, DAC | Excellent | Fast |

Kural's decoder is a **HiFi-GAN generator** (`training/models/vits/generator.py`). It upsamples
latent frames by 8 × 8 × 2 × 2 = 256 (equal to the hop length) to produce waveform samples.

## 1.4 Phonemes, graphemes and prosody

- **Grapheme:** a written character (`க`, `a`).
- **Phoneme:** a unit of sound that distinguishes meaning (/k/ vs /g/). Written in **IPA**
  (International Phonetic Alphabet), for example `n̪ aː n` for நான்.
- **Allophone:** a context-dependent realization of a phoneme. Tamil `க` is [k] word-initially
  and [ɣ] between vowels. Kural encodes these as separate symbols because the voice really
  produces different sounds (chapter 3).
- **Prosody:** rhythm (duration), melody (pitch, F0), and stress or loudness. Prosody is what
  makes speech sound natural rather than robotic. VITS models it implicitly through its latent
  variable and duration predictor.
- **Code-switching:** changing language within an utterance ("நாளைக்கு meeting இருக்கு"). It
  needs per-token language information. That is Kural's central design choice.

## 1.5 How TTS architectures evolved

```mermaid
timeline
    title TTS milestones
    1990s-2000s : Concatenative (unit selection) : HMM statistical parametric
    2016 : WaveNet (neural vocoder)
    2017-2018 : Tacotron / Tacotron 2 (seq2seq + attention)
    2019-2020 : FastSpeech 1/2 (non-autoregressive, explicit durations) : Glow-TTS (flows + MAS)
    2020 : HiFi-GAN (fast GAN vocoder)
    2021 : VITS (end-to-end VAE + flow + GAN)
    2023 : VALL-E (codec language model, zero-shot) : VITS2, StyleTTS 2, Matcha-TTS (flow matching)
    2024-2025 : F5-TTS, XTTS, Parler-TTS : LLM-based TTS (Orpheus, CosyVoice)
```

| Generation | Idea | Strength | Weakness |
|---|---|---|---|
| **Concatenative** | Glue recorded snippets together | Very natural within domain | Glitches at joins, huge databases, inflexible |
| **Statistical parametric (HMM)** | Predict vocoder parameters statistically | Small, flexible | Buzzy, muffled ("over-smoothing") |
| **Tacotron 2** | Seq2seq with attention predicts mel, then a neural vocoder | Natural prosody | Attention failures (skipping, repeating), slow autoregression |
| **FastSpeech 2** | Predict durations, pitch and energy explicitly, then decode in parallel | Fast, robust | Needs external alignments; less expressive |
| **Glow-TTS** | Normalizing flow plus **Monotonic Alignment Search** | Learns alignment itself, fast | Two-stage (needs a vocoder) |
| **VITS** | Glow-TTS ideas plus VAE plus HiFi-GAN, trained end to end | High quality, fast, single model | Training is fiddly (GAN); sentence-level only |
| **Flow matching** (Matcha, F5) | Learn a vector field from noise to speech | Very natural, zero-shot capable | Many solver steps, larger |
| **Codec LMs** (VALL-E, Orpheus) | An LLM predicts discrete audio-codec tokens | Zero-shot cloning, expressive, true streaming | Large (0.5–3B), hallucinations, GPU-hungry |

**Why Kural uses VITS:** you have a dedicated speaker with 10–20 h of clean data, you need it to
run on a laptop CPU through ONNX, you need explicit control of per-phoneme language, and the
whole lineage must be clean to release commercially. Chapter 8 compares the alternatives in depth.

## 1.6 Key metrics you will hear everywhere

| Metric | Definition | Good value |
|---|---|---|
| **MOS** | Mean Opinion Score: human 1–5 naturalness rating | ≥ 4.0 is strong; real recordings score about 4.3–4.6 |
| **CER / WER** | Character or word error rate of an ASR transcript of the TTS audio | Lower is better (a proxy for intelligibility) |
| **RTF** | Real-time factor: synthesis time ÷ audio duration | < 1 is faster than real time. Kural targets < 0.3 on CPU |
| **TTFA** | Time to first audio | What a voice-agent user perceives. Target < 300 ms |
| **SECS / SMOS** | Speaker similarity (embedding cosine, or human 1–5) | How much it sounds like the target speaker |

Chapter 6 covers each of these in detail.
