# 10. Interview questions (with model answers)

Answer each question out loud **before** opening it. The answers are deliberately concise: in
an interview, give the core idea first, then add depth if asked. Questions marked ⭐ are very
common.

---

## A. Speech and audio fundamentals

<details><summary>⭐ A1. What are the main stages of a TTS system?</summary>

A text frontend (normalization, G2P) produces phonemes. An acoustic model predicts durations and
an intermediate representation (mel spectrogram or latent). A vocoder converts that into a
waveform. End-to-end models like VITS merge the acoustic model and vocoder, but the frontend remains.
</details>

<details><summary>⭐ A2. Why do TTS models predict mel spectrograms instead of waveforms directly?</summary>

Waveforms are long (22k+ samples/s) and phase is hard to model. Mel spectrograms are compact
(80 × ~86 frames/s), perceptually weighted, smooth, and easy to regress. A vocoder then handles
phase. End-to-end models learn a latent instead, but still use the mel for the reconstruction loss.
</details>

<details><summary>A3. What are sample rate, the Nyquist frequency and bit depth? What did you choose?</summary>

Sample rate is samples per second. Nyquist (= sr/2) is the highest representable frequency. Bit
depth is amplitude precision. We record at 48 kHz/24-bit (archive and headroom) and train at
22.05 kHz/16-bit (Nyquist 11 kHz covers speech, and shorter sequences cost less compute).
</details>

<details><summary>A4. Explain the STFT parameters n_fft, hop and window. How do they trade off?</summary>

n_fft/window (1024 ≈ 46 ms) sets frequency resolution. Hop (256 ≈ 11.6 ms) sets time resolution
and the number of frames. Bigger windows give sharper frequency but blur time. The hop must equal
the decoder's total upsampling factor (8·8·2·2 = 256 in VITS).
</details>

<details><summary>A5. What is the mel scale and why the log?</summary>

A perceptual frequency scale, roughly linear below 1 kHz and logarithmic above
(`2595·log10(1+f/700)`). The log compresses dynamic range like human loudness perception and
makes the regression targets better behaved.
</details>

<details><summary>A6. What is a vocoder? Compare Griffin-Lim, WaveNet and HiFi-GAN.</summary>

A vocoder turns acoustic features into a waveform. Griffin-Lim estimates phase iteratively:
fast-ish but metallic. WaveNet is autoregressive: excellent but very slow. HiFi-GAN is a GAN with
parallel upsampling plus multi-period and multi-scale discriminators: excellent and very fast.
</details>

<details><summary>A7. Phoneme vs grapheme vs allophone?</summary>

A grapheme is a written symbol. A phoneme is a contrastive sound unit. An allophone is a
context-dependent realization of a phoneme (Tamil க is [k] word-initially and [ɣ] between vowels).
</details>

<details><summary>A8. What is prosody and how do TTS models capture it?</summary>

Rhythm (durations), intonation (F0) and stress or energy. FastSpeech 2 predicts them explicitly.
VITS captures them implicitly through its latent variable, the duration predictor and the
stochastic sampling of the prior (`noise_scale`).
</details>

<details><summary>⭐ A9. Autoregressive vs non-autoregressive TTS?</summary>

Autoregressive models (Tacotron, codec LMs) generate step by step, each step conditioned on the
previous one. They can be expressive and stream, but they're slow and can skip or repeat.
Non-autoregressive models (FastSpeech, VITS) predict durations, then generate all frames in
parallel: fast and robust, though they need a duration model and the whole sentence at once.
</details>

<details><summary>A10. What is the one-to-many problem in TTS?</summary>

One text maps to many valid speech realizations. Regressing with MSE averages them, which sounds
muffled and monotone. Solutions are generative models (VAE, flows, GANs, diffusion, flow
matching) and explicit variance predictors.
</details>

---

## B. Data

<details><summary>⭐ B1. How much data do you need for a new TTS voice?</summary>

It depends on the approach. Zero-shot cloning needs a 5–30 s reference. Adapting a multi-speaker
model needs 10 min to 2 h. Fine-tuning VITS to a new voice needs 1–5 h. A new language plus voice
(our case) needs 10–20 h. High quality from scratch needs 20 h+ single speaker.
</details>

<details><summary>⭐ B2. How do you design a recording script?</summary>

Maximize phonetic coverage (diphones or triphones) per recorded second with greedy set cover.
Include sentence types (questions, exclamations, lists), domain material (numbers, dates, names)
and lengths of 3–12 s. Exclude eval sentences. In Kural, units are language-tagged phone pairs, so
code-switch boundaries are covered, and the speaker reads the frontend's spoken form.
</details>

<details><summary>B3. Why record one file per prompt?</summary>

It removes segmentation and makes transcript-to-audio pairing trivial. Retakes and QC become
per-utterance, and resume and re-record are easy.
</details>

<details><summary>⭐ B4. What audio QC checks do you run?</summary>

Clipping (runs of full-scale samples, measured before normalization), SNR (speech level vs noise
floor), loudness (LUFS), leading and trailing silence and long internal pauses, duration bounds,
speaking-rate outliers, duplicates, and speaker consistency across sessions. Each item gets
pass, review or reject.
</details>

<details><summary>B5. Why normalize loudness and trim silence?</summary>

Consistent levels make training stable and outputs uniform. Long silences waste compute and
confuse duration learning. Keep about 150 ms of padding so onsets and offsets aren't clipped.
</details>

<details><summary>B6. How do you avoid train/test leakage in TTS?</summary>

Freeze the eval sentences and reject any training utterance with matching normalized text. Make
splits deterministic (hash of the id) and lock the test ids, so new data never moves items
between splits. Choose checkpoints on validation, never on test.
</details>

<details><summary>B7. What if the transcript doesn't match what was spoken?</summary>

The model learns wrong alignments and mispronunciations. Detect it with ASR CER against the
prompt, speaking-rate outliers and listening review. Fix it with a corrections file or a re-record.
</details>

<details><summary>B8. Pros and cons of using found data (audiobooks, ASR corpora) for TTS?</summary>

It's plentiful and cheap. But the reading style may not fit conversation, there's noise and
reverb, mics and speakers vary, transcripts are imperfect, and licenses can be restrictive
(non-commercial).
</details>

<details><summary>B9. What legal and ethical issues come with voice data?</summary>

Informed consent covering training and the specific release (especially open release, which
can't be recalled), fair compensation, privacy and data protection, preventing impersonation
(license restrictions, watermarking), and dataset licenses that propagate to the model.
</details>

<details><summary>B10. Forced alignment: what is it and do you need it?</summary>

It gives time boundaries of phones or words given audio and transcript (MFA, or CTC aligners
like MMS_FA). FastSpeech-style models need it for duration targets. VITS learns alignment with
MAS, so it's only needed for QC.
</details>

---

## C. Text frontend

<details><summary>⭐ C1. What does text normalization involve? Give hard examples.</summary>

Converting non-standard words to spoken form: numbers, currency, dates, times, ordinals,
abbreviations, acronyms, emails and phone numbers. Hard cases: "Dr." (doctor or drive), "1,50,000"
in Indian grouping, "10:30" in Tamil (பத்தரை), years vs quantities, and Tamil case suffixes
fused onto numbers (15ஆம்).
</details>

<details><summary>⭐ C2. How do you handle code-switching?</summary>

Token-level language ID, per-language normalization and G2P, and a language id on every
phoneme fed to the model (per-phoneme language embedding). Record code-switched training data
so the model learns natural transitions.
</details>

<details><summary>C3. How does your language ID decide ambiguous words like "pal" or "naan"?</summary>

Script first (Tamil script is unambiguous). For Latin tokens: Tanglish lexicon membership, an
ambiguity flag, and a ±3-word context score (Tanglish neighbours positive, lowercase English
negative, names neutral). A sentence-level prior applies when the sentence clearly contains Tanglish.
</details>

<details><summary>C4. Rule-based vs neural G2P?</summary>

Rules suit phonemic scripts (Tamil) and are transparent and testable. Neural seq2seq G2P handles
irregular spelling and unknown words (English). Production systems combine a lexicon (highest
priority), rules or a model for unknown words, and exception lists.
</details>

<details><summary>C5. Why not use espeak-ng for phonemes?</summary>

It gets Tamil allophony wrong in places, its output varies by version, and it is GPL-licensed,
which conflicts with shipping a permissively licensed package.
</details>

<details><summary>C6. Why are the symbol ids frozen?</summary>

Embedding rows are learned parameters indexed by id. Reordering silently remaps every phoneme,
so a trained model produces garbage. Append only, version the inventory, and check the version at
load time.
</details>

<details><summary>C7. Why keep punctuation as tokens?</summary>

It gives the model prosodic cues: pauses at commas, final lengthening, rising intonation for
"?". Unhelpful marks (quotes) are dropped.
</details>

<details><summary>C8. How would you handle romanized input like Tanglish?</summary>

Detect it, then transliterate to native script using a curated lexicon of frequent colloquial
spellings, then rules, then (better) a seq2seq transliterator trained on pairs (Aksharantar).
English words inside stay English.
</details>

---

## D. Architecture (VITS and beyond)

<details><summary>⭐ D1. Explain VITS in one minute.</summary>

A conditional VAE. A posterior encoder maps spectrograms to latents. A text encoder plus a
normalizing flow forms the text-conditioned prior. Monotonic Alignment Search aligns text to
latent frames during training, and a duration predictor learns those durations for inference. A
HiFi-GAN decoder turns latents into waveforms, trained with adversarial, feature-matching and mel
losses. It's end to end, parallel and fast.
</details>

<details><summary>⭐ D2. Why does VITS need a normalizing flow?</summary>

A per-token Gaussian prior is too simple to match the posterior's distribution. An invertible
flow transforms it into a richer distribution while keeping the likelihood tractable. It's used
forward in training (z → z_p) and inverted at inference (z_p → z).
</details>

<details><summary>⭐ D3. What is Monotonic Alignment Search?</summary>

A dynamic program that finds the monotonic, non-skipping alignment of tokens to frames that
maximizes the likelihood of the latents under the prior. `Q[j,i] = L[j,i] + max(Q[j−1,i],
Q[j−1,i−1])`, then backtrack. It's not differentiable, so it runs under no_grad and its durations
supervise the duration predictor.
</details>

<details><summary>D4. Why is the duration predictor's input detached?</summary>

So the duration loss doesn't push gradients into the text encoder and distort the
representation that the prior and KL rely on.
</details>

<details><summary>D5. Why predict log durations?</summary>

Durations are positive and skewed. Log space makes errors relative and the regression better
conditioned. Exponentiate and ceil at inference.
</details>

<details><summary>⭐ D6. List the VITS losses and their roles.</summary>

Mel L1 ×45 (reconstruction, the main signal), KL (posterior ↔ prior), duration MSE (log domain),
generator adversarial (LSGAN), feature matching ×2 (stabilizes the GAN), and the discriminator
LSGAN loss.
</details>

<details><summary>D7. Why train the decoder on random windows?</summary>

Decoding full utterances at waveform rate is memory-heavy. A random 32-frame window (8,192
samples) gives unbiased gradients cheaply. Frames and samples must align exactly (hop × frames).
</details>

<details><summary>D8. What are the multi-period and multi-scale discriminators for?</summary>

MPD reshapes the waveform by prime periods (2, 3, 5, 7, 11) to judge periodic structure such as
pitch harmonics. The scale discriminator judges the raw waveform at full scale for texture.
Together they catch different artifacts.
</details>

<details><summary>D9. What is the reparameterization trick?</summary>

Sampling z = μ + σ·ε with ε ~ N(0, I), so gradients flow through μ and σ despite the randomness.
</details>

<details><summary>D10. What do noise_scale and length_scale do?</summary>

noise_scale multiplies the std of the prior sample: lower is more stable and flatter, higher is
more expressive and riskier. length_scale multiplies predicted durations, so it controls speed.
</details>

<details><summary>D11. Stochastic vs deterministic duration predictor?</summary>

Stochastic (a flow over durations) samples varied rhythms, which sounds more natural. Deterministic
regresses the mean: more robust and simpler to export, but more monotonous. Kural chose
deterministic for ONNX robustness, with stochastic as an upgrade path.
</details>

<details><summary>D12. What is relative positional attention and why use it?</summary>

Attention scores include learned embeddings of the relative distance between tokens (clipped to a
window), instead of absolute positions. It generalizes to longer inputs and suits local phonetic
context.
</details>

<details><summary>⭐ D13. How did you make VITS handle two languages and code-switching?</summary>

A shared IPA phoneme inventory plus a learned language embedding added per phoneme (not per
sentence), one speaker recorded in Tamil, English and mixed sentences, and language-tagged
coverage in the script.
</details>

<details><summary>D14. How do flow-matching TTS models differ from diffusion?</summary>

Diffusion learns to denoise along a stochastic noising process, usually with many steps. Flow
matching regresses a velocity field along (often straight, OT) paths from noise to data, and
solves an ODE in few steps. It's simpler to train and faster to sample.
</details>

<details><summary>D15. What is a neural audio codec and how is it used in TTS?</summary>

An encoder-quantizer-decoder (EnCodec, DAC, SNAC) that compresses audio into discrete tokens
with residual vector quantization. An LLM predicts those tokens from text (VALL-E, Orpheus), and
the codec decoder renders audio. That enables zero-shot cloning and streaming.
</details>

---

## E. Training and fine-tuning

<details><summary>⭐ E1. Walk through one GAN training step.</summary>

The generator forward pass produces y_hat. The discriminator step uses real y and y_hat.detach()
with the LSGAN loss, then D backward and step. The generator step runs D(y_hat) with gradients:
adversarial + feature matching + mel + duration + KL, then G backward and step. Under fp16, scale
and unscale with GradScaler.
</details>

<details><summary>E2. bf16 vs fp16 mixed precision?</summary>

bf16 has fp32's exponent range, so it doesn't underflow and needs no loss scaling (Ampere and
newer). fp16 has more mantissa but a small range, so it needs GradScaler. Keep the KL, alignment
and spectrograms in fp32.
</details>

<details><summary>⭐ E3. How do you make training robust to Colab disconnects?</summary>

Save the full state (G, D, both optimizers, schedulers, scaler, step, epoch, config) to Drive at
intervals, with atomic writes (tmp then rename) and rotation. Auto-resume from the newest
checkpoint. Copy the data to local disk for speed.
</details>

<details><summary>E4. How do you know training is going well?</summary>

The alignment becomes diagonal early, mel loss falls steadily, duration and KL losses stay
stable, gradient norms show no spikes, and above all the fixed eval sentences sound progressively
more intelligible and natural. GAN losses oscillate, which is normal.
</details>

<details><summary>⭐ E5. Model produces babble after many steps. How do you debug?</summary>

Suspect data first: transcript mismatches, wrong sample rate in the manifest, overly long
utterances, silence-only clips, frontend output (check `--phonemes`). Check that the alignment
path is diagonal. Then try overfitting 10 utterances, which should reproduce them clearly. If it
can't, there's a bug in the pipeline.
</details>

<details><summary>⭐ E6. Fine-tuning vs training from scratch: when and how?</summary>

Fine-tune when a related pretrained model exists and data is limited: copy matching weights
(warm start), use a lower LR, train fewer steps, and extend the vocabulary for new phones
(initialized from similar ones). Train from scratch when the architecture, symbols or language
coverage differ a lot, or licenses block reuse.
</details>

<details><summary>E7. What is catastrophic forgetting and how do you prevent it?</summary>

Fine-tuning on new data erases old abilities. Prevent it with data replay (mix in the original
data), a lower LR, fewer steps, freezing parts, or adapters.
</details>

<details><summary>E8. What is LoRA and when would you use it in TTS?</summary>

Low-rank adapters: learn ΔW = B·A with small rank and freeze the base. Use it for large LLM-based
TTS (0.5–3B), where full fine-tuning is too expensive.
</details>

<details><summary>E9. How do you add a new language to a pretrained TTS model?</summary>

Extend the symbol/phoneme table (new rows initialized from the nearest existing phones), add a
language embedding, train on the new language (ideally the same speaker across languages), and
replay some of the original language to keep it.
</details>

<details><summary>E10. Why bucket batches by length?</summary>

It reduces padding waste and speeds up training while keeping randomness (shuffle buckets and
batches each epoch).
</details>

<details><summary>E11. How do you choose the final checkpoint?</summary>

By listening on a fixed eval set (blind A/B against the previous best), supported by objective
metrics. Not by the lowest training loss, which with GANs doesn't track quality.
</details>

---

## F. Evaluation

<details><summary>⭐ F1. How do you evaluate a TTS system?</summary>

Subjective: MOS (naturalness), CMOS for A/B, SMOS (speaker similarity), and pronunciation tallies
by native listeners. Objective: ASR CER/WER (intelligibility), speaker-embedding cosine,
predicted MOS (UTMOS), F0 and duration statistics, plus RTF, TTFA and memory. Use a frozen,
representative eval set and real recordings as an anchor.
</details>

<details><summary>F2. Limitations of ASR-based WER for TTS?</summary>

ASR errors count against the TTS. ASR is weak on code-switched and low-resource languages, and it
is insensitive to naturalness and prosody. Number formats and script must be normalized. It's
good for regressions and relative comparisons.
</details>

<details><summary>F3. How many listeners and sentences for MOS? How do you report it?</summary>

Typically 8–20+ native listeners and 50–100+ sentences per condition, randomized and blind.
Report the mean with a 95% confidence interval and include real recordings as an upper reference.
</details>

<details><summary>F4. How do you measure whether a bilingual voice sounds like one person?</summary>

Compute speaker-embedding cosine between Tamil and English outputs and compare it with the same
measure on real Tamil vs English recordings of the speaker. Back it up with an SMOS listening test.
</details>

<details><summary>F5. Define RTF and TTFA. Why does TTFA matter more for voice agents?</summary>

RTF = synthesis time ÷ audio duration. TTFA = time until the first audio is playable. In a
conversation users perceive the delay before speech starts, not the total synthesis time, so
sentence-level streaming optimizes TTFA.
</details>

---

## G. Inference and deployment

<details><summary>⭐ G1. How do you deploy a PyTorch TTS model without PyTorch?</summary>

Export the inference path to ONNX with dynamic axes, fold weight norm, and verify parity with
PyTorch on several lengths. Run it with onnxruntime (CPU or CUDA providers) inside a small
package, and download weights from a hub with checksums.
</details>

<details><summary>⭐ G2. What goes wrong when tracing a model to ONNX?</summary>

Python-side shape arithmetic (int(), max(), x.size() in non-tensor ops) becomes constants, so
output lengths get frozen. Data-dependent control flow is captured for one branch only. Leaving
the module in train mode enables dropout (export restores the previous mode). Unsupported ops.
Always verify with inputs of different lengths.
</details>

<details><summary>G3. Is VITS streaming? How do you get low latency anyway?</summary>

Not truly: it needs the whole sentence. Use sentence-level chunking: synthesize and send per
sentence, have the LLM produce a short first sentence, run synthesis off the event loop, and warm
up the model.
</details>

<details><summary>G4. How would you speed up CPU inference?</summary>

ONNX Runtime optimizations, INT8 dynamic quantization of the decoder (keep only if quality
holds), thread tuning, a smaller decoder variant, sentence batching, and caching repeated phrases.
</details>

<details><summary>⭐ G5. Design a TTS server for a voice agent.</summary>

Load once and warm up at startup, with a readiness probe. Use an async framework, inference in
worker threads or processes, and a concurrency limit or queue with backpressure (429). Offer an
HTTP endpoint for full audio and a WebSocket that streams PCM per sentence with start and end
events. Support cancel (barge-in). Validate input, log only text length, export metrics, and
default to binding localhost.
</details>

<details><summary>G6. How do you handle barge-in?</summary>

The client sends cancel. The server checks between sentences and stops synthesizing the rest. A
single reader task owns the socket so cancel checks don't disrupt receives. The agent framework
stops playback immediately.
</details>

<details><summary>G7. How do you version models and keep the runtime compatible?</summary>

The bundle config carries a format tag and the symbol inventory version. The runtime checks both
and refuses mismatches. Package releases pin a model revision plus sha256 hashes.
</details>

---

## H. System design prompts (talk through these)

<details><summary>H1. "Build a bilingual Tamil-English TTS for a voice-agent product." Outline.</summary>

1. Requirements: languages and code-switching, latency (TTFA), deployment target (CPU/GPU),
   licensing, consent.
2. Feasibility: benchmark existing models on our sentences (quality, speed, license).
3. Data: a consenting voice talent, a coverage-selected script, studio recording, a QC pipeline, splits.
4. Frontend: normalization, LID, transliteration, G2P, per-token language.
5. Model: VITS with per-phoneme language embeddings (justify), warm start, staged training.
6. Evaluation: MOS, CER, SMOS, code-switch naturalness; release bar.
7. Deployment: ONNX, a package, a server with streaming and barge-in, a LiveKit plugin.
8. Monitoring, misuse safeguards, iteration.
</details>

<details><summary>H2. "Your TTS mispronounces brand names in production." What do you do?</summary>

Reproduce with the frontend debug output (normalized text and phonemes). Add a pronunciation
lexicon entry or rule (no retraining needed), add regression tests, and consider letting customers
supply custom lexicons. If it's an acoustic issue, collect recordings containing those phones.
</details>

<details><summary>H3. "Latency is 2.5 s to first audio." How do you diagnose it?</summary>

Instrument each hop: VAD end-of-speech, ASR final, LLM first token, LLM first sentence complete,
TTS first chunk, transport, playback buffer. Typical fixes: shorter first sentences, sentence
streaming, model warm-up, GPU or quantization for TTS, a faster turn detector, and reducing
buffer sizes.
</details>

<details><summary>H4. "Add a second voice." What changes?</summary>

Record with the same script process. Either train a separate model per voice (simplest) or make
it multi-speaker with a speaker embedding (`n_speakers > 1`, `gin_channels`), warm-started from
the single-voice model. Add `voice=` to the API, plus separate consent and model cards.
</details>

---

## I. About your project (be ready to tell this story)

<details><summary>I1. Tell me about Kural-TTS.</summary>

An open-source, pip-installable bilingual Tamil-English TTS with code-switching and Tanglish
input. I evaluated existing models (quality, speed, licenses), chose VITS with per-phoneme
language embeddings for CPU deployability and license control, and built:
- the text frontend (Tamil number sandhi, Tanglish transliteration, rule-based Tamil G2P);
- the recording and data pipeline;
- a resumable Colab trainer;
- ONNX export with parity checks;
- the runtime, a streaming server and a LiveKit plugin.

About 450 tests cover it, including an end-to-end train → export → pip runtime test.
</details>

<details><summary>I2. What was the hardest bug?</summary>

Two from the ONNX export. First, LayerNorm with a traced normalized shape failed to export.
Second, outputs didn't match PyTorch on short inputs. I first suspected numerical ceil() ties
in durations. Isolating the encoder and duration predictor showed they matched exactly. The real
cause: `torch.onnx.export` restores the module's previous training mode, so my train-mode wrapper
switched dropout back on in the reference model. Lesson: bisect by exporting subgraphs, and don't
trust the first plausible theory.
</details>

<details><summary>I3. Why not just use an existing Tamil TTS model?</summary>

MMS-TTS is CC-BY-NC. XTTS is non-commercial. IndicF5's data lineage is disputed. LLM-based models
(svara 3B) need GPUs. None handle Tanglish, and none give a consistent product voice we control.
The goal was commercial open release, running on a laptop CPU.
</details>

<details><summary>I4. What would you improve next?</summary>

Native review of G2P and Tanglish, a learned Tanglish transliterator and English OOV G2P, a
stochastic duration predictor for more natural rhythm, speaker-consistency QC across sessions,
INT8 quantization, watermarking, and a separate 500-sentence Tanglish test set.
</details>

<details><summary>I5. How did you make sure train-time and run-time inputs match?</summary>

The training dataset phonemizes raw text with the exact frontend the package ships. The recording
prompts show the frontend's spoken form. Symbol ids are frozen and versioned. The ONNX runtime
checks the version.
</details>

---

## Quick-fire glossary check

Define each in one sentence: ELBO · KL divergence · reparameterization · normalizing flow ·
Jacobian determinant · coupling layer · MAS · Viterbi · LSGAN · feature matching · weight norm ·
transposed convolution · receptive field · dilation · MRF · STFT · mel filterbank · LUFS · SNR ·
dBFS · G2P · IPA · allophone · sandhi · code-switching · transliteration · RTF · TTFA · MOS ·
CMOS · CER · ECAPA · ONNX · opset · execution provider · quantization · LoRA · RVQ · flow matching.
