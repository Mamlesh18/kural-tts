# 2. Data: collecting and preparing a TTS dataset

> In TTS, **data quality limits model quality**. A clean 10-hour single-speaker dataset beats
> 100 hours of noisy, inconsistent audio for a single-voice product. Most of the craft is here.

## 2.1 Types of TTS datasets

| Type | Examples | Use | Pros | Cons |
|---|---|---|---|---|
| **Single-speaker studio** | LJSpeech (24 h, English), **Kural's Sahithi data** | One high-quality product voice | Consistent, clean, full control and consent | Expensive to record |
| **Multi-speaker studio** | VCTK (110 speakers), IndicTTS | Multi-voice models, speaker embeddings | Voice variety | Less data per speaker |
| **Audiobook / found** | LibriTTS, MLS | Pre-training, zero-shot models | Huge and cheap | Reading style, noise, uneven transcripts |
| **Crowdsourced or ASR corpora** | IndicVoices-R, Common Voice | Low-resource languages | Many languages | Variable mics and noise; built for ASR, not TTS |
| **Synthetic / distilled** | Audio from a bigger TTS | Data augmentation | Unlimited | Inherits the teacher's flaws; licensing |

**Licensing matters as much as quality.** A model trained on CC-BY-NC data inherits the
non-commercial restriction in practice. That is why Kural records its own voice with an explicit
open-release consent (`recording/consent_template.md`).

## 2.2 How much data?

| Goal | Typical amount (one speaker) |
|---|---|
| Zero-shot voice cloning with a big pretrained model | 5–30 s reference clip (no training) |
| Speaker adaptation / fine-tune of a pretrained multi-speaker model | 10 min – 2 h |
| Fine-tune a pretrained single-language VITS to a new voice | 1–5 h |
| **Train a new language plus voice for VITS from a warm start (Kural)** | **10–20 h** |
| Train from scratch, high quality | 20 h+ single speaker, or hundreds of hours multi-speaker |

Kural plans about **15 h**: roughly 40% Tamil, 35% English and 25% code-switched, starting with a
**1 h pilot** to validate the whole pipeline before spending the full recording budget.

## 2.3 Designing the recording script

You cannot record "everything", so you **choose sentences that cover the sound system**.

### Phonetic coverage

A language has about 40 phonemes, but sounds change with their neighbours (coarticulation). So
coverage is measured on **pairs** of phones (diphones) or triples (triphones). Kural measures
**language-tagged phone pairs**: `(phone_a, lang_a, phone_b, lang_b)`. A pair that crosses a
Tamil→English switch counts as its own unit, which deliberately covers code-switch boundaries.

### Greedy selection (set cover)

Choosing the minimal set of sentences that covers every unit is the NP-hard *set cover* problem.
The standard practical answer is **greedy**: repeatedly take the sentence with the best gain per
unit of cost.

```
score(sentence) = Σ over its units  1 / (1 + times_already_covered(unit))
                  ─────────────────────────────────────────────────────
                               estimated seconds
```

`recording/make_script.py` implements this with a **lazy greedy** heap. Scores only go down as
coverage grows, so a stale score is an upper bound and can be re-evaluated only when it reaches
the top. Selection runs per category (TA, EN, CS) within hour quotas.

### What else the script must contain

- **Sentence types:** statements, wh-questions, yes/no questions (different intonation),
  exclamations, lists, and short replies ("சரி", "Okay, got it").
- **Domain material:** numbers, dates, currency, phone numbers, OTPs, names and abbreviations.
  A voice agent says these constantly, so `recording/templates.py` generates them.
- **Lengths:** about 3–12 s per utterance. Too short gives little context; too long risks GPU
  memory problems and alignment errors.
- **Read the spoken form.** If the prompt says "₹2,499", the speaker might say it several ways.
  Kural shows the speaker the frontend's verbalization (the `say` column) so the **audio matches
  the phonemes the model is trained on**. Training-inference consistency is a recurring theme.

## 2.4 Recording

| Factor | Practice | Failure it prevents |
|---|---|---|
| Room | Treated room, noise floor below −60 dBFS, no AC or fans | Noise and reverb baked into the voice |
| Mic | Large-diaphragm condenser and pop filter | Plosive bursts ("p", "b") |
| **Consistency** | **Fixed** distance (15–20 cm) and **fixed** gain for the whole project | Timbre and level drift between sessions |
| Levels | Peaks around −12 to −6 dBFS | Clipping (unrecoverable) or noise |
| Format | 48 kHz / 24-bit mono WAV, **one file per prompt** | Segmentation and alignment headaches |
| Room tone | 2–3 s of silence per session | Gives a noise reference for SNR |
| Anchors | Same 10 sentences at every session | Lets you detect voice drift (fatigue, a cold) |
| Sessions | 2.5–3 h, a break every 45 min | Tired voice and inconsistency |

Kural's recorder (`recording/recorder.py`) enforces one-file-per-prompt, room tone, level
warnings, retakes and resume.

## 2.5 The data pipeline (raw → training-ready)

```mermaid
flowchart TD
    R[raw/**/prompt_id.wav<br/>+ extra takes] --> L[Load, mono, resample 48k→22.05k<br/>soxr high quality]
    L --> Q1[Measure clipping on the raw signal]
    L --> TR[Trim leading/trailing silence<br/>keep 150 ms padding]
    TR --> LN[Loudness normalize to −23 LUFS<br/>peak-limit −1 dBFS]
    LN --> M[Measure: duration, SNR, longest pause]
    M --> J{Judge}
    J -->|clipping, too short/long, SNR < 25 dB| REJ[reject]
    J -->|SNR 25–35 dB, pause > 1.5 s| REV[review]
    J --> PASS[pass]
    PASS --> RATE[Speaking-rate outliers → review]
    RATE --> DUP[Duplicate text → keep best SNR]
    DUP --> EV[Text in eval set → reject]
    EV --> SPLIT[Hash-based split + locked test set]
    SPLIT --> MAN[manifests/*.jsonl + qc_report.md]
```

Implemented in `training/data_pipeline/build.py` and `audio_qc.py`. Key ideas:

- **Measure clipping before normalizing.** Normalizing can hide the full-scale samples.
- **SNR estimate without a separate noise file:** compare the loudest 50% of frames (speech)
  with the quietest 10% (noise floor).
- **Best-take selection:** when there are several takes of a prompt, keep the highest SNR.
- **Speaking-rate outliers** (characters per second more than 3σ from the category mean) often
  mean a misread or the wrong prompt.
- **Deterministic and idempotent:** the same raw input always gives the same manifests (tested).

### Manifests

One JSON line per utterance. This is the contract between data and training:

```json
{"id": "cs_s03_0412", "audio": "wavs/cs_s03_0412.wav", "text": "நாளைக்கு meeting 10 மணிக்கு.",
 "category": "cs", "speaker": "sahithi", "sr": 22050, "duration": 2.84, "snr_db": 41.2,
 "status": "pass", "split": "train", "raw_sha256": "…"}
```

The **raw text** is stored, and the training dataset runs the same frontend as the shipped
package (`training/dataset.py`). That way train-time and run-time phonemes are identical by
construction.

## 2.6 Alignment and transcripts

TTS needs to know which sound is where. There are three strategies:

| Strategy | How | Used by |
|---|---|---|
| **External forced alignment** | MFA (Kaldi-based) or CTC aligners (`torchaudio` MMS_FA) give phone timings, then train on them | FastSpeech 2 |
| **Learned attention** | The decoder attends over text | Tacotron 2 (fragile) |
| **Learned monotonic alignment** | MAS finds the best monotonic path during training | Glow-TTS, **VITS / Kural** |

Because VITS learns alignment internally, Kural needs **no external aligner for training**.
Forced alignment and ASR are still useful for **QC**: a high CER between an ASR transcript and
the prompt flags misreads.

**Transcripts must match what was actually said.** If the speaker said "two thousand four
hundred" but the text says "2,499 rupees", the model learns a mismatch. Fix it in a corrections
file, never by hand-editing audio.

## 2.7 Splits and leakage

- **Train / val / test**, for example 95 / 2 / 3%.
- **Hash-based assignment** (`sha1(id)` → fraction) means adding new sessions never moves an
  old utterance to a different split.
- **A locked test set** (`test_ids.lock`) means test membership never changes once written.
- **Eval-set exclusion:** any training sentence whose normalized text matches the frozen eval
  sentences is rejected. Otherwise you would test on training data and your numbers would lie.
- Use **separate** sentences for model selection (val) and final reporting (test).

## 2.8 Consent, privacy and ethics

A voice is personal data and a biometric identifier. For a model that will be **publicly
released**:

- Get explicit consent for recording, training **and** public commercial release, stating that
  release cannot be recalled.
- Pay fairly. A perpetual release is worth more than a session fee.
- Release the **weights** with a responsible-use license (no impersonation, no fraud), add a
  watermark, and provide a takedown contact.
- Never commit raw audio to git. Store it encrypted with access control.

See `recording/consent_template.md`. Interviewers increasingly ask about this.
