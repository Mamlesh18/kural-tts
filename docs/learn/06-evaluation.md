# 6. Evaluating TTS

TTS quality is ultimately **perceptual**. Automatic metrics are proxies: cheap, repeatable and
useful for catching regressions, but they never replace listening.

## 6.1 Subjective (human) evaluation

| Test | Question to listeners | Scale | Use |
|---|---|---|---|
| **MOS** (ITU-T P.800) | "How natural is this?" | 1–5 | Absolute quality. Report the mean with a 95% confidence interval |
| **CMOS** | "Is B better or worse than A?" | −3…+3 | Small differences between two systems (more sensitive than MOS) |
| **SMOS** | "Is this the same speaker as the reference?" | 1–5 | Speaker identity, e.g. Tamil vs English output sounding like one person |
| **MUSHRA** (ITU-R BS.1534) | Rate several systems side by side, hidden reference and anchor | 0–100 | Fine-grained comparisons |
| **Pronunciation tally** | Count mispronounced words | count | Essential for Tamil, which ASR metrics underrate |
| **Switch naturalness** (Kural) | "Does the voice switch language smoothly?" | 1–5 | Code-switching quality |

Good practice:
- **Blind and randomized:** listeners must not know which system produced a clip.
  `scripts/baseline/make_listening_test.py` renames clips randomly and keeps the key separate.
- **Native listeners** for each language: at least 8, ideally 15+.
- Include **real recordings** as an upper anchor. If they score 4.4, a system at 4.2 is close to
  the ceiling.
- Use the same sentences for every system, with enough of them (100+ per category for MOS).

## 6.2 Objective metrics

### Intelligibility: ASR-based CER / WER

Run speech recognition on the synthesized audio and compare the transcript with the input text:

```
CER = edit_distance(reference_chars, hypothesis_chars) / len(reference_chars)
WER = edit_distance(reference_words, hypothesis_words) / len(reference_words)
```

`scripts/baseline/common.py` implements Levenshtein distance and the text normalization
(NFC, casefold, drop punctuation, **keep Tamil vowel signs**).

Things to know:
- **ASR errors count against the TTS.** Use a strong ASR per language: Whisper large-v3 for
  English, an Indic model (IndicConformer) for Tamil.
- **Code-switched audio is hard for ASR.** English words come back transliterated, inflating
  CER. The bias is the same for every system, so CER compares systems but isn't absolute.
- **Script matters:** for Tanglish input, compare against the Tamil-script reference, because
  ASR outputs Tamil script (`score.py: reference_text`).
- Normalize numbers consistently. "₹2,499" in the reference vs "two thousand…" in the ASR
  output creates false errors.

### Naturalness predictors

**UTMOS** and similar models predict MOS from audio. They correlate reasonably with humans for
English but are unreliable for other languages and for comparing very different systems. Use
them for regression tracking, not final claims.

### Speaker similarity (SECS)

Embed real and synthetic audio with a speaker-verification model (ECAPA-TDNN, WavLM-SV) and
take the **cosine similarity**. In a bilingual voice, compare *Tamil output vs English output*
with *real Tamil vs real English recordings*. A large gap means the voice changes with language.

### Prosody and timing

- **F0 (pitch) statistics:** variance that is too low means monotone.
- **Duration ratio:** synthesized vs real duration for the same sentence.
- **Pause placement** at commas and full stops.

### Performance

| Metric | Definition | Kural target |
|---|---|---|
| **RTF** | synthesis time ÷ audio duration | < 0.05 GPU, < 0.3 on a 4-core CPU |
| **TTFA** | request → first audio chunk | < 300 ms CPU, < 100 ms GPU |
| Peak memory | RAM or VRAM | small enough for a laptop |
| Load time | first call | < 2 s after download |

## 6.3 Evaluation hygiene

- **Freeze the eval sets** (`eval/sentences/*.tsv`) and never train on them. The data pipeline
  rejects matching training sentences (`eval_overlap`).
- **Cover the hard cases:** numbers, dates, currency, names, abbreviations, questions, long
  sentences, code-switching in both directions, and Tanglish spellings.
- **Compare against baselines** on the same sentences. Kural renders its voice in the same
  format as the Phase 1 baselines (`scripts/eval/render_eval_set.py`), so everything lands in
  one table.
- **Release bar** (from `docs/PLAN.md`): MOS ≥ 4.0 per category, SMOS ≥ 4.0, Tamil CER ≤ 4%,
  English WER ≤ 3%, code-switched CER ≤ 6%, and no severe errors on the 50 most common agent phrases.

## 6.4 Testing the system, not just the model

Software tests protect the pipeline that produces the model:

| Layer | Kural example |
|---|---|
| Unit | Tamil number tables, sandhi, G2P allophones, attention index math |
| Property / invariant | Frontend outputs no digits; spans never mix scripts |
| Algorithm vs reference | MAS vs a brute-force DP |
| Integration | Train 5 steps, kill, resume; export ONNX and compare with PyTorch |
| End to end | Checkpoint → ONNX → `pip` runtime → WAV in a clean virtualenv |
| Contract | Symbol ids frozen; runtime rejects mismatched voices |
