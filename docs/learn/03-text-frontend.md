# 3. The text frontend

The frontend turns raw text into the exact symbol sequence the model consumes. **Errors here
can't be fixed by training.** If the frontend says "two thousand four hundred" but the speaker
said "twenty-four ninety-nine", the model is trained on a lie.

```mermaid
flowchart LR
    A[raw text] --> B[cleanup<br/>NFC, zero-width, Tamil digits]
    B --> C[tokenize<br/>typed tokens + glued suffixes]
    C --> D[language ID<br/>ta / en / Tanglish]
    D --> E[Tanglish → Tamil script]
    E --> F[verbalize<br/>numbers, ₹, dates, acronyms]
    F --> G[spans<br/>text + lang + joined]
    G --> H[G2P<br/>Tamil rules / CMUdict]
    H --> I["(phoneme, lang) sequence<br/>→ ids + language ids"]
```

Run any stage yourself:

```bash
uv run kural-tts "Sir, unga account-la ₹2,499 debit aachu" --normalize   # spans
uv run kural-tts "Sir, unga account-la ₹2,499 debit aachu" --phonemes    # model input
```

## 3.1 Unicode cleanup (`text/cleanup.py`)

- **NFC normalization.** The same visible Tamil letter can be encoded in several byte sequences
  (for example `கொ` as one composed form, or `க + ெ + ா`). NFC picks one canonical form so lookups
  and rules work.
- **Zero-width characters** (ZWJ, ZWNJ, BOM, soft hyphen) affect rendering only. Remove them.
- **Tamil digits** `௦–௯` become `0–9` so a single number verbalizer handles both.
- **Typography:** curly quotes become straight quotes, an em-dash becomes a pause.

## 3.2 Tokenization (`text/tokenize.py`)

Regex-based typed tokens: `email | currency | phone | time | percent | ordinal | number | ta |
latin | punct`. Order matters, so `₹1,50,000` must match as currency before number.

A subtle but important feature is **glued suffixes**. Tamil attaches case markers to numbers and
English words: `15ஆம்` (15th), `office-ல` (in the office), `GB-க்கு`. The tokenizer marks these
Tamil pieces as `attached`, so they are verbalized and pronounced as part of the previous word
(பதினைந்தாம், "office-la"), with no pause in between.

## 3.3 Language identification and code-switching (`text/langid.py`)

| Input | Decision |
|---|---|
| Tamil-script token | `ta`. Script is unambiguous (Unicode block U+0B80–U+0BFF) |
| Latin token in the Tanglish lexicon | Tanglish: transliterate to Tamil script, `lang=ta` |
| Latin token that is **also** English (`pal`, `naan`, `sari`, `la`) | **Ambiguous**: decide from context |
| Unknown Latin with Tamil-like endings (`-unga`, `-ren`, `zh`) | Weak Tanglish: needs supporting context |
| Other Latin | `en` |
| Numbers | Language of an attached suffix, else the next word, else the previous word |

**Context resolution:** a ±3-word window scores neighbours: +1 for unambiguous Tanglish,
+0.5 for Tamil script, −0.5 for lowercase English. Capitalised unknown words count 0, because they
are probably names. If the sentence already has clear Tanglish, ambiguous words lean Tanglish
unless their neighbours are strongly English.

```
"pal vali romba iruku"  → pal = பல் (tooth)     neighbours are Tanglish
"my pal is here"        → pal = English "pal"   neighbours are English
```

Why per-token language? A sentence like *"நாளைக்கு meeting பத்து மணிக்கு"* must pronounce
"meeting" with English phonology and the rest with Tamil. Kural keeps a **language id for every
phoneme** through to the model (chapter 4).

## 3.4 Tanglish (romanized Tamil) → Tamil script (`text/tanglish.py`)

Voice-agent LLMs often write Tamil in Latin letters ("naan office ku varen"). Romanization is
lossy and inconsistent (`enna`/`ena`, and `aa` vs `a` for vowel length), so:

1. A **lexicon first:** about 270 curated spellings of frequent colloquial words, with variants
   (`data/lexicon/tanglish.tsv`).
2. A **rule-based fallback:** greedy longest-match of letter clusters to Tamil (`zh→ழ`, `th→த`,
   `nj→ஞ்ச`). Context decides `n` (ண before ட, ந before த or at word start, otherwise ன). It
   guesses vowel length, which is why the lexicon matters.
3. **Planned v1:** a small char-level seq2seq model (ONNX) trained on Aksharantar transliteration pairs.

This is a classic **"lexicon + rules now, learned model later"** pattern. Ship something
testable, then measure, then replace the weakest stage.

## 3.5 Text normalization (verbalization)

Turn non-standard words into spoken words. The verbalizer depends on the language:

| Input | English context | Tamil context |
|---|---|---|
| `₹1,50,000` | one lakh fifty thousand rupees | ஒரு லட்சத்து ஐம்பதாயிரம் ரூபாய் |
| `10:30` | ten thirty | பத்தரை (spoken half-hour) |
| `15th` / `15ஆம்` | fifteenth | பதினைந்தாம் |
| `8.5%` | eight point five percent | எட்டு புள்ளி ஐந்து சதவீதம் |
| `044-2345-6789` | zero four four, two three four five, … | digit by digit, grouped |
| `SBI` | S B I (spelled) | (English token) |
| `Dr.` / `டாக்.` | Doctor | டாக்டர் |

**Tamil numbers are morphologically rich.** Tens and hundreds take combining forms (இருபது →
இருபத்து, நூறு → நூற்று), and vowel **sandhi** merges words: இருபத்து + ஒன்று → இருபத்தொன்று.
`text/tamil_script.py: attach_vowel` implements the merge rules (drop the final ு or the pulli,
or insert a glide ய or வ). `text/numbers_ta.py` builds the Indian system (ஆயிரம், லட்சம், கோடி).

**Indian digit grouping:** "1,50,000" means 1.5 lakh. "150,000" is Western grouping, and Kural
detects which one it is (`numbers_en.grouping_system`).

Production frontends (Google, NVIDIA NeMo) use **WFST grammars** for this. Rules in Python are
fine at this scale and much easier to test.

## 3.6 Grapheme-to-phoneme (G2P)

### Why phonemes rather than characters?

Character-input TTS works when spelling ≈ pronunciation (Tamil is close) and you have plenty of
data. Phonemes help when:
- spelling is irregular (English "though/through/tough");
- several languages share one model, since a shared IPA inventory lets related sounds share
  parameters;
- you need **control**, because you can fix a mispronunciation in the lexicon without retraining.

### Tamil G2P: rules (`text/g2p_ta.py`)

Tamil script is nearly phonemic, but the **five plain stops** have position-dependent allophones:

| Position | க | ச | ட | த | ப |
|---|---|---|---|---|---|
| word-initial | k | s (Chennai) | ʈ | t̪ | p |
| geminate க்க | k | tʃ | ʈ | t̪ | p |
| after nasal ங்க | ɡ | dʒ | ɖ | d̪ | b |
| after ய ர ல வ ழ ள | ɡ | s | ɖ | d̪ | b |
| between vowels | ɣ | s | ɖ | ð | b |

Plus ற்ற → `t r`, ன்ற → `n d r`, ஃப → `f`, and the word-final reduced உ → `ɯ`
(kutriyalukaram). The implementation parses each word into units of *(consonant, vowel |
pulli)* and decides each consonant from its neighbours.

> A generic phonemizer such as espeak-ng would get many of these wrong. espeak-ng is also
> **GPL**, which would conflict with a permissive package license. Both are reasons Kural wrote
> its own.

### English G2P (`text/g2p_en.py`)

1. **CMUdict** lookup (126k words, ARPAbet) converted to IPA with stress marks:
   `M IY1 T IH0 NG → m ˈ i t ɪ ŋ`. Unstressed AH and ER become schwa `ə` and `ɚ`.
2. Single capitals (spelled acronyms) use **Indian English letter names** (Z = "zed").
3. Hyphenated words are split and looked up part by part.
4. **Out-of-vocabulary** words are mostly Indian names (Velachery, Aadhaar). They go through
   Tanglish transliteration and Tamil G2P and are tagged `ta`, because that is how the speaker
   says them. True English OOVs need a learned G2P (a seq2seq model trained on CMUdict), which is
   planned.

## 3.7 The symbol inventory (`text/symbols.py`)

```
specials:   _ (pad)  ^ (BOS)  $ (EOS)  " " (word boundary)
pauses:     , . ? !
stress:     ˈ ˌ
phones:     41 English IPA + 24 Tamil-only IPA (shared sounds use one symbol) = 75 total
langs:      en = 0, ta = 1
```

Design rules:
- **The ids are frozen.** The embedding table rows are the model's parameters, so reordering
  symbols silently scrambles a trained model. Append new symbols only, bump `SYMBOLS_VERSION`,
  and the runtime refuses mismatched voices (`IncompatibleModelError`). A test pins the ids.
- **Shared symbols plus a language id.** `t` in English and `t` in Tamil ற்ற use one symbol.
  The per-phoneme language embedding lets the model learn how Sahithi realizes each one.
- **Punctuation as pause tokens** gives the model prosodic cues (`?` → rising intonation).

## 3.8 Testing a frontend

The frontend is deterministic and pure Python, so it is the most testable part of a TTS system.
Kural has hundreds of unit tests:
- number tables (0, 11, 21, 99, 101, 1000, 1001, 21000, 1,50,000, …);
- sandhi cases;
- every allophone rule;
- language-ID decisions;
- a regression test over all 80 feasibility sentences asserting **invariants** (no digits or
  symbols left, English spans contain no Tamil script). These avoid exact outputs so the frontend
  is not tuned to the eval set.

Bugs found this way during development:
- `account-la` was read as the English word "la";
- names ending in `-y` produced a consonant;
- particles after numbers (`10:30 ku`) didn't attach.
