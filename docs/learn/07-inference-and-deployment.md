# 7. Inference and deployment

## 7.1 From a training checkpoint to a shippable model

```mermaid
flowchart LR
    C[ckpt_N.pt<br/>G + D + optimizers] --> L[load generator only<br/>eval mode]
    L --> W[fold weight norm]
    W --> X[torch.onnx.export<br/>inference path only, dynamic axes]
    X --> V[verify vs PyTorch<br/>3 input lengths]
    V --> B[bundle: model.onnx + config.json]
    B --> P[pip package: OnnxVoice<br/>onnxruntime CPU/CUDA]
```

`training/export_onnx.py`. The ONNX graph signature:

| Input | Shape | Meaning |
|---|---|---|
| `input` | `[B, T]` int64 | phoneme ids (with BOS/EOS) |
| `input_lengths` | `[B]` int64 | valid lengths |
| `lang` | `[B, T]` int64 | language id per phoneme |
| `scales` | `[2]` float32 | `[noise_scale, length_scale]` |
| → `audio` | `[B, samples]` float32 | waveform in [−1, 1] |

`config.json` carries the sample rate, `symbols_version`, default scales and a format tag. The
runtime refuses a bundle whose symbol version doesn't match the package
(`runtime/onnx_voice.py`). That prevents silently garbled speech after an inventory change.

## 7.2 Why ONNX?

- **No PyTorch at runtime:** `onnxruntime` is a small wheel. Users `pip install` and run on CPU.
- **Cross-platform** (Windows, macOS, Linux) and **cross-language** (C++, C#, JS, mobile).
- **Optimizations:** graph fusion, constant folding, quantization, and execution providers (CUDA,
  DirectML, CoreML).

## 7.3 Export traps (both of these happened in this project)

**Tracing** records the operations executed for *one example input*. Anything computed in
Python rather than with tensor ops gets **frozen as a constant**:

| Trap | Symptom | Fix in Kural |
|---|---|---|
| `F.layer_norm(x, (x.size(-1),))` | Export error: normalized_shape "is not constant" | Store `channels` on the module and pass `(self.channels,)` |
| `int(lengths.max())` / Python `max()` on sizes | Output length frozen to the example's length | Keep sizes as tensors (`torch.arange(lengths.max())`); always-pad relative attention |
| **Module left in train mode** | ONNX and PyTorch outputs differ; dropout active | `wrapper.eval()`: `torch.onnx.export` *restores the previous mode afterwards*, and a fresh wrapper is in train mode |
| Data-dependent control flow (`if`, loops on tensor values) | Only one branch is exported | Rewrite with tensor ops, or use the dynamo exporter |
| Random ops (`randn_like`) | Non-reproducible checks | Verify with `noise_scale=0` |

**Always verify the export:** run ONNX Runtime and PyTorch on **several input lengths**
(including one much shorter than the export example) and compare. Kural's exporter does this
automatically and fails loudly (max abs diff about 1e-8 in practice).

## 7.4 Runtime performance

**RTF** (real-time factor) = time to synthesize ÷ duration of audio produced. VITS is
**non-autoregressive**: one forward pass for the whole sentence, so RTF is tiny on GPU and
real-time on CPU.

Ways to go faster:

| Technique | Gain | Risk |
|---|---|---|
| ONNX Runtime graph optimizations (`ORT_ENABLE_ALL`) | Free | None |
| fp16 model on GPU | ~2× | Small numeric differences |
| INT8 dynamic quantization (decoder convs) | Smaller and faster on CPU | Possible audible artifacts. Keep only if MOS drops ≤ 0.1 |
| Batching several sentences | Throughput | Latency for the first sentence |
| Smaller decoder ("small" variant) | Big CPU speedup | Quality |
| Thread tuning (`intra_op_num_threads`) | CPU efficiency | — |

## 7.5 Streaming: be precise about what it means

| Kind | How | First audio after | Kural |
|---|---|---|---|
| **None** | Synthesize the whole text, then play | Full synthesis time | `synthesize()` |
| **Sentence-level (chunked)** | Split into sentences, synthesize and send one at a time | First sentence's synthesis time | ✅ `stream()`, WebSocket, LiveKit |
| **Incremental / true streaming** | Generate audio while text is still arriving; emit within a sentence | Tens of ms | ❌ needs autoregressive or codec-LM models (e.g. Orpheus/SNAC) |

Never claim true streaming for VITS. It needs the full sentence to predict durations and
decode. Sentence chunking still gives low TTFA when the LLM writes a **short first sentence**.

## 7.6 Serving (`src/kural_tts/server/app.py`)

| Concern | Approach |
|---|---|
| Load once | The model loads at startup (FastAPI lifespan) and is **warmed up** with a dummy synthesis, so the first user doesn't pay the load and JIT cost |
| Readiness | `/health` returns 503 until warm. Orchestrators route traffic only when ready |
| Blocking work | ONNX inference runs in a thread (`asyncio.to_thread`) so the event loop stays responsive |
| Concurrency | A semaphore limits simultaneous syntheses (CPU/GPU contention) |
| Validation | Pydantic: text length, speed range, allowed languages and formats → 422 on bad input |
| Streaming | WebSocket sends binary PCM16 per sentence with `start` and `end` events and `time_to_first_audio` |
| **Barge-in** | The client sends `{"event":"cancel"}`. A single reader task owns the socket and puts messages on a queue, so checking for cancel never interrupts a pending receive (a subtle bug in the naive version) |
| Privacy | Logs record text **length**, never content. Binds to localhost by default |

## 7.7 Voice-agent integration

```mermaid
sequenceDiagram
    participant U as User
    participant VAD as VAD / turn detection
    participant ASR
    participant LLM
    participant TTS as Kural-TTS
    U->>VAD: speech ends
    VAD->>ASR: audio
    ASR->>LLM: transcript
    LLM-->>TTS: tokens (sentence 1 …)
    TTS-->>U: audio for sentence 1 (TTFA)
    LLM-->>TTS: sentence 2 …
    U->>TTS: interrupts (barge-in) → cancel remaining sentences
```

Latency budget = end-of-speech detection + ASR final + LLM time to first token + TTS first audio +
transport + playback. Aim for under about 1.2 s end of speech → first audio.

The **LiveKit plugin** (`integrations/livekit.py`) implements `tts.TTS.synthesize()` returning a
`ChunkedStream` that pushes PCM per sentence. LiveKit's `AgentSession` wraps non-streaming TTS in
its `StreamAdapter`, which splits incremental LLM text into sentences. Cancellation stops before
the next sentence.

## 7.8 Packaging and distribution

- **The package ships only runtime code and small data** (lexicons, CMUdict compressed to
  866 KB). Training code is not in the wheel.
- **Weights are downloaded on first use** from the Hugging Face Hub, pinned to an exact revision
  with **sha256 checksums** (`hub.py`), and cached locally. There is an offline mode and a local
  `model_path` override.
- **Optional extras:** `[gpu]`, `[server]` and `[agents]`, so a basic install stays small.
- **License hygiene:** CI fails if a GPL dependency enters the runtime (`pip-licenses`). Third-party
  data (CMUdict) ships with its license and is credited in NOTICE.
- **CI** tests on Windows, macOS and Linux across Python versions, builds the wheel, installs it
  in a clean environment, and runs the CLI.

## 7.9 Responsible release

- Model card: data summary, metrics, limitations, **prohibited uses** (`docs/MODEL_CARD.md`).
- A responsible-use license on the weights that matches the talent's consent.
- Audio watermarking (e.g. AudioSeal) so synthetic speech can be identified.
- Disclose synthetic speech in products where required.
