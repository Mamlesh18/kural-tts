# 9. Libraries and tools

Grouped by where they run. **Shipped** means the library is a runtime dependency of
`pip install kural-tts`. Everything else is only for training, data work or development.

## 9.1 Shipped runtime (kept small and permissively licensed)

| Library | What it does | Where Kural uses it |
|---|---|---|
| **numpy** | N-dimensional arrays | Audio buffers, concatenating sentences, PCM conversion |
| **onnxruntime** | Runs ONNX graphs on CPU (and CUDA/DirectML/CoreML providers) | `runtime/onnx_voice.py`: the whole inference |
| **soundfile** | Read and write WAV/FLAC (libsndfile) | `KuralTTS.save`, the server's WAV responses |
| **huggingface_hub** | Download model files from the Hub with caching | `hub.py: snapshot_download` with a pinned revision |
| `importlib.resources` (stdlib) | Read data files inside the installed package | Loading the Tanglish lexicon and CMUdict |
| `gzip`, `unicodedata`, `re` (stdlib) | Compressed lexicon, NFC normalization, tokenization | Frontend |

**Optional extras**

| Extra | Library | Use |
|---|---|---|
| `[gpu]` | onnxruntime-gpu | CUDA execution provider |
| `[server]` | **FastAPI** (web framework, Pydantic validation), **uvicorn** (ASGI server) | `kural-tts serve` |
| `[agents]` | **livekit-agents** | `KuralLiveKitTTS` plugin |

## 9.2 Training (`uv sync --group train`)

| Library | What it does | Where |
|---|---|---|
| **PyTorch** | Tensors, autograd, `nn` modules, AMP, `torch.stft`, ONNX exporter | All of `training/` |
| `torch.nn.utils.parametrizations.weight_norm` | Weight normalization (modern API) | Generator, discriminators, WaveNet |
| `torch.amp` (autocast, GradScaler) | Mixed precision | `train.py` |
| `torch.utils.data` (Dataset, DataLoader, Sampler) | Batching and parallel loading | `dataset.py` |
| `torch.utils.tensorboard` + **tensorboard** | Loss curves and **audio samples** in the browser | `train.py` |
| **librosa** | Audio analysis: **mel filterbank** (`librosa.filters.mel`), high-quality resampling | `audio.py`, `audio_qc.py` |
| **onnx** | ONNX model format (needed by the exporter) | `export_onnx.py` |
| **PyYAML** | Config files | `config.py` |
| **tqdm** | Progress bars | Scripts |

## 9.3 Data and recording

| Library | What it does | Where |
|---|---|---|
| **pyloudnorm** | ITU-R BS.1770 integrated loudness (LUFS) | `audio_qc.py: loudness_lufs` |
| **soxr** (via librosa `res_type="soxr_hq"`) | High-quality sample-rate conversion | 48 kHz → 22.05 kHz |
| **sounddevice** (PortAudio) | Microphone recording and playback | `recording/recorder.py` |
| `hashlib` (stdlib) | sha256 of raw files and stable split hashing | `build.py` |

## 9.4 Evaluation and baselines (separate venvs on Colab)

| Library / model | Use |
|---|---|
| **transformers** | Runs MMS-TTS (`VitsModel`), Whisper ASR, IndicConformer |
| **parler-tts** | Indic Parler-TTS baseline |
| **coqui-tts** (Idiap fork) | English VITS baseline |
| **snac** | Decodes Orpheus/svara audio tokens to waveform |
| **Whisper large-v3** | English ASR for WER |
| **IndicConformer** (AI4Bharat) | Tamil ASR for CER |
| **UTMOS** (via SpeechMOS on torch.hub) | Predicted MOS |
| ECAPA-TDNN / WavLM-SV | Speaker similarity (planned) |
| torchaudio `MMS_FA` | CTC forced alignment for QC (planned) |

## 9.5 Development tooling

| Tool | What it does |
|---|---|
| **uv** | Fast Python package and environment manager. `pyproject.toml` + `uv.lock` give reproducible installs, and dependency groups (`dev`, `data`, `train`, `record`) keep the runtime small |
| **hatchling** | Build backend that produces the wheel and sdist |
| **pytest** | Tests: unit through end-to-end. `importorskip` skips torch tests where torch isn't installed |
| **ruff** | Linter and formatter |
| **pre-commit** | Runs ruff and file hygiene before each commit |
| **GitHub Actions** | CI: multi-OS tests, wheel build and clean install, license check, a CPU-torch training job |
| **pip-licenses** | Fails CI if a GPL dependency enters the runtime |
| **Google Colab** | Rented GPUs (T4/L4/A100). Drive for persistence |

## 9.6 Algorithms and data you should be able to explain

| Item | One line |
|---|---|
| STFT | Windowed FFTs over time giving magnitude and phase per frame |
| Mel filterbank | Triangular filters spaced on the perceptual mel scale |
| CMUdict / ARPAbet | 126k-word English pronouncing dictionary with stress-marked phones |
| IPA | Universal phonetic alphabet. Kural's shared symbol set |
| Monotonic Alignment Search | Viterbi-style DP for the most likely monotonic text-to-frame alignment |
| Normalizing flow | Invertible network with a tractable density change |
| LSGAN | GAN with least-squares losses |
| Levenshtein distance | Minimum edits between sequences: the basis of CER and WER |
| Lazy greedy set cover | Coverage-maximizing sentence selection with a re-scored heap |
| RVQ codecs | Stacked quantizers turning audio into discrete tokens (for codec-LM TTS) |
