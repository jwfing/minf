<h1 align="center">mINF</h1>

<p align="center"><strong>Metal-native LLM inference for Apple Silicon.</strong></p>

<p align="center">
  <a href="#supported-models">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="#run-a-model">Use</a> ·
  <a href="#contributing">Contributing</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-111111" alt="Apple Silicon">
  <img src="https://img.shields.io/badge/Metal-4-5b5bff" alt="Metal 4">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT license"></a>
</p>

mINF is a focused inference engine for Apple Silicon. It runs the full model forward pass on the GPU through Metal 4 and hand-written MSL kernels. The CPU only tokenizes, samples, and schedules.

mINF optimizes a few specific models (Qwen3.8-27B, Qwen4-35B-A3B and Inkling 2 Mini) instead of providing a general model runtime. It has no third-party runtime dependencies. The binary links only Metal, Foundation, Accelerate, and IOKit.

## Why mINF

- **Metal-native execution.** mINF uses Metal 4 command queues, residency sets, GPU addresses, and offline-compiled kernels.
- **Model-specific kernels.** Qwen uses int8 × int4 matrix-unit prefill and MTP or DSpine speculative decoding. Inkling keeps its native NVFP4 and MXFP8 expert weights and groups prefill tokens by expert.
- **Low CPU overhead.** Decode submits once per token and keeps weight reads on the GPU. Submit and synchronization use 0.18% of Qwen decode time and 1.6% of Inkling decode time on the test machine.
- **Local serving.** The built-in server exposes an OpenAI-compatible chat completions API with streaming, reasoning content, and tool calls.
- **Prompt caching.** mINF can save and restore Qwen and Inkling model state for repeated prompt prefixes.
- **No runtime weight conversion.** `minf convert` writes a memory-mapped `model.mtw` file with weights arranged for the GPU kernels.
- **Per-device tuning.** `minf device` reports Metal capabilities. `minf tune` measures Inkling prefill settings for the current Mac.

## Supported models

| Model | Source weights | mINF format | Memory at 32K context |
| --- | --- | --- | ---: |
| **Inkling 2 Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Q8_0 dense weights, native NVFP4 and MXFP8 experts | about 21.2 GB |
| **Qwen3.8-27B** | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | MLX affine 4-bit weights in `model.mtw` | about 18.4 GB |
| **Qwen4-35B-A3B** (text only) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) | MLX affine 4-bit weights in `model.mtw` (31.3 GB file) | – |

Qwen also supports the IQ3_S file from [`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF). Add [`mlx-community/Qwen3.8-27B-MTP-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit) during conversion to enable MTP speculative decoding.

Inkling can use the DSpark Q8_0 draft from [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) for speculative decoding (`--dspark`). Qwen4-35B-A3B is a mixture-of-experts model (256 experts, top 8, plus a shared expert) with 30 DeltaNet and 10 attention layers, four hyper-connection streams, PLE n-gram embeddings, and a QSA indexer that limits attention to 2048 selected tokens on long contexts. mINF runs its decode, batched prefill and indexer on the GPU. Speculative decoding, the prompt cache and vision input are not supported for Qwen4 yet. See the [Inkling model guide](docs/inkling.md) and the [Qwen model guide](docs/qwen.md) for weight layouts and engine details.

## Benchmarks

The following results come from a Mac mini with an Apple M5 Pro, a 16-core GPU, and 48 GB of unified memory, measured on November 29, 2026 with [NVIDIA AIPerf](https://github.com/ai-dynamo/aiperf) 0.14.0. One client sends streaming requests to each engine's OpenAI-compatible API at concurrency 1. Prompts come from AIPerf's synthetic coding corpus, and every output runs to its full length (`ignore_eos`). Requests use each model's recommended sampling settings (temperature 1.0) with thinking off. Each cell is 3 trials of 3 requests. The comparison uses ollama 0.40.17 and oMLX 0.8.3.

Higher decode throughput is better. Lower time to first token (TTFT) and request latency are better.

### Qwen3.8-27B

<p align="center">
  <img src="docs/media/benchmark-qwen.svg" alt="Qwen3.8-27B AIPerf benchmark. mINF decodes 37.2, 34.9, 33.9 and 31.3 tokens per second at 1K, 4K, 16K and 32K input tokens, against 35.2, 34.6, 33.4 and 34.4 for ollama, and has the lower time to first token at every length.">
</p>

| Input × output tokens | Engine | TTFT | Decode | Request latency |
| --- | --- | ---: | ---: | ---: |
| 1024 × 256 | **mINF** | **2.61 s** | **37.2 tok/s** | **9.5 s** |
| | ollama | 2.75 s | 35.2 tok/s | 10.0 s |
| 4096 × 512 | **mINF** | **9.49 s** | **34.9 tok/s** | **24.1 s** |
| | ollama | 10.61 s | 34.6 tok/s | 25.4 s |
| 16384 × 1024 | **mINF** | **39.97 s** | **33.9 tok/s** | **70.1 s** |
| | ollama | 44.42 s | 33.4 tok/s | 75.2 s |
| 32768 × 1024 | **mINF** | **86.89 s** | 31.3 tok/s | **119.7 s** |
| | ollama | 95.56 s | **34.4 tok/s** | 124.2 s |

Both engines use MTP speculative sampling with adaptive draft lengths. mINF uses the MLX 4-bit model and MTP head, and ollama uses NVFP4 weights. Speculative decode rates vary between trials by about ±1–5 tok/s.

### Inkling 2 Mini

<p align="center">
  <img src="docs/media/benchmark-inkling.svg" alt="Inkling 2 Mini AIPerf benchmark. mINF decodes 48.2, 46.6, 43.3 and 39.4 tokens per second at 1K, 4K, 16K and 32K input tokens, against 33.0, 33.1, 31.7 and 29.0 for oMLX, and has the lower time to first token at every length.">
</p>

| Input × output tokens | Engine | TTFT | Decode | Request latency |
| --- | --- | ---: | ---: | ---: |
| 1024 × 256 | **mINF** | **1.11 s** | **48.2 tok/s** | **6.4 s** |
| | oMLX | 1.17 s | 33.0 tok/s | 8.9 s |
| 4096 × 512 | **mINF** | **4.21 s** | **46.6 tok/s** | **15.2 s** |
| | oMLX | 4.34 s | 33.1 tok/s | 19.8 s |
| 16384 × 1024 | **mINF** | **17.13 s** | **43.3 tok/s** | **40.7 s** |
| | oMLX | 17.42 s | 31.7 tok/s | 49.7 s |
| 32768 × 1024 | **mINF** | **36.48 s** | **39.4 tok/s** | **62.4 s** |
| | oMLX | 37.00 s | 29.0 tok/s | 72.4 s |

mINF decodes Inkling one token per step. oMLX uses its MTP draft. The mINF weights contain Q8_0 dense matrices and native expert bytes, and oMLX uses BF16 dense weights with native experts. ollama is not included for Inkling.

### Qwen4-35B-A3B

This comparison uses a different method from the AIPerf runs above. [`bench/e2e_chat.py`](bench/e2e_chat.py) sends greedy chat requests (thinking off, 256 output tokens) to each engine's OpenAI-compatible API: a short prompt and a long prompt of 1674 tokens, 3 runs each. Both engines ran back to back in one session on December 6, 2026 on the same Mac mini. mINF runs `minf serve --cache-gb 0`, and oMLX 0.8.5 runs with `--no-cache` and plain decode (no MTP). Each cell gives the range over the runs.

| Engine | Short TTFT | Short decode | Long TTFT | Long decode |
| --- | ---: | ---: | ---: | ---: |
| **mINF** | **0.083–0.084 s** | **96.9–102.8 tok/s** | 0.694–0.696 s | **99.2–99.4 tok/s** |
| oMLX 0.8.5 | 0.121–0.122 s | 97.1–98.0 tok/s | **0.626–0.634 s** | 95.3–96.2 tok/s |

mINF matches or beats oMLX on decode (3–4% faster on the long prompt) and has 32% lower TTFT on the short prompt. Its TTFT on the long prompt is about 10% behind oMLX. Both engines use the MLX 4-bit weights; oMLX runs BF16 activations. `minf bench -p 1674` prefills 1673 tokens at 2465 tok/s.

The engines use different weight formats and chat templates, so these numbers compare speed, not output quality. See the [AIPerf method and full results](bench/aiperf.md), the [performance notes](docs/performance.md), and the [regression benchmark](bench/regression.md).

## Download a release

Each [GitHub release](https://github.com/jwfing/minf/releases) has a prebuilt `minf-macos-arm64.tar.gz` for Apple Silicon Macs on macOS 26 or later. It contains `minf` and `minf.metallib`, which must stay in the same directory.

```sh
curl -L https://github.com/jwfing/minf/releases/latest/download/minf-macos-arm64.tar.gz | tar xz
minf-macos-arm64/minf device
```

The binary is ad-hoc signed, not notarized. If you download the archive with a browser, remove the quarantine attribute before running it: `xattr -dr com.apple.quarantine minf-macos-arm64`. The examples below use `build/minf`; replace it with the path to the downloaded `minf`. You can link `minf` into a directory on your `PATH`; it finds `minf.metallib` next to the real file.

## Build from source

### Requirements

- A Mac with Apple Silicon and Metal 4 support, on macOS 26 or later
- Xcode or Xcode Command Line Tools with `xcrun metal`
- CMake 3.28 or later
- Enough unified memory for the selected model
- `uv` if you use the download steps below

### Build

```sh
git clone https://github.com/jwfing/minf.git
cd minf
cmake -S . -B build
cmake --build build -j
```

The build produces `build/minf` and `build/minf.metallib`. `minf` loads `minf.metallib` from its own directory. The build targets every Apple Silicon CPU and macOS 26 or later.

### Install the model download tool

The runtime does not need Python. Use the Hugging Face CLI only to download model files:

```sh
export UV_PYTHON_INSTALL_DIR="$PWD/third_party/uv-python"
export UV_CACHE_DIR="$PWD/.tmp/uv-cache"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python huggingface_hub
```

## Run a model

### Inkling 2 Mini

Download and convert the model:

```sh
.venv/bin/hf download thinkingmachines/Inkling-2-Mini \
  --local-dir models/thinkingmachines__Inkling-2-Mini

build/minf convert \
  models/thinkingmachines__Inkling-2-Mini \
  models/inkling-2-mini-mtw
```

Run a prompt:

```sh
build/minf run \
  -m models/inkling-2-mini-mtw \
  -p "Explain why RAID 5 needs parity." \
  --effort low
```

### Qwen3.8-27B

Download the model and its MTP head:

```sh
.venv/bin/hf download mlx-community/Qwen3.8-27B-4bit \
  --local-dir models/mlx-community__Qwen3.8-27B-4bit
.venv/bin/hf download mlx-community/Qwen3.8-27B-MTP-4bit \
  --local-dir models/mlx-community__Qwen3.8-27B-MTP-4bit

build/minf convert \
  models/mlx-community__Qwen3.8-27B-4bit \
  models/qwen3.8-27b-mtw \
  models/mlx-community__Qwen3.8-27B-MTP-4bit
```

Run a prompt. `--spec 7` sets the maximum speculative draft length:

```sh
build/minf run \
  -m models/qwen3.8-27b-mtw \
  -p "Write a quicksort implementation in C++." \
  --temp 0 \
  --spec 7
```

The [DSpine](https://github.com/Tencent/DSpine) block draft is optional; MTP stays the default. On short prompts DSpine is faster than MTP (22% for greedy decoding, up to 1.67× on code, about 10% with sampling), but in the AIPerf serving benchmark above it decodes 8–9% slower at every input length (see the [Qwen model guide](docs/qwen.md#when-to-use-dspine)). Convert it against the Qwen mtw directory, then pass it to `minf run` or `minf serve` with `--dspine`:

```sh
.venv/bin/hf download tencent/Qwen3.8-27B-DSpine-b16 \
  --local-dir models/tencent__Qwen3.8-27B-DSpine-b16
build/minf convert \
  models/tencent__Qwen3.8-27B-DSpine-b16 \
  models/qwen3.8-27b-dspine-mtw \
  models/qwen3.8-27b-mtw

build/minf run \
  -m models/qwen3.8-27b-mtw \
  -p "Write a quicksort implementation in C++." \
  --temp 0 --presence 0 \
  --dspine models/qwen3.8-27b-dspine-mtw
```

### Qwen4-35B-A3B

Download and convert the model (text only; the vision tower is dropped):

```sh
.venv/bin/hf download mlx-community/Qwen4-35B-A3B-4bit \
  --local-dir models/qwen4-35b-a3b

build/minf convert \
  models/qwen4-35b-a3b \
  models/qwen4-35b-a3b-mtw
```

Run a prompt. `--ctx` sets the context length (default 2048), and `--no-think` turns thinking off:

```sh
build/minf run \
  -m models/qwen4-35b-a3b-mtw \
  -p "Write a quicksort implementation in C++." \
  --temp 0 \
  --no-think \
  --ctx 8192
```

### Serve the OpenAI-compatible API

```sh
build/minf serve \
  --models inkling=models/inkling-2-mini-mtw,qwen=models/qwen3.8-27b-mtw,qwen4=models/qwen4-35b-a3b-mtw \
  --port 8080
```

Send a chat completion request:

```sh
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "inkling",
    "messages": [{"role": "user", "content": "Why does ice float?"}],
    "stream": true
  }'
```

The server also provides `GET /v1/models` and `GET /health`. It keeps one model resident and switches models when the request's `model` changes. An in-memory prompt cache (`--cache-gb`, default 8) means a request that extends an earlier conversation only prefills its new tokens. See the [server reference](docs/server.md).

### Inspect, tune, and benchmark

```sh
build/minf device
build/minf info models/inkling-2-mini-mtw/model.mtw
build/minf tune -m models/inkling-2-mini-mtw
build/minf bench -m models/inkling-2-mini-mtw -p 512 -n 128
```

`minf tune` writes a per-device Inkling tuning file into the model directory. mINF loads that file on later runs. See the [Apple chip guide](docs/chips.md) for memory limits and kernel fallbacks.

## Documentation

- [Architecture](docs/architecture.md): runtime, weight format, kernels, and source layout
- [Inkling 2 Mini](docs/inkling.md): model structure, native expert weights, MoE, and DSpark
- [Qwen3.8-27B](docs/qwen.md): decode, prefill, and MTP and DSpine speculative decoding
- [Performance](docs/performance.md): benchmark method, full results, and hardware measurements
- [Apple chip support](docs/chips.md): device detection, memory budget, fallbacks, and tuning
- [Server](docs/server.md): HTTP endpoints and request format
- [Product requirements](docs/PRD.md) and [task checklist](docs/TASKS.md)

## Project scope

mINF currently supports only the models listed above. It does not load arbitrary GGUF or MLX models. Development and published measurements use an M5 Pro Mac mini. Other Apple GPUs with Metal 4 support run the same kernels, but their performance has not been measured by the project.

The roadmap includes vision input, concurrent request serving, and more per-chip tuning. See the [open tasks](docs/TASKS.md#later).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) for the build, test, benchmark, and pull request workflow. Changes that affect inference output must pass the matching reference checks. Performance changes must include a regression benchmark from an idle machine.

Use [GitHub issues](https://github.com/jwfing/minf/issues) for reproducible bugs and focused feature requests. Include the output of `build/minf device`, the model format, the command, and the full `[minf]` error log.

## Acknowledgements

- Qwen prefill follows the int8 NAX GEMM structure from [MLX pull request #4802](https://github.com/ml-explore/mlx/pull/4802).
- Confidence-based MTP draft truncation adapts the D-cut idea from [nanoattention](https://github.com/justrach/nanoattention).
- The DSpine draft model and its refinement tail follow [Tencent/DSpine](https://github.com/Tencent/DSpine) (Apache 2.0); weights are `tencent/Qwen3.8-27B-DSpine-b16`.
- GGUF quantization formats and lookup tables come from llama.cpp and ggml under the MIT license. See [licenses/ggml-MIT.txt](licenses/ggml-MIT.txt).
- [mlx-lm](https://github.com/ml-explore/mlx-lm), [transformers](https://github.com/huggingface/transformers), and [llama.cpp](https://github.com/ggml-org/llama.cpp) provide correctness references and performance baselines.

## License

mINF is available under the [MIT License](LICENSE).
