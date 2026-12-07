# Contributing to mINF

## Build

Requires macOS with Metal 4, Xcode or the Command Line Tools with the Metal toolchain, and CMake 3.28 or later.

```
cmake -S . -B build
cmake --build build -j
```

This builds `build/minf`, `build/minf.metallib`, the test binaries and the benchmark tools. Warnings are errors (`-Wall -Wextra -Werror`).

`scripts/release.sh` builds a clean Release of a committed tree and writes `.tmp/release/minf-macos-arm64.tar.gz` (`minf`, `minf.metallib`, `LICENSE`, `README.md`) for a GitHub release.

## Models

Tests expect converted models at fixed paths under `models/` (see the model table in [README.md](README.md)): `models/qwen3.8-27b-mtw`, `models/qwen3.8-27b-iq3s-mtw`, `models/inkling-2-mini-mtw`, `models/qwen4-35b-a3b-mtw` (from `models/qwen4-35b-a3b`, `mlx-community/Qwen4-35B-A3B-4bit`), plus the source directories. [`tools/download_models.sh`](tools/download_models.sh) fetches every file the tests and baselines use.

## Python environment

Test scripts run with `.venv/bin/python` and compare against reference implementations. The environment is installed inside the project with `uv`:

```
export UV_PYTHON_INSTALL_DIR=third_party/uv-python UV_CACHE_DIR=.tmp/uv-cache
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx-lm transformers torch tokenizers huggingface_hub numpy safetensors
```

Versions used for development: mlx-lm 0.32.2, mlx 0.32.4, transformers 5.24.1, torch 2.15.0, tokenizers 0.23.3, huggingface_hub 2.4.0.

GGUF checks (`check_gguf.py`, `check_inkling.py`, `check_convert.py gguf`, `check_info.py`, `check_dequant.py`) and `build/llama_dump` need llama.cpp built in `third_party/llama.cpp`. CMake builds `llama_dump` only when `third_party/llama.cpp/build/bin` contains the libraries; the `gguf` Python package is taken from `third_party/llama.cpp/gguf-py`.

## Tests

Kernel and engine tests (C++):

- `build/kernel_test`: kernel unit tests against CPU references (GEMV for each quantization format, attention, DeltaNet, MoE, sampling).
- `build/batch_test`: Qwen batched prefill and verification paths against the per-token path.
- `build/inkling_moe_test`, `build/inkling_attn_test`: Inkling MoE and attention kernels against `InklingRef`.
- `build/inkling_gpu_test models/inkling-2-mini-mtw 256`: Inkling GPU forward against `InklingRef` on the same mtw; divergence allowed only at near-ties.

Python checks (`.venv/bin/python tests/<script>`):

- `check_qwen.py gpu 256`: Qwen GPU greedy output and logits against mlx-lm.
- `check_gguf.py`: Qwen IQ3_S path against llama.cpp.
- `check_mtp.py`: MTP head forward against the reference.
- `check_spec.py`: greedy MTP speculative output identical to non-speculative.
- `check_spec_run.py`: speculative `minf run` identical to non-speculative under sampling settings and penalties.
- `check_prompt_cache.py [qwen|inkling]`: prompt-cache hits produce identical output and meet the first-token limits.
- `check_dspark.py`: DSpark speculative output identical to per-token greedy (may differ at logit near-ties, see [docs/inkling.md](docs/inkling.md)).
- `check_inkling_layers.py`: Inkling layers against transformers layer classes.
- `check_qwen4.py ref`: `Qwen4Ref` streams and logits against `qwen4_reference.py` (transformers `qwen4_exp` layers, one at a time, on the dequantized MLX weights).
- `check_qwen4.py gpu|prefill`: Qwen4 GPU decode and batched prefill against the same reference (may differ after router near-ties).
- `check_qwen4.py indexer`: the QSA indexer on a copy of the model with a 16-token budget, decode and prefill against the reference.
- `check_inkling.py`: Inkling end to end against llama.cpp on the same GGUF.
- `check_inkling_mtw.py`, `check_inkling_formats.py`, `check_inkling_dequant.py`: Inkling conversion and expert dequantization.
- `check_tokenizer.py qwen|inkling`: tokenizer and chat templates (including tools) against transformers.
- `check_sampler.py`, `check_dequant.py`, `check_convert.py`, `check_info.py`: sampler, dequantization, conversion and `minf info`.
- `check_server.py`: the HTTP server.

Changes to multi-chip paths should also pass the relevant tests with `MINF_NO_TENSOR=1` (forced fallback) and with `MINF_INK_TUNE` overrides.

## Regression benchmark

```
.venv/bin/python bench/regression.py [--llama]
```

Reruns all mINF benchmarks, writes `bench/regression.md` and `bench/regression.json`, and compares against the previous run. It exits with status 1 if any throughput drops by more than 5% or submit overhead rises by more than 1 percentage point. llama.cpp is rerun only with `--llama`; MLX numbers are not rerun. Run it for any change that can affect speed, on an otherwise idle machine.

## Code conventions

C++20 and Objective-C++, kernels in MSL; sources in `src/`, benchmark tools in `bench/`, tests in `tests/`. The build runs `tests/check_conventions.py`, which fails on files over 1000 lines, multi-line comments, stderr logs without `[minf]`, fatal errors outside `MINF_FAIL`, Objective-C types in headers, Objective-C++ without ARC, runtime dependencies beyond Metal, Foundation, Accelerate and IOKit, committed models or temporary files, and non-English documentation. Beyond that: no dead code, comments only where necessary, and documentation that is plain and concise. [docs/architecture.md](docs/architecture.md) has the source map.

## Commits and pull requests

- One task or fix per commit, with a message that says what changed and, for performance work, the measured before and after numbers.
- Run the tests that cover the code you touched; include their results in the pull request. For kernel or scheduling changes, include the `bench/regression.py` result.
- Speculative decoding and prompt-cache changes must keep greedy output identical to the non-speculative, uncached path.
- If the change completes or adds an item in [docs/TASKS.md](docs/TASKS.md), update it in the same pull request.
