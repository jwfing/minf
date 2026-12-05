# AGENTS.md

mINF (`minf`) is a Metal-native LLM inference engine for Apple Silicon (Qwen3.8-27B, Inkling 2 Mini). Requirements: [docs/PRD.md](docs/PRD.md). Tasks: [docs/TASKS.md](docs/TASKS.md). Source map: [docs/architecture.md](docs/architecture.md). Build, models and tests: [CONTRIBUTING.md](CONTRIBUTING.md).

`cmake --build build` also runs `tests/check_conventions.py`, which enforces file length, one-line comments, `[minf]` logging, `MINF_FAIL` for fatal errors, C++-only headers, ARC and system-only dependencies. The rules below are the ones it cannot check.

- No dead code. Comment only what the code cannot say.
- Read and write only inside the project directory. Python runs from `.venv/`, installed with `uv` using `UV_PYTHON_INSTALL_DIR=third_party/uv-python` and `UV_CACHE_DIR=.tmp/uv-cache`.
- Speculative decoding and prompt-cache changes keep greedy output identical to the plain path; run the matching `tests/check_*.py`.
- Documentation describes what exists now, not the development history.
- For each task: implement, review, tick the item in [docs/TASKS.md](docs/TASKS.md), commit, push.
