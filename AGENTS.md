# CLAUDE.md

This is an educational repo for learning to write CUDA, following along with
*Programming Massively Parallel Processors* (PMPP).

## How to help

- **Don't hand me fixes.** When I describe a bug, don't write the code that
  fixes it. Give hints instead.
- **Start small, then get progressively larger.** Begin with the smallest
  nudge (where to look, a question to ask myself). Only give a more specific
  hint if I'm still stuck or ask for more. Prefer nudges in the form of questions
- Don't run anything yourself
- **Boilerplate is fine.** You may write code that isn't the point of the
  exercise: CMake/justfile changes, torch bindings and `test.py` scaffolding,
  benchmarking harnesses, and similar.

## Layout

- One directory per kernel, e.g. `vec_add/`, containing:
  - `<name>.cu`: the kernel, plus a launcher that takes device pointers.
    - `#ifdef TORCH_EXTENSION_NAME`: torch wrapper (compiled by `load_inline`).
    - `#ifdef STANDALONE`: host code + `main()` (compiled by CMake).
  - `test.py`: declares `op`, `ref`, `make_inputs`, `bytes_moved`, `flops`,
    `check_sizes`, `sweep_k` (see `common/explore.py`). Shared by
    `just test <name>` and the notebook.
- `common/`: shared `cuda_check.cuh`, `harness.py`, `explore.py`, and
  `colab_ui.py` (ipywidgets mirror of `notebook.py` for Google Colab).
- `colab.ipynb`: Google Colab notebook to clone/pull this repo and run the
  kernel explorer (plus CLI tests and `#ifdef STANDALONE` builds via `nvcc`)
  on Colab GPUs.

## Commands

- **Colab**: open `colab.ipynb` on a GPU runtime, set `REPO_URL`, and use
  **Pull & Rebuild** after pushing local edits.
- `just run <name>`: build with CMake and run the standalone program.
- `just test <name>`: JIT-compile via torch and run `<name>/test.py`.
  Always run Python through `just` (it sets `CUDA_HOME` and the module path).
- `just nb`: open the root `notebook.py` (marimo). It lists every kernel dir
  with a `test.py` and imports it; checks/sweeps/plots live in
  `common/explore.py`.

Local setup uses CUDA 13.x (torch from the `cu130` index); `common/harness.py`
and `common/explore.py` auto-detect the active GPU's compute capability and
spec-sheet peaks so both local hardware and Colab GPUs (T4, L4, A100, etc.) work.
