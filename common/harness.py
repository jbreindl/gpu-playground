"""Shared helpers for loading the per-kernel .cu files into torch and timing them."""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

import torch
from torch.utils.cpp_extension import load_inline

COMMON_DIR = Path(__file__).resolve().parent


def _configure_cuda_env() -> None:
    """Set sensible CUDA build defaults when the caller didn't specify them.

    Targeting only the active GPU's compute capability keeps `load_inline` fast
    across whatever hardware is attached (local GPU, Colab T4/L4/A100, etc.).
    """
    if "CUDA_HOME" not in os.environ and Path("/usr/local/cuda").exists():
        os.environ["CUDA_HOME"] = "/usr/local/cuda"
    if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def _source_hash(cu_path: Path, cpp_decls: str, functions: list[str]) -> str:
    """Short content hash of the kernel, bindings, and local/common headers.

    Including this in the `load_inline` module name ensures that editing a `.cu`
    file (or pulling changes in Colab) loads a fresh `.so` instead of hitting
    Python's cached C-extension module for the old name.
    """
    h = hashlib.sha256()
    h.update(cu_path.read_bytes())
    h.update(b"\0")
    h.update(cpp_decls.encode())
    h.update(b"\0")
    h.update(",".join(functions).encode())
    for inc_dir in (cu_path.parent, COMMON_DIR):
        for header in sorted(p for p in inc_dir.iterdir() if p.suffix in {".h", ".cuh", ".hpp"}):
            h.update(b"\0")
            h.update(header.name.encode())
            h.update(b"\0")
            h.update(header.read_bytes())
    return h.hexdigest()[:10]


def build(cu_file: str | Path, cpp_decls: str, functions: list[str], verbose: bool = False):
    """JIT-compile a kernel's .cu file with load_inline and return the module.

    The .cu file must define its torch-facing functions inside
    `#ifdef TORCH_EXTENSION_NAME`; `cpp_decls` holds their declarations so
    load_inline can generate the pybind bindings for `functions`.
    """
    _configure_cuda_env()
    cu_path = Path(cu_file).resolve()
    tag = _source_hash(cu_path, cpp_decls, functions)
    stem = cu_path.stem.replace("-", "_")
    # #line keeps compiler errors pointing at the real file instead of the copy
    # load_inline writes into its build directory.
    source = f'#line 1 "{cu_path}"\n' + cu_path.read_text()
    return load_inline(
        name=f"{stem}_ext_{tag}",
        cpp_sources=cpp_decls,
        cuda_sources=source,
        functions=functions,
        extra_include_paths=[str(cu_path.parent), str(COMMON_DIR)],
        extra_cuda_cflags=["-O3"],
        verbose=verbose,
    )


def run_standalone(cu_file: str | Path, extra_nvcc_flags: list[str] | None = None) -> int:
    """Compile and run a kernel's `#ifdef STANDALONE` program via nvcc.

    Useful on Colab (or anywhere without CMake) to execute the standalone `main()`.
    """
    _configure_cuda_env()
    cu_path = Path(cu_file).resolve()
    nvcc = "nvcc"
    if "CUDA_HOME" in os.environ:
        candidate = Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc"
        if candidate.exists():
            nvcc = str(candidate)

    arch_flags: list[str] = []
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        arch_flags = [f"-arch=sm_{major}{minor}"]

    with tempfile.TemporaryDirectory() as tmp:
        out_bin = Path(tmp) / cu_path.stem
        cmd = [
            nvcc,
            "-O3",
            "-DSTANDALONE",
            *arch_flags,
            f"-I{cu_path.parent}",
            f"-I{COMMON_DIR}",
            *(extra_nvcc_flags or []),
            str(cu_path),
            "-o",
            str(out_bin),
        ]
        comp = subprocess.run(cmd, text=True, capture_output=True)
        if comp.stdout:
            print(comp.stdout, end="")
        if comp.stderr:
            print(comp.stderr, end="", file=sys.stderr)
        if comp.returncode != 0:
            return comp.returncode

        run = subprocess.run([str(out_bin)], text=True, capture_output=True)
        if run.stdout:
            print(run.stdout, end="")
        if run.stderr:
            print(run.stderr, end="", file=sys.stderr)
        return run.returncode


def bench(fn: Callable, *args, warmup: int = 5, iters: int = 100, flush_l2: bool = True) -> float:
    """Average milliseconds per call, measured with CUDA events.

    With flush_l2, a buffer larger than L2 is overwritten before every call, so
    inputs are read from DRAM rather than left over in cache from the previous
    iteration. Without it, small inputs report L2 bandwidth, not DRAM bandwidth.
    """
    for _ in range(warmup):
        fn(*args)

    flush = None
    if flush_l2:
        l2_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
        flush = torch.empty(2 * l2_bytes, dtype=torch.uint8, device="cuda")

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for start, end in zip(starts, ends):
        if flush is not None:
            flush.zero_()  # outside the timed region
        start.record()
        fn(*args)
        end.record()
    torch.cuda.synchronize()
    return sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / iters
