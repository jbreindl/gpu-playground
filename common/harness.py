"""Shared helpers for loading the per-kernel .cu files into torch and timing them."""

import functools
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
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
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=verbose,
    )


def _find_cuda_tool(name: str) -> str | None:
    """Locate a CUDA toolkit binary (e.g. `nvcc`, `ncu`), honoring CUDA_HOME."""
    if "CUDA_HOME" in os.environ:
        candidate = Path(os.environ["CUDA_HOME"]) / "bin" / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    default = Path("/usr/local/cuda/bin") / name
    return str(default) if default.exists() else None


def _compile_standalone(
    cu_path: Path,
    out_bin: Path,
    *,
    lineinfo: bool = False,
    extra_nvcc_flags: list[str] | None = None,
) -> int:
    nvcc = _find_cuda_tool("nvcc") or "nvcc"
    arch_flags: list[str] = []
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        arch_flags = [f"-arch=sm_{major}{minor}"]

    cmd = [
        nvcc,
        "-O3",
        *(["-lineinfo"] if lineinfo else []),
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
    return comp.returncode


def run_standalone(cu_file: str | Path, extra_nvcc_flags: list[str] | None = None) -> int:
    """Compile and run a kernel's `#ifdef STANDALONE` program via nvcc.

    Useful on Colab (or anywhere without CMake) to execute the standalone `main()`.
    """
    _configure_cuda_env()
    cu_path = Path(cu_file).resolve()

    with tempfile.TemporaryDirectory() as tmp:
        out_bin = Path(tmp) / cu_path.stem
        rc = _compile_standalone(cu_path, out_bin, extra_nvcc_flags=extra_nvcc_flags)
        if rc != 0:
            return rc

        run = subprocess.run([str(out_bin)], text=True, capture_output=True)
        if run.stdout:
            print(run.stdout, end="")
        if run.stderr:
            print(run.stderr, end="", file=sys.stderr)
        return run.returncode


def profile_ncu(
    kernel: str,
    mode: str = "standalone",
    *,
    op_name: str | None = None,
    n: int | None = None,
    ncu_set: str = "basic",
    kernel_regex: str | None = None,
    report_path: str | Path | None = None,
    extra_ncu_flags: list[str] | None = None,
    extra_nvcc_flags: list[str] | None = None,
) -> int:
    """Profile a kernel with NVIDIA Nsight Compute (`ncu`).

    mode:
      - "standalone": compile `<kernel>/<kernel>.cu` with `-O3 -lineinfo -DSTANDALONE`
        and run `ncu` on the resulting binary.
      - "torch_op": pre-build `<kernel>.test` and run `ncu --profile-from-start off`
        around a single `op(*make_inputs(n))` launch via `cudaProfilerStart/Stop`.
    """
    _configure_cuda_env()
    ncu = _find_cuda_tool("ncu")
    if ncu is None:
        print(
            "Error: `ncu` (Nsight Compute) was not found in CUDA_HOME/bin, PATH, or /usr/local/cuda/bin.",
            file=sys.stderr,
        )
        return 1

    if mode not in {"standalone", "torch_op"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'standalone' or 'torch_op'.")

    repo_root = COMMON_DIR.parent
    ncu_cmd: list[str] = [ncu]
    if ncu_set:
        ncu_cmd.extend(["--set", ncu_set])
    if kernel_regex:
        ncu_cmd.extend(["-k", kernel_regex])

    report_file: Path | None = None
    if report_path is not None:
        raw = str(Path(report_path).expanduser())
        out_base = raw[:-8] if raw.endswith(".ncu-rep") else raw
        report_file = Path(f"{out_base}.ncu-rep")
        report_file.parent.mkdir(parents=True, exist_ok=True)
        ncu_cmd.extend(["-f", "-o", out_base])

    if mode == "torch_op":
        ncu_cmd.extend(["--profile-from-start", "off"])
    if extra_ncu_flags:
        ncu_cmd.extend(extra_ncu_flags)

    def _run_ncu(target_cmd: list[str]) -> int:
        full_cmd = [*ncu_cmd, *target_cmd]
        print("Running:", shlex.join(full_cmd))
        res = subprocess.run(full_cmd, text=True, capture_output=True)
        if res.stdout:
            print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)

        combined = f"{res.stdout}\n{res.stderr}"
        if "ERR_NVGPUCTRPERM" in combined:
            print(
                "\n[ncu] Hardware performance counters are restricted by the host NVIDIA driver "
                "(ERR_NVGPUCTRPERM).\n"
                "  - On Google Colab: this is enforced on the host outside the container and "
                "cannot be overridden from inside the notebook.\n"
                "  - Locally: enable `options nvidia NVreg_RestrictProfilingToAdminUsers=0` "
                "(or run with CAP_PERFMON / root privileges).",
                file=sys.stderr,
            )
            return res.returncode or 1

        if res.returncode == 0 and report_file is not None and report_file.exists():
            print(f"\nSaved Nsight Compute report: {report_file.resolve()}")
            imp = subprocess.run([ncu, "--import", str(report_file)], text=True, capture_output=True)
            if imp.stdout:
                print(imp.stdout, end="")
            if imp.stderr:
                print(imp.stderr, end="", file=sys.stderr)
        return res.returncode

    if mode == "standalone":
        cu_path = (repo_root / kernel / f"{kernel}.cu").resolve()
        if not cu_path.exists():
            raise FileNotFoundError(f"Kernel source not found: {cu_path}")
        with tempfile.TemporaryDirectory() as tmp:
            out_bin = Path(tmp) / cu_path.stem
            rc = _compile_standalone(cu_path, out_bin, lineinfo=True, extra_nvcc_flags=extra_nvcc_flags)
            if rc != 0:
                return rc
            return _run_ncu([str(out_bin)])

    # Pre-build the extension before launching ncu so the profiled process hits the cache.
    from common import explore

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    spec = explore.load_spec(kernel)
    ops = explore.ops_of(spec)
    chosen_op = op_name or next(iter(ops))
    if chosen_op not in ops:
        raise ValueError(f"Unknown op {chosen_op!r} for {kernel}; available: {list(ops)}")
    chosen_n = n if n is not None else (1 << spec.sweep_k[1])
    print(f"Profiling {kernel} (op={chosen_op!r}, n={chosen_n})")

    runner_src = (
        "import sys, torch\n"
        "repo_root, kernel, op_name, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])\n"
        "if repo_root not in sys.path:\n"
        "    sys.path.insert(0, repo_root)\n"
        "from common import explore\n"
        "spec = explore.load_spec(kernel)\n"
        "fn = explore.ops_of(spec)[op_name]\n"
        "args = spec.make_inputs(n)\n"
        "fn(*args)\n"
        "torch.cuda.synchronize()\n"
        "torch.cuda.cudart().cudaProfilerStart()\n"
        "fn(*args)\n"
        "torch.cuda.synchronize()\n"
        "torch.cuda.cudart().cudaProfilerStop()\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        runner_py = Path(tmp) / "ncu_runner.py"
        runner_py.write_text(runner_src)
        return _run_ncu([sys.executable, str(runner_py), str(repo_root), kernel, chosen_op, str(chosen_n)])


def run_sanitizer(
    kernel: str,
    mode: str = "torch_op",
    *,
    tool: str = "memcheck",
    op_name: str | None = None,
    n: int | None = None,
    print_limit: int = 20,
    extra_sanitizer_flags: list[str] | None = None,
    extra_nvcc_flags: list[str] | None = None,
) -> int:
    """Run NVIDIA `compute-sanitizer` (memcheck / racecheck / initcheck / synccheck).

    mode:
      - "torch_op": pre-build `<kernel>.test`, then run `op(*make_inputs(size))` under
        `compute-sanitizer` for `n` (or every size in `check_sizes` when `n is None`).
      - "standalone": compile `<kernel>/<kernel>.cu` with `-O3 -lineinfo -DSTANDALONE`
        and run `compute-sanitizer` on the resulting binary.
    """
    _configure_cuda_env()
    sanitizer = _find_cuda_tool("compute-sanitizer")
    if sanitizer is None:
        print(
            "Error: `compute-sanitizer` was not found in CUDA_HOME/bin, PATH, or /usr/local/cuda/bin.",
            file=sys.stderr,
        )
        return 1

    valid_tools = {"memcheck", "racecheck", "initcheck", "synccheck"}
    if tool not in valid_tools:
        raise ValueError(f"Unsupported tool {tool!r}; expected one of {sorted(valid_tools)}.")
    if mode not in {"standalone", "torch_op"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'standalone' or 'torch_op'.")

    repo_root = COMMON_DIR.parent
    san_cmd: list[str] = [
        sanitizer,
        "--tool",
        tool,
        "--error-exitcode",
        "1",
        "--print-limit",
        str(print_limit),
        *(extra_sanitizer_flags or []),
    ]

    def _run_san(target_cmd: list[str]) -> int:
        full_cmd = [*san_cmd, *target_cmd]
        print("Running:", shlex.join(full_cmd))
        res = subprocess.run(full_cmd, text=True, capture_output=True)
        if res.stdout:
            print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        return res.returncode

    if mode == "standalone":
        cu_path = (repo_root / kernel / f"{kernel}.cu").resolve()
        if not cu_path.exists():
            raise FileNotFoundError(f"Kernel source not found: {cu_path}")
        with tempfile.TemporaryDirectory() as tmp:
            out_bin = Path(tmp) / cu_path.stem
            rc = _compile_standalone(cu_path, out_bin, lineinfo=True, extra_nvcc_flags=extra_nvcc_flags)
            if rc != 0:
                return rc
            return _run_san([str(out_bin)])

    # Pre-build the extension before launching compute-sanitizer so nvcc/ninja aren't instrumented.
    from common import explore

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    spec = explore.load_spec(kernel)
    ops = explore.ops_of(spec)
    if op_name is not None:
        if op_name not in ops:
            raise ValueError(f"Unknown op {op_name!r} for {kernel}; available: {list(ops)}")
        op_names = [op_name]
    else:
        op_names = list(ops)

    sizes = [n] if n is not None else list(spec.check_sizes)
    print(f"Sanitizing {kernel} ({tool}): ops={op_names}, sizes={sizes}")

    runner_src = (
        "import json, sys, torch\n"
        "repo_root, kernel = sys.argv[1], sys.argv[2]\n"
        "op_names = json.loads(sys.argv[3])\n"
        "sizes = json.loads(sys.argv[4])\n"
        "if repo_root not in sys.path:\n"
        "    sys.path.insert(0, repo_root)\n"
        "from common import explore\n"
        "spec = explore.load_spec(kernel)\n"
        "ops = explore.ops_of(spec)\n"
        "for name in op_names:\n"
        "    fn = ops[name]\n"
        "    for size in sizes:\n"
        "        print(f'Checking op={name!r}, n={size}...', flush=True)\n"
        "        args = spec.make_inputs(size)\n"
        "        fn(*args)\n"
        "        torch.cuda.synchronize()\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        runner_py = Path(tmp) / "sanitizer_runner.py"
        runner_py.write_text(runner_src)
        return _run_san(
            [
                sys.executable,
                str(runner_py),
                str(repo_root),
                kernel,
                json.dumps(op_names),
                json.dumps(sizes),
            ]
        )


def default_device() -> torch.device:
    """Best available accelerator (`cuda`, then `mps`, else `cpu`)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@functools.lru_cache(maxsize=1)
def _macos_chip_name() -> str:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return f"{out} (MPS)"
        except (OSError, subprocess.SubprocessError):
            pass
    return "Apple MPS"


def device_name(device: torch.device | str | None = None) -> str:
    """Human-readable name of `device` (or `default_device()` if omitted)."""
    dev = default_device() if device is None else torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(dev)
    if dev.type == "mps":
        return _macos_chip_name()
    return platform.processor() or "CPU"


def _infer_device(args: tuple) -> torch.device:
    """Find the device of the first Tensor in `args`, falling back to `default_device()`."""
    stack = list(args)
    while stack:
        item = stack.pop(0)
        if isinstance(item, torch.Tensor):
            return item.device
        if isinstance(item, (tuple, list)):
            stack[0:0] = list(item)
        elif isinstance(item, dict):
            stack[0:0] = list(item.values())
    return default_device()


def bench(fn: Callable, *args, warmup: int = 5, iters: int = 100, flush_l2: bool = True) -> float:
    """Average milliseconds per call (CUDA events on CUDA; synchronized wall clock on MPS/CPU).

    With flush_l2, a buffer larger than L2 is overwritten before every call, so
    inputs are read from DRAM rather than left over in cache from the previous
    iteration. Without it, small inputs report L2 bandwidth, not DRAM bandwidth.
    """
    dev = _infer_device(args)

    if dev.type == "cuda":
        for _ in range(warmup):
            fn(*args)

        flush = None
        if flush_l2:
            l2_bytes = torch.cuda.get_device_properties(dev).L2_cache_size
            flush = torch.empty(2 * l2_bytes, dtype=torch.uint8, device=dev)

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for start, end in zip(starts, ends):
            if flush is not None:
                flush.zero_()  # outside the timed region
            start.record()
            fn(*args)
            end.record()
        torch.cuda.synchronize(dev)
        return sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / iters

    if dev.type == "mps":
        for _ in range(warmup):
            fn(*args)
        torch.mps.synchronize()

        flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev) if flush_l2 else None
        # MPS Event.elapsed_time() tracks command-buffer completion times and can
        # raise "End event was not recorded after start event" when start/end land
        # on the same buffer, so time synchronized host wall clock instead.
        total_s = 0.0
        for _ in range(iters):
            if flush is not None:
                flush.zero_()  # outside the timed region
                torch.mps.synchronize()
            t0 = time.perf_counter()
            fn(*args)
            torch.mps.synchronize()
            total_s += time.perf_counter() - t0
        return total_s * 1e3 / iters

    for _ in range(warmup):
        fn(*args)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    return (time.perf_counter() - t0) * 1e3 / iters
