"""Kernel-agnostic correctness checks, size sweeps and plots.

Each <kernel>/test.py declares these module-level names:
  op           -- your op, e.g. ext.vec_add
                  (or ops = {"row": ext.matmul_row, "col": ext.matmul_col} to
                  check and plot several variants of the same job side by side)
  ref          -- the torch reference, e.g. torch.add
  make_inputs  -- n -> tuple of args passed to both op and ref
  bytes_moved  -- n -> bytes read + written (for GB/s), or None
  flops        -- n -> floating point ops (for GFLOP/s), or None
  check_sizes  -- sizes for the correctness check
  sweep_k      -- (lo, hi): benchmark n = 2^k for k in that range

Optional tolerances for the correctness check (set both; default is torch's per-dtype ones):
  rtol, atol   -- e.g. rtol = 0, atol = 1 to allow off-by-one on uint8 outputs

Optional, for when ref is built for exactness rather than speed:
  baseline         -- timed in place of ref, e.g. the library op on its native dtype
  baseline_inputs  -- args -> args for baseline, prepared outside the timed region
  baseline_label   -- name for baseline in plots and output
"""

import importlib
import sys
from pathlib import Path
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import torch

from common.harness import bench, device_name as active_device_name

T4_PEAK_GBS = 320  # GDDR6 bandwidth from the T4 spec sheet
T4_PEAK_GFLOPS = 8100  # FP32 (non-tensor-core) from the T4 spec sheet

# Spec-sheet DRAM bandwidth (GB/s) and FP32 non-tensor-core throughput (GFLOP/s)
# for common Colab / datacenter GPUs. Ordered most-specific substring first.
_GPU_PEAKS: list[tuple[str, dict[str, float]]] = [
    ("H100 PCIe", {"gbs": 2000, "gflops": 51000}),
    ("H100", {"gbs": 3350, "gflops": 67000}),
    ("A100-SXM4-80GB", {"gbs": 2039, "gflops": 19500}),
    ("A100 80GB", {"gbs": 1935, "gflops": 19500}),
    ("A100", {"gbs": 1555, "gflops": 19500}),
    ("L40S", {"gbs": 864, "gflops": 91600}),
    ("L40", {"gbs": 864, "gflops": 90500}),
    ("L4", {"gbs": 300, "gflops": 30300}),
    ("V100", {"gbs": 900, "gflops": 14000}),
    ("P100", {"gbs": 732, "gflops": 9300}),
    ("T4", {"gbs": T4_PEAK_GBS, "gflops": T4_PEAK_GFLOPS}),
    ("K80", {"gbs": 240, "gflops": 2910}),
]


def gpu_peak(metric: str, device_name: str | None = None) -> float | None:
    """Spec-sheet peak for `metric` ("gbs" or "gflops") on the active GPU, or None."""
    if device_name is None:
        device_name = active_device_name()
    for needle, specs in _GPU_PEAKS:
        if needle in device_name:
            return specs.get(metric)
    return None


def discover_kernels(root: str | Path) -> list[str]:
    """Return sorted kernel directory names containing a `test.py`."""
    return sorted(p.parent.name for p in Path(root).glob("*/test.py"))


def load_spec(kernel: str):
    """Import (or reload) `<kernel>.test`, picking up newly pulled directories and edits."""
    importlib.invalidate_caches()
    prefix = f"{kernel}."
    mod_name = f"{kernel}.test"
    for name in sorted(n for n in list(sys.modules) if n.startswith(prefix) and n != mod_name):
        if sys.modules.get(name) is not None:
            importlib.reload(sys.modules[name])
    if mod_name in sys.modules:
        return importlib.reload(sys.modules[mod_name])
    return importlib.import_module(mod_name)


def ops_of(spec) -> dict[str, Callable]:
    """The ops a test.py declares, by name: its `ops` dict, or {"mine": op}.

    spec is the test.py module (notebook) or its globals() (command line).
    """
    get = spec.get if isinstance(spec, dict) else lambda k: getattr(spec, k, None)
    return get("ops") or {"mine": get("op")}


def _as_ops(fn: Callable | dict[str, Callable]) -> dict[str, Callable]:
    return fn if isinstance(fn, dict) else {"mine": fn}


def _to_double(x: torch.Tensor) -> torch.Tensor:
    """Cast to float64 without failing on MPS (which does not support float64)."""
    x = x.detach()
    return x.cpu().double() if x.device.type == "mps" else x.double()


def check(fn: Callable | dict[str, Callable], ref: Callable, make_inputs: Callable, sizes: Sequence[int],
          rtol: float | None = None, atol: float | None = None) -> list[dict]:
    """Compare fn (or each of a {name: fn} dict) against ref at each size.

    Tolerances default to torch's per-dtype ones.
    """
    ops = _as_ops(fn)
    rows = []
    for n in sizes:
        args = make_inputs(n)
        expected = ref(*args)
        for name, op in ops.items():
            out = op(*args)
            try:
                torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)
                ok, msg = True, ""
            except AssertionError as e:
                ok, msg = False, str(e).splitlines()[0]
            err = (_to_double(out) - _to_double(expected)).abs().max().item() if out.shape == expected.shape else float("nan")
            row = {"n": n, "ok": ok, "max abs error": err, "message": msg}
            rows.append(row if len(ops) == 1 else {"op": name, **row})
    return rows


# so compare() flags the same elements check() would fail on.
_DEFAULT_TOL = {torch.float16: (1e-3, 1e-5), torch.bfloat16: (1.6e-2, 1e-5),
                torch.float32: (1.3e-6, 1e-5), torch.float64: (1e-7, 1e-7)}


def compare(fn: Callable, ref: Callable, args: tuple, rtol: float | None = None,
            atol: float | None = None, limit: int = 50) -> dict:
    """Run fn and ref on the same args and list the elements where they disagree.

    Returns {"out", "expected", "summary", "mismatches"}; mismatches holds the
    first `limit` failing elements (index, mine, ref, abs error), in memory order.
    """
    out, expected = fn(*args), ref(*args)
    summary = {"mine": f"{tuple(out.shape)} {out.dtype}", "ref": f"{tuple(expected.shape)} {expected.dtype}"}
    if out.shape != expected.shape:
        return {"out": out, "expected": expected, "summary": summary | {"note": "shapes differ"}, "mismatches": []}

    if rtol is None:
        rtol, atol = _DEFAULT_TOL.get(expected.dtype, (0, 0))
    a, b = _to_double(out), _to_double(expected)
    err = (a - b).abs()
    bad = ~torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    idx = bad.nonzero()
    summary |= {"mismatched": f"{len(idx)} / {out.numel()}", "max abs error": err.max().item() if out.numel() else 0.0}
    mismatches = [{"index": tuple(i.tolist()), "mine": a[tuple(i)].item(), "ref": b[tuple(i)].item(),
                   "abs error": err[tuple(i)].item()} for i in idx[:limit]]
    return {"out": out, "expected": expected, "summary": summary, "mismatches": mismatches}


def diff_plot(out: torch.Tensor, expected: torch.Tensor):
    """Side-by-side heatmaps of mine, ref and |mine - ref|.

    Tensors are shown as 2-D: 1-D as a single row, and higher dims stacked
    along the rows (e.g. a (3, h, w) image becomes (3h, w), channel by channel).
    """
    def as_2d(x):
        x = x.detach().cpu().double()
        return x.reshape(1, -1) if x.dim() < 2 else x.reshape(-1, x.shape[-1])

    mine, want = as_2d(out), as_2d(expected)
    panels = [("mine", mine), ("ref", want)]
    if mine.shape == want.shape:
        panels.append(("|mine - ref|", (mine - want).abs()))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.5), squeeze=False)
    lo, hi = min(mine.min(), want.min()).item(), max(mine.max(), want.max()).item()
    for ax, (title, x) in zip(axes[0], panels):
        # mine and ref share a color scale so they look alike when they agree;
        # the diff starts at 0 so a perfect match is plain white
        is_diff = title.startswith("|")
        scale = {"vmin": 0, "vmax": max(x.max().item(), 1e-12)} if is_diff else {"vmin": lo, "vmax": hi}
        im = ax.imshow(x, aspect="auto", interpolation="nearest", cmap="Reds" if is_diff else "magma", **scale)
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def sweep(fn: Callable | dict[str, Callable], ref: Callable, make_inputs: Callable, sizes: Sequence[int],
          bytes_moved: Callable | None = None, flops: Callable | None = None,
          baseline: Callable | None = None, baseline_inputs: Callable | None = None) -> list[dict]:
    """Time fn (or each of a {name: fn} dict) and ref (or baseline) at each size.

    Columns are <name>_ms (name is "mine" for a single fn) and ref_ms, plus
    <name>_gbs / <name>_gflops when bytes_moved / flops are given. GB/s and GFLOP/s use fn's bytes_moved/flops for both, so they compare time
    for the same job, even if baseline moves more bytes (e.g. float vs uint8).
    """
    ops = _as_ops(fn)
    rows = []
    for n in sizes:
        args = make_inputs(n)
        other = baseline or ref
        other_args = baseline_inputs(*args) if baseline_inputs else args
        row = {"n": n, **{f"{name}_ms": bench(op, *args) for name, op in ops.items()},
               "ref_ms": bench(other, *other_args)}
        for who in (*ops, "ref"):
            seconds = row[f"{who}_ms"] * 1e-3
            if bytes_moved:
                row[f"{who}_gbs"] = bytes_moved(n) / seconds / 1e9
            if flops:
                row[f"{who}_gflops"] = flops(n) / seconds / 1e9
        rows.append(row)
    return rows


def plot(rows: list[dict], metric: str = "gbs", ref_label: str = "torch",
         peak: float | None = None, bytes_moved: Callable | None = None):
    """Plot each op and ref for metric ("ms", "gbs" or "gflops") against n."""
    labels = {"ms": "time (ms)", "gbs": "effective bandwidth (GB/s)", "gflops": "GFLOP/s"}
    ns = [r["n"] for r in rows]
    names = [k.removesuffix("_ms") for k in rows[0] if k.endswith("_ms") and k != "ref_ms"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, marker in zip(names, "o^vD<>p*"):
        ax.plot(ns, [r[f"{name}_{metric}"] for r in rows], marker=marker, label=name)
    ax.plot(ns, [r[f"ref_{metric}"] for r in rows], marker="s", label=ref_label)
    if peak is not None:
        ax.axhline(peak, color="gray", linestyle="--", label=f"peak ({peak:g})")
    if bytes_moved is not None and torch.cuda.is_available():
        # First size whose data no longer fits in L2: left of it, cache effects
        # can still flatter results (bench flushes L2, but writes can land there).
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        over = [n for n in ns if bytes_moved(n) > l2]
        if over:
            ax.axvline(over[0], color="tab:red", linestyle=":", label=f"data > L2 ({l2 >> 20} MB)")
    ax.set_xscale("log", base=2)
    if metric == "ms":
        ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel(labels[metric])
    ax.set_title(active_device_name())
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return fig


def main(spec: dict) -> None:
    """Command-line run of a test.py: check correctness, then print a sweep."""
    ops = ops_of(spec)
    rows = check(ops, spec["ref"], spec["make_inputs"], spec["check_sizes"],
                 rtol=spec.get("rtol"), atol=spec.get("atol"))
    for r in rows:
        if not r["ok"]:
            print(f"FAIL{' ' + r['op'] if 'op' in r else ''} n={r['n']}: {r['message']}")
    if not all(r["ok"] for r in rows):
        raise SystemExit(1)
    print("correctness: OK")

    lo, hi = spec["sweep_k"]
    print(f"timing: {' / '.join(ops)} vs {spec.get('baseline_label', 'ref')}")
    for r in sweep(ops, spec["ref"], spec["make_inputs"], [1 << k for k in range(lo, hi + 1, 2)],
                   bytes_moved=spec.get("bytes_moved"), flops=spec.get("flops"),
                   baseline=spec.get("baseline"), baseline_inputs=spec.get("baseline_inputs")):
        cols = []
        for m, fmt in (("ms", "8.4f"), ("gbs", "8.1f"), ("gflops", "8.1f")):
            if f"ref_{m}" in r:
                cols.append(" vs ".join(f"{r[f'{who}_{m}']:{fmt}}" for who in (*ops, "ref")) + f" {m}")
        print(f"n=2^{r['n'].bit_length() - 1:<3} " + "  ".join(cols))
