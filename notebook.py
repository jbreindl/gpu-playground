import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    import marimo as mo

    # Put the repo root on sys.path so kernel dirs and `common` import;
    # common/harness.py auto-detects CUDA_HOME and TORCH_CUDA_ARCH_LIST.
    if "CUDA_HOME" not in os.environ and Path("/usr/local/cuda").exists():
        os.environ["CUDA_HOME"] = "/usr/local/cuda"
    ROOT = mo.notebook_dir()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from common import explore

    return ROOT, explore, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Kernel explorer

    Pick a kernel; its `<kernel>/test.py` declares `op` (or an `ops` dict), `ref`, `make_inputs`,
    `bytes_moved`, `flops`, `check_sizes` and `sweep_k`. After editing the
    `.cu` (or `test.py`), click **Rebuild kernel**. **Compare** shows your output
    next to the reference for one small input, to see *where* it goes wrong.
    """)
    return


@app.cell
def _(ROOT, explore, mo):
    _kernels = explore.discover_kernels(ROOT)
    kernel = mo.ui.dropdown(_kernels, value=_kernels[0], label="kernel")
    rebuild = mo.ui.run_button(label="Rebuild kernel")
    mo.hstack([kernel, rebuild], justify="start")
    return kernel, rebuild


@app.cell
def _(explore, kernel, mo, rebuild):
    rebuild  # clicking the button re-runs this cell
    with mo.status.spinner(f"building {kernel.value}..."):
        # load_spec reloads test.py, which recompiles the .cu if it changed
        spec = explore.load_spec(kernel.value)
    return (spec,)


@app.cell
def _(explore, mo, spec):
    _rows = explore.check(explore.ops_of(spec), spec.ref, spec.make_inputs, spec.check_sizes,
                          rtol=getattr(spec, "rtol", None), atol=getattr(spec, "atol", None))
    _status = "all OK" if all(r["ok"] for r in _rows) else "**FAILURES**"
    mo.vstack([mo.md(f"## Correctness: {_status}"), mo.ui.table(_rows, selection=None)])
    return


@app.cell
def _(explore, mo, spec):
    compare_op = mo.ui.dropdown(list(explore.ops_of(spec)), value=list(explore.ops_of(spec))[0], label="op")
    compare_n = mo.ui.number(start=1, value=8, label="n")
    compare_again = mo.ui.run_button(label="New inputs")
    mo.vstack([mo.md("## Compare: mine vs ref on one input"),
               mo.hstack([compare_op, compare_n, compare_again], justify="start")])
    return compare_again, compare_n, compare_op


@app.cell
def _(compare_again, compare_n, compare_op, explore, mo, spec):
    compare_again  # clicking the button re-runs this cell with fresh inputs
    _cmp = explore.compare(explore.ops_of(spec)[compare_op.value], spec.ref, spec.make_inputs(compare_n.value),
                           rtol=getattr(spec, "rtol", None), atol=getattr(spec, "atol", None))
    _parts = [mo.ui.table([_cmp["summary"]], selection=None),
              explore.diff_plot(_cmp["out"], _cmp["expected"])]
    if _cmp["mismatches"]:
        _parts.append(mo.ui.table(_cmp["mismatches"], selection=None, label="first mismatches"))
    # torch's repr elides the middle of large tensors with "..."
    _parts.append(mo.hstack([mo.md(f"**mine**\n```\n{_cmp['out']}\n```"),
                             mo.md(f"**ref**\n```\n{_cmp['expected']}\n```")], justify="start", wrap=True))
    mo.vstack(_parts)
    return


@app.cell
def _(mo, spec):
    _metrics = {"time (ms)": "ms"}
    if spec.bytes_moved:
        _metrics["bandwidth (GB/s)"] = "gbs"
    if spec.flops:
        _metrics["throughput (GFLOP/s)"] = "gflops"
    _lo, _hi = spec.sweep_k
    k_range = mo.ui.range_slider(start=_lo, stop=_hi, step=1, value=[_lo, _hi], label="n = 2^k, k in")
    metric = mo.ui.dropdown(_metrics, value=list(_metrics)[-1], label="plot")
    run_sweep = mo.ui.run_button(label="Run benchmark")
    mo.hstack([k_range, metric, run_sweep], justify="start")
    return k_range, metric, run_sweep


@app.cell
def _(explore, k_range, mo, run_sweep, spec):
    # only benchmark on click, not on every rebuild or slider change
    mo.stop(not run_sweep.value, mo.md("Click **Run benchmark** to time the sweep."))
    with mo.status.spinner("benchmarking..."):
        sweep = explore.sweep(
            explore.ops_of(spec), spec.ref, spec.make_inputs,
            [1 << k for k in range(k_range.value[0], k_range.value[1] + 1)],
            bytes_moved=spec.bytes_moved, flops=spec.flops,
            baseline=getattr(spec, "baseline", None), baseline_inputs=getattr(spec, "baseline_inputs", None),
        )
    return (sweep,)


@app.cell
def _(explore, metric, mo, spec, sweep):
    _peak = explore.gpu_peak(metric.value)
    _fig = explore.plot(sweep, metric.value, ref_label=getattr(spec, "baseline_label", "torch"),
                        peak=_peak, bytes_moved=spec.bytes_moved)
    mo.vstack([mo.md("## Sweep"), _fig, mo.ui.table(sweep, selection=None)])
    return


if __name__ == "__main__":
    app.run()
