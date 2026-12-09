"""Interactive ipywidgets kernel explorer for Google Colab (mirrors notebook.py)."""

from __future__ import annotations

import html
import subprocess
import sys
import time
import traceback
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import pandas as pd
import torch
from IPython.display import HTML, Markdown, clear_output, display

from common import explore


def _git_pull(root: Path) -> tuple[bool, str]:
    if not (root / ".git").exists():
        return False, "not a git repository (skipping git pull)"
    res = subprocess.run(
        ["git", "-C", str(root), "pull", "--ff-only"],
        text=True,
        capture_output=True,
    )
    out = "\n".join(s for s in (res.stdout.strip(), res.stderr.strip()) if s)
    return res.returncode == 0, out or "(no output)"


def _set_slider_bounds(slider: widgets.IntRangeSlider, lo: int, hi: int) -> None:
    """Safely update an IntRangeSlider's bounds and value without triggering TraitError."""
    slider.max = max(slider.max, hi)
    slider.min = min(slider.min, lo)
    slider.value = (lo, hi)
    slider.min = lo
    slider.max = hi


def explorer(root: str | Path | None = None, show_git_pull: bool = False, auto_build: bool = False) -> None:
    """Display the interactive kernel explorer inside a Jupyter / Colab cell."""
    repo_root = Path(root).resolve() if root is not None else Path.cwd().resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    kernels = explore.discover_kernels(repo_root)
    if not kernels:
        display(Markdown(f"**No kernels found under `{repo_root}`** (expected `*/test.py`)."))
        return

    state: dict = {"spec": None, "sweep": None, "updating": False}

    # --- Top bar: kernel picker + rebuild button(s) ---
    kernel_dd = widgets.Dropdown(options=kernels, value=kernels[0], description="kernel:")
    rebuild_btn = widgets.Button(
        description="Build / Rebuild",
        button_style="primary",
        tooltip="Rescan kernel folders and compile the selected kernel",
        icon="refresh",
    )
    pull_btn = widgets.Button(
        description="Pull & Rebuild",
        tooltip="Run git pull --ff-only and rebuild the selected kernel",
        icon="download",
    )
    status_out = widgets.Output()

    # --- Correctness section ---
    check_out = widgets.Output()

    # --- Compare section ---
    op_dd = widgets.Dropdown(options=["mine"], value="mine", description="op:")
    n_input = widgets.BoundedIntText(value=8, min=1, max=1 << 24, description="n:")
    compare_btn = widgets.Button(description="New inputs", icon="random")
    compare_out = widgets.Output()

    # --- Sweep section ---
    k_slider = widgets.IntRangeSlider(
        value=(10, 20),
        min=1,
        max=30,
        step=1,
        description="k (n=2^k):",
        continuous_update=False,
        layout=widgets.Layout(width="360px"),
    )
    metric_dd = widgets.Dropdown(options=[("time (ms)", "ms")], value="ms", description="plot:")
    sweep_btn = widgets.Button(description="Run benchmark", button_style="info", icon="play")
    sweep_out = widgets.Output()

    def render_compare(*_) -> None:
        spec = state["spec"]
        if spec is None or state["updating"]:
            return
        with compare_out:
            clear_output(wait=True)
            try:
                ops = explore.ops_of(spec)
                op_name = op_dd.value if op_dd.value in ops else next(iter(ops))
                cmp = explore.compare(
                    ops[op_name],
                    spec.ref,
                    spec.make_inputs(n_input.value),
                    rtol=getattr(spec, "rtol", None),
                    atol=getattr(spec, "atol", None),
                )
            except Exception:
                traceback.print_exc()
                return

            display(pd.DataFrame([cmp["summary"]]))
            fig = explore.diff_plot(cmp["out"], cmp["expected"])
            display(fig)
            plt.close(fig)

            if cmp["mismatches"]:
                display(Markdown("**First mismatches**"))
                display(pd.DataFrame(cmp["mismatches"]))

            mine_txt = html.escape(str(cmp["out"]))
            ref_txt = html.escape(str(cmp["expected"]))
            display(
                HTML(
                    "<div style='display:flex;gap:16px;flex-wrap:wrap'>"
                    "<div style='flex:1;min-width:260px;border:1px solid #8884;padding:8px;border-radius:4px'>"
                    f"<strong>mine</strong><pre style='margin:6px 0 0;overflow:auto'>{mine_txt}</pre></div>"
                    "<div style='flex:1;min-width:260px;border:1px solid #8884;padding:8px;border-radius:4px'>"
                    f"<strong>ref</strong><pre style='margin:6px 0 0;overflow:auto'>{ref_txt}</pre></div>"
                    "</div>"
                )
            )

    def render_sweep_plot(*_) -> None:
        spec = state["spec"]
        if spec is None or state["updating"]:
            return
        with sweep_out:
            clear_output(wait=True)
            if state["sweep"] is None:
                display(Markdown("Click **Run benchmark** to time the sweep."))
                return
            fig = explore.plot(
                state["sweep"],
                metric_dd.value,
                ref_label=getattr(spec, "baseline_label", "torch"),
            )
            display(fig)
            plt.close(fig)
            display(pd.DataFrame(state["sweep"]))

    def run_sweep(_=None) -> None:
        spec = state["spec"]
        if spec is None:
            return
        sweep_btn.disabled = True
        try:
            with sweep_out:
                clear_output(wait=True)
                lo, hi = k_slider.value
                display(Markdown(f"Benchmarking `n = 2^{lo} .. 2^{hi}`..."))
                rows = explore.sweep(
                    explore.ops_of(spec),
                    spec.ref,
                    spec.make_inputs,
                    [1 << k for k in range(lo, hi + 1)],
                    bytes_moved=spec.bytes_moved,
                    flops=spec.flops,
                    baseline=getattr(spec, "baseline", None),
                    baseline_inputs=getattr(spec, "baseline_inputs", None),
                )
            state["sweep"] = rows
            render_sweep_plot()
        except Exception:
            with sweep_out:
                clear_output(wait=True)
                traceback.print_exc()
        finally:
            sweep_btn.disabled = False

    def show_unbuilt(*_) -> None:
        if state["updating"]:
            return
        state["spec"] = None
        state["sweep"] = None
        compare_btn.disabled = True
        sweep_btn.disabled = True
        with status_out:
            clear_output(wait=True)
            display(Markdown(f"Selected `{kernel_dd.value}`. Click **Build / Rebuild** to compile."))
        for out in (check_out, compare_out, sweep_out):
            with out:
                clear_output()

    def load_and_render(pull: bool = False) -> None:
        pull_btn.disabled = True
        rebuild_btn.disabled = True
        compare_btn.disabled = True
        sweep_btn.disabled = True
        try:
            with status_out:
                clear_output(wait=True)
                if pull:
                    ok, git_msg = _git_pull(repo_root)
                    print(f"[git pull] {git_msg}")
                    if not ok:
                        print("(continuing with local files)")

                fresh_kernels = explore.discover_kernels(repo_root)
                if fresh_kernels and list(kernel_dd.options) != fresh_kernels:
                    prev = kernel_dd.value
                    state["updating"] = True
                    try:
                        kernel_dd.options = fresh_kernels
                        kernel_dd.value = prev if prev in fresh_kernels else fresh_kernels[0]
                    finally:
                        state["updating"] = False

                kname = kernel_dd.value
                print(f"Building {kname}...")
                t0 = time.perf_counter()
                try:
                    spec = explore.load_spec(kname)
                except Exception:
                    state["spec"] = None
                    state["sweep"] = None
                    traceback.print_exc()
                    for out in (check_out, compare_out, sweep_out):
                        with out:
                            clear_output()
                    return
                dt = time.perf_counter() - t0
                gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "no CUDA device"
                print(f"Ready: {kname} ({dt:.2f}s) on {gpu}")

            state["spec"] = spec
            state["sweep"] = None
            ops = explore.ops_of(spec)

            metrics = [("time (ms)", "ms")]
            if spec.bytes_moved:
                metrics.append(("bandwidth (GB/s)", "gbs"))
            if spec.flops:
                metrics.append(("throughput (GFLOP/s)", "gflops"))

            state["updating"] = True
            try:
                op_names = list(ops)
                op_dd.options = op_names
                op_dd.value = op_names[0]
                _set_slider_bounds(k_slider, *spec.sweep_k)
                metric_dd.options = metrics
                metric_dd.value = metrics[-1][1]
            finally:
                state["updating"] = False

            with check_out:
                clear_output(wait=True)
                try:
                    rows = explore.check(
                        ops,
                        spec.ref,
                        spec.make_inputs,
                        spec.check_sizes,
                        rtol=getattr(spec, "rtol", None),
                        atol=getattr(spec, "atol", None),
                    )
                    status = "all OK" if all(r["ok"] for r in rows) else "**FAILURES**"
                    display(Markdown(f"### Correctness: {status}"))
                    display(pd.DataFrame(rows))
                except Exception:
                    traceback.print_exc()

            compare_btn.disabled = False
            sweep_btn.disabled = False
            render_compare()
            render_sweep_plot()
        finally:
            pull_btn.disabled = False
            rebuild_btn.disabled = False

    kernel_dd.observe(show_unbuilt, names="value")
    pull_btn.on_click(lambda _: load_and_render(pull=True))
    rebuild_btn.on_click(lambda _: load_and_render(pull=False))

    op_dd.observe(render_compare, names="value")
    n_input.observe(render_compare, names="value")
    compare_btn.on_click(render_compare)

    metric_dd.observe(render_sweep_plot, names="value")
    sweep_btn.on_click(run_sweep)

    top_controls = [kernel_dd, rebuild_btn]
    if show_git_pull:
        top_controls.append(pull_btn)

    ui = widgets.VBox(
        [
            widgets.HTML("<h2>Kernel explorer</h2>"),
            widgets.HBox(top_controls),
            status_out,
            check_out,
            widgets.HTML("<h3>Compare: mine vs ref on one input</h3>"),
            widgets.HBox([op_dd, n_input, compare_btn]),
            compare_out,
            widgets.HTML("<h3>Sweep</h3>"),
            widgets.HBox([k_slider, metric_dd, sweep_btn]),
            sweep_out,
        ]
    )
    display(ui)
    if auto_build:
        load_and_render(pull=False)
    else:
        show_unbuilt()
