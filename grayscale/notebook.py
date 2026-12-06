import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import importlib.util
    import io
    import os
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image

    # Same environment `just test` sets up: toolkit location, T4-only builds,
    # and the repo root on sys.path so `grayscale` and `common` import.
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    ROOT = mo.notebook_dir().parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from common import explore
    from common.harness import bench

    return Image, bench, explore, importlib, io, mo, np, plt, torch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Grayscale kernel

    Runs `grayscale.cu` on an image and shows it next to the reference from
    `grayscale/test.py`. Upload your own image or use the generated one. After
    editing the `.cu`, click **Rebuild kernel**.
    """)
    return


@app.cell
def _(mo):
    rebuild = mo.ui.run_button(label="Rebuild kernel")
    upload = mo.ui.file(filetypes=[".png", ".jpg", ".jpeg", ".bmp", ".webp"], label="Upload image")
    mo.hstack([rebuild, upload], justify="start")
    return rebuild, upload


@app.cell
def _(importlib, mo, rebuild):
    rebuild  # clicking the button re-runs this cell
    with mo.status.spinner("building grayscale..."):
        # Load test.py by path: this directory is first on sys.path, so
        # `import grayscale` would find grayscale.py instead of the package.
        # Executing it again recompiles the .cu if it changed.
        _loader = importlib.util.spec_from_file_location("grayscale_test", mo.notebook_dir() / "test.py")
        spec = importlib.util.module_from_spec(_loader)
        _loader.loader.exec_module(spec)
    return (spec,)


@app.cell
def _(Image, io, np, torch, upload):
    def test_image(h=480, w=641):
        """Gradient background plus pure red, green and blue discs.

        The odd width leaves a partial block at the right edge, and the discs
        make the per-channel weights visible as three different gray levels.
        """
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        img = torch.stack([x * 255 // w, y * 255 // h, 255 - x * 255 // w], dim=-1)
        for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
            cx, cy = w * (i + 1) // 4, h // 2
            img[(x - cx) ** 2 + (y - cy) ** 2 < (h // 6) ** 2] = torch.tensor(color)
        return img.to(torch.uint8)

    if upload.value:
        _pil = Image.open(io.BytesIO(upload.contents())).convert("RGB")
        img = torch.from_numpy(np.asarray(_pil).copy())
        source = upload.name()
    else:
        img = test_image()
        source = "generated test image"
    img = img.cuda()  # (h, w, 3) uint8, RGB interleaved
    return img, source


@app.cell
def _(img, mo, spec, torch):
    expected = spec.ref(img)
    try:
        mine = spec.op(img)
        torch.cuda.synchronize()
        error = None
    except Exception as e:
        mine, error = None, e
    mo.stop(error is not None, mo.callout(mo.md(f"**Kernel failed:** `{error}`"), kind="danger"))
    return expected, mine


@app.cell
def _(expected, img, mine, mo, plt, source):
    _shape_ok = mine.shape == expected.shape and mine.dtype == expected.dtype
    if _shape_ok:
        diff = (mine.int() - expected.int()).abs()
        _summary = (f"{(diff > 0).sum().item()} of {diff.numel()} pixels differ, "
                    f"max abs diff {diff.max().item()}")
    else:
        diff = None
        _summary = (f"**shape/dtype mismatch:** mine {tuple(mine.shape)} {mine.dtype}, "
                    f"ref {tuple(expected.shape)} {expected.dtype}")

    _fig, _axes = plt.subplots(1, 4 if _shape_ok else 2, figsize=(16, 4))
    _axes[0].imshow(img.cpu())
    _axes[0].set_title(f"input {tuple(img.shape)}")
    if mine.dim() == 2:
        _axes[1].imshow(mine.cpu(), cmap="gray", vmin=0, vmax=255)
    else:
        _axes[1].imshow(mine.cpu())
    _axes[1].set_title(f"mine {tuple(mine.shape)}")
    if _shape_ok:
        _axes[2].imshow(expected.cpu(), cmap="gray", vmin=0, vmax=255)
        _axes[2].set_title("ref")
        _im = _axes[3].imshow(diff.cpu(), cmap="magma")
        _axes[3].set_title("|mine - ref|")
        _fig.colorbar(_im, ax=_axes[3])
    for _ax in _axes:
        _ax.axis("off")
    _fig.tight_layout()

    mo.vstack([mo.md(f"## {source}\n\n{_summary}"), _fig])
    return


@app.cell
def _(bench, expected, explore, img, mine, mo, spec):
    mo.stop(mine.shape != expected.shape)
    _bytes = img.numel() + expected.numel()  # read RGB, write gray
    _rows = []
    for _who, _fn, _a in [
        ("mine", spec.op, (img,)),
        (spec.baseline_label, spec.baseline, spec.baseline_inputs(img)),
        ("ref (exact, fp64; correctness only)", spec.ref, (img,)),
    ]:
        _ms = bench(_fn, *_a)
        _rows.append({"": _who, "ms": round(_ms, 4), "GB/s": round(_bytes / (_ms * 1e-3) / 1e9, 1)})
    mo.vstack([
        mo.md(f"## Timing on this image (T4 peak ≈ {explore.T4_PEAK_GBS} GB/s)"),
        mo.ui.table(_rows, selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()
