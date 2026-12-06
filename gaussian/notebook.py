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
    # and the repo root on sys.path so `gaussian` and `common` import.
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
    # Gaussian (box blur) kernel

    Runs `gaussian.cu` on an image and shows it next to the reference from
    `gaussian/test.py`. Upload your own image or use the generated one. After
    editing the `.cu`, click **Rebuild kernel**.
    """)
    return


@app.cell
def _(mo):
    rebuild = mo.ui.run_button(label="Rebuild kernel")
    upload = mo.ui.file(filetypes=[".png", ".jpg", ".jpeg", ".bmp", ".webp"], label="Upload image")
    ksize = mo.ui.slider(1, 31, step=2, value=7, label="kernel size", show_value=True)
    rgb = mo.ui.checkbox(label="RGB input (off: grayscale)")
    mo.hstack([rebuild, upload, ksize, rgb], justify="start")
    return ksize, rebuild, rgb, upload


@app.cell
def _(importlib, mo, rebuild):
    rebuild  # clicking the button re-runs this cell
    with mo.status.spinner("building gaussian..."):
        # Load test.py by path: this directory is first on sys.path, so
        # `import gaussian` could find a gaussian.py here instead of the package.
        # Executing it again recompiles the .cu if it changed.
        _loader = importlib.util.spec_from_file_location("gaussian_test", mo.notebook_dir() / "test.py")
        spec = importlib.util.module_from_spec(_loader)
        _loader.loader.exec_module(spec)
    return (spec,)


@app.cell
def _(Image, io, np, rgb, torch, upload):
    def test_image(h=480, w=641):
        """Gradient background plus pure red, green and blue discs.

        The odd width leaves a partial block at the right edge, and the sharp
        disc edges make the blur easy to see.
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
    if not rgb.value:
        # Same weights as the grayscale kernel, truncated to uint8.
        img = (img.double() @ torch.tensor([0.299, 0.587, 0.114], dtype=torch.double)).to(torch.uint8)
        img = img[..., None]
    # torchvision layout: (c, h, w) uint8 with c = 1 (gray) or 3 (RGB), each channel a separate plane
    img = img.permute(2, 0, 1).contiguous().cuda()
    return img, source


@app.cell
def _(img, ksize, mo, spec, torch):
    expected = spec.ref(img, ksize.value)
    try:
        mine = spec.op(img, ksize.value)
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
        diff = diff.amax(0)  # worst channel per pixel
        _summary = (f"{(diff > 0).sum().item()} of {diff.numel()} pixels differ, "
                    f"max abs diff {diff.max().item()}")
    else:
        diff = None
        _summary = (f"**shape/dtype mismatch:** mine {tuple(mine.shape)} {mine.dtype}, "
                    f"ref {tuple(expected.shape)} {expected.dtype}")

    _fig, _axes = plt.subplots(1, 4 if _shape_ok else 2, figsize=(16, 4))
    def _show(ax, t):
        # (c, h, w) -> what imshow wants: (h, w) gray or (h, w, 3) RGB
        if t.dim() == 3 and t.shape[0] == 1:
            ax.imshow(t[0].cpu(), cmap="gray", vmin=0, vmax=255)
        elif t.dim() == 3 and t.shape[0] == 3:
            ax.imshow(t.permute(1, 2, 0).cpu())
        else:
            ax.imshow(t.cpu() if t.dim() == 2 else t[0].cpu(), cmap="gray", vmin=0, vmax=255)

    _show(_axes[0], img)
    _axes[0].set_title(f"input {tuple(img.shape)}")
    _show(_axes[1], mine)
    _axes[1].set_title(f"mine {tuple(mine.shape)}")
    if _shape_ok:
        _show(_axes[2], expected)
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
def _(bench, expected, explore, img, ksize, mine, mo, spec):
    mo.stop(mine.shape != expected.shape)
    _bytes = img.numel() + expected.numel()  # ideal: read input once, write output once
    _args = (img, ksize.value)
    _rows = []
    for _who, _fn, _a in [
        ("mine", spec.op, _args),
        (spec.baseline_label, spec.baseline, spec.baseline_inputs(*_args)),
        ("ref (exact, fp64; correctness only)", spec.ref, _args),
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
