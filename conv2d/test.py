"""conv2d declarations, used by `just test conv2d` and the root notebook."""

from math import isqrt
from pathlib import Path

import torch
import torch.nn.functional as F

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("conv2d.cu"),
    cpp_decls="torch::Tensor conv2d(torch::Tensor x, torch::Tensor f);",
    functions=["conv2d"],
)

op = ext.conv2d

RADIUS = 2  # filter is (2 * RADIUS + 1)^2
K = 2 * RADIUS + 1


def dims(n):
    """Near-square (h, w) with h * w >= n; odd sizes leave partial blocks."""
    h = max(1, isqrt(n))
    return h, (n + h - 1) // h


def ref(x, f):
    # torch's conv is cross-correlation (PMPP's formula); padding zero-fills the
    # ghost cells. float64 keeps cuDNN's TF32 out of the ground truth.
    y = F.conv2d(x.double()[None, None], f.double()[None, None], padding=f.shape[0] // 2)
    return y[0, 0].float()


baseline_label = "torch conv2d"


def baseline_inputs(x, f):
    return x[None, None], f[None, None]


def baseline(x, f):
    return F.conv2d(x, f, padding=f.shape[-1] // 2)


rtol = 1e-4
atol = 1e-4


def make_inputs(n):
    return torch.randn(dims(n), device="cuda"), torch.randn(K, K, device="cuda")


def bytes_moved(n):
    h, w = dims(n)
    return 2 * h * w * 4  # ideal: read x once, write y once (float32)


def flops(n):
    h, w = dims(n)
    return 2 * h * w * K * K  # one multiply-add per filter tap per output


check_sizes = [1, 2, 15, 256, 257, 1000, 1 << 20, 1920 * 1080, 10_000_019]  # n = pixel count
sweep_k = (10, 26)

if __name__ == "__main__":
    explore.main(globals())
