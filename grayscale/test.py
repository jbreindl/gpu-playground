"""grayscale declarations, used by `just test grayscale` and the root notebook."""

from math import isqrt
from pathlib import Path

import torch
from kornia.color import rgb_to_grayscale

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("grayscale.cu"),
    cpp_decls="torch::Tensor grayscale(torch::Tensor a);",
    functions=["grayscale"],
)

op = ext.grayscale


def dims(n):
    """Near-square (h, w) with h * w >= n; odd sizes leave partial 16x16 blocks."""
    h = max(1, isqrt(n))
    return h, (n + h - 1) // h


def ref(img):
    # img is (h, w, 3) uint8, RGB interleaved. Same expression and order as the
    # kernel (double precision, truncating cast), so the result should match exactly.
    r, g, b = img.double().unbind(-1)
    return (0.299 * r + 0.587 * g + 0.114 * b).to(torch.uint8)


# Timing baseline: ref above is built for exactness (float64, several passes),
# so timing it would flatter the kernel. This is kornia's uint8 path (int32
# fixed-point, uint8 in and out), the same job as the kernel. It wants channels
# first, so the (h, w, 3) -> (3, h, w) copy happens outside the timed region. It
# rounds instead of truncating, so it isn't checked for correctness.
baseline_label = "kornia uint8"


def baseline_inputs(img):
    return (img.permute(2, 0, 1).contiguous(),)


baseline = rgb_to_grayscale


# The kernel's double math can round differently from torch's (nvcc fuses
# multiply-adds), so results landing exactly on an integer can truncate either way.
rtol, atol = 0, 1


def make_inputs(n):
    h, w = dims(n)
    return (torch.randint(0, 256, (h, w, 3), dtype=torch.uint8, device="cuda"),)


def bytes_moved(n):
    h, w = dims(n)
    return 4 * h * w  # read 3 bytes of RGB, write 1 byte of gray


flops = None  # e.g. lambda n: 2 * n**3 for an n x n matmul

check_sizes = [1, 15, 256, 257, 1000, 1 << 20, 1920 * 1080, 10_000_019]  # n = pixel count
sweep_k = (10, 26)  # sweep n = 2^k pixels over this range

if __name__ == "__main__":
    explore.main(globals())
