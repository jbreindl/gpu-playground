"""gaussian (box blur) declarations, used by `just test gaussian` and the root notebook."""

from math import isqrt
from pathlib import Path

import torch
from kornia.filters import box_blur

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("gaussian.cu"),
    cpp_decls="torch::Tensor gaussian(torch::Tensor a, int ksize);",
    functions=["gaussian"],
)

op = ext.gaussian

KSIZE = 7  # window is (2 * (KSIZE // 2) + 1)^2 pixels


def dims(n):
    """Near-square (h, w) with h * w >= n; odd sizes leave partial 16x16 blocks."""
    h = max(1, isqrt(n))
    return h, (n + h - 1) // h


def ref(img, ksize):
    # img is (c, h, w) uint8, torchvision layout. Each output pixel is the mean of the
    # in-bounds pixels of its window, truncated like the kernel's cast.
    # kornia's box_blur divides by the full k*k window, so with zero padding it
    # is window_sum / k^2 at every pixel. Scaling back gives exact integer sums
    # and in-bounds counts, and dividing those matches the kernel's edge behavior.
    x = img.double()[None]
    k = 2 * (ksize // 2) + 1

    def window_sum(t):
        return (box_blur(t, k, border_type="constant") * (k * k)).round()

    total = window_sum(x)
    count = window_sum(torch.ones_like(x[:, :1]))
    return torch.div(total, count, rounding_mode="floor").to(torch.uint8)[0]


# Timing baseline: ref above is built for exactness (float64, extra passes for
# the in-bounds counts), so timing it would flatter the kernel. This is plain
# kornia on float32, its native dtype, converted outside the timed region. It
# zero-pads and divides by k*k at the edges, so it isn't checked for correctness.
baseline_label = "kornia fp32"


def baseline_inputs(img, ksize):
    return img.float()[None], 2 * (ksize // 2) + 1


def baseline(x, k):
    return box_blur(x, k, border_type="constant")


def make_inputs(n):
    h, w = dims(n)
    # torchvision layout (c, h, w); c = 3 tests RGB
    img = torch.randint(0, 256, (3, h, w), dtype=torch.uint8, device="cuda")
    return img, KSIZE


def bytes_moved(n):
    h, w = dims(n)
    return 2 * 3 * h * w  # ideal: each input byte read once, each output byte written once


def flops(n):
    h, w = dims(n)
    k = 2 * (KSIZE // 2) + 1
    return 3 * h * w * k * k  # one add per window pixel per output (ignores the edge shrinkage)

check_sizes = [1, 2, 15, 256, 257, 1000, 1 << 20, 1920 * 1080, 10_000_019]  # n = pixel count
sweep_k = (10, 26)  # sweep n = 2^k pixels over this range

if __name__ == "__main__":
    explore.main(globals())
