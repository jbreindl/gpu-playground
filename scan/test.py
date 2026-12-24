"""scan declarations, used by `just test scan` and the notebooks."""

from pathlib import Path

import torch

from common import explore
from common.harness import build

_DIR = Path(__file__).parent
_DECLS = "torch::Tensor scan(torch::Tensor x);"

# Uncomment each variant as you implement it so `just test scan` only checks
# and benchmarks the variants you're actively working on.
VARIANTS = [
    ("coarsened", "coarsened.cu"),
    # ("lookback", "lookback.cu"),
    # ("brent_kung", "brent_kung.cu"),
]

ops = {
    name: build(_DIR / filename, cpp_decls=_DECLS, functions=["scan"]).scan
    for name, filename in VARIANTS
}


def ref(x):
    # Accumulate in float64 for an accurate ground truth, then cast back.
    return torch.cumsum(x, dim=0, dtype=torch.float64).to(x.dtype)


# Benchmark against native float32 torch.cumsum rather than the float64 ref.
def baseline(x):
    return torch.cumsum(x, dim=0)


baseline_label = "torch.cumsum"

# Parallel scan reorders floating-point additions relative to sequential sum.
rtol = 1e-3
atol = 1e-2


def make_inputs(n):
    return (torch.randn(n, device="cuda", dtype=torch.float32),)


def bytes_moved(n):
    # Ideal single-pass minimum: read x, write y (float32).
    # Multi-pass hierarchical scans move ~2x this, so their effective GB/s
    # will naturally sit below a single-pass decoupled look-back scan.
    return 2 * n * 4


flops = None

check_sizes = [
    1,
    31,
    32,
    33,
    255,
    256,
    257,
    1023,
    1024,
    1025,
    2047,
    2048,
    2049,
    4097,
    65537,
    1 << 20,
    10_000_019,
]
sweep_k = (10, 26)

if __name__ == "__main__":
    explore.main(globals())
