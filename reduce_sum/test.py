"""reduce_sum declarations, used by `just test reduce_sum` and the root notebook."""

from pathlib import Path

import torch

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("reduce_sum.cu"),
    cpp_decls="torch::Tensor reduce_sum(torch::Tensor x);",
    functions=["reduce_sum"],
)

op = ext.reduce_sum


def ref(x):
    # Accumulate in float64 for an accurate ground truth, then cast back.
    return x.sum(dtype=torch.float64).to(x.dtype)


# Benchmark against native float32 torch.sum rather than the float64 ref.
def baseline(x):
    return x.sum()


baseline_label = "torch.sum"

# Parallel reduction reorders floating-point additions relative to sequential sum.
rtol = 1e-4
atol = 1e-4


def make_inputs(n):
    # Non-negative so the sum can't cancel towards 0, which would make rtol meaningless.
    return (torch.rand(n, device="cuda", dtype=torch.float32),)


def bytes_moved(n):
    return n * 4  # read x (float32); the single output is negligible


flops = None

check_sizes = [1, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4097, 65537, 1 << 20, 10_000_019]
sweep_k = (10, 26)

if __name__ == "__main__":
    explore.main(globals())
