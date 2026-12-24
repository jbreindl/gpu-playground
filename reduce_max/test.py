"""reduce_max declarations, used by `just test reduce_max` and the root notebook."""

from pathlib import Path

import torch

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("reduce_max.cu"),
    cpp_decls="torch::Tensor reduce_max(torch::Tensor x);",
    functions=["reduce_max"],
)

op = ext.reduce_max
ref = torch.amax
baseline_label = "torch.amax"


def make_inputs(n):
    # All negative, so a max that starts from 0 can't pass by accident.
    return (torch.randn(n, device="cuda", dtype=torch.float32) - 10,)


def bytes_moved(n):
    return n * 4  # read x (float32); the single output is negligible


flops = None

check_sizes = [1, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4097, 65537, 1 << 20, 10_000_019]
sweep_k = (10, 26)

if __name__ == "__main__":
    explore.main(globals())
