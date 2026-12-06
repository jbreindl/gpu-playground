"""vec_add declarations, used by `just test vec_add` and the root notebook."""

from pathlib import Path

import torch

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("vec_add.cu"),
    cpp_decls="torch::Tensor vec_add(torch::Tensor a, torch::Tensor b);",
    functions=["vec_add"],
)

op = ext.vec_add
ref = torch.add


def make_inputs(n):
    return (torch.randn(n, device="cuda"), torch.randn(n, device="cuda"))


def bytes_moved(n):
    return 3 * n * 4  # read a, read b, write c (float32)


flops = None  # e.g. lambda n: 2 * n**3 for an n x n matmul

check_sizes = [1, 255, 256, 257, 1 << 20, 10_000_019]  # hit the boundary check
sweep_k = (10, 26)  # sweep n = 2^k over this range

if __name__ == "__main__":
    explore.main(globals())
