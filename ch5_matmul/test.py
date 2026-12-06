"""ch5_matmul declarations, used by `just test ch5_matmul` and the root notebook."""

from pathlib import Path

import torch

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("matmul.cu"),
    cpp_decls="torch::Tensor matmul(torch::Tensor a, torch::Tensor b);",
    functions=["matmul"],
)

op = ext.matmul
ref = torch.matmul


def dims(n):
    """(m, k, n) for A (m x k) @ B (k x n) -> C (m x n).

    Deliberately non-square, so mixing up m, n and k in the indexing shows up
    as a wrong answer (or a crash) instead of passing by accident.
    """
    return n, n + 7, n + 3


def make_inputs(n):
    m, k, cols = dims(n)
    return (torch.randn(m, k, device="cuda"), torch.randn(k, cols, device="cuda"))


def bytes_moved(n):
    m, k, cols = dims(n)
    return 4 * (m * k + k * cols + m * cols)  # read A and B once, write C (float32)


def flops(n):
    m, k, cols = dims(n)
    return 2 * m * k * cols  # one multiply + one add per (row, col, elem)


# Summing k products in a different order than cuBLAS drifts by a few ulps of
# the result (~sqrt(k) in size), which torch's float32 defaults are too tight for.
rtol, atol = 1e-4, 1e-3

check_sizes = [1, 2, 15, 16, 17, 31, 255, 256, 257, 1000]  # 17 spills into a 2nd tile
sweep_k = (4, 12)  # sweep n = 2^k

if __name__ == "__main__":
    explore.main(globals())
