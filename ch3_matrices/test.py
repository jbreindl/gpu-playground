"""ch3_matrices declarations, used by `just test ch3_matrices` and the root notebook."""

from pathlib import Path

import torch

from common import explore
from common.harness import build

# To add a variant: give it its own torch
# wrapper in a .cu, declare it in cpp_decls, list it in functions, and add it
# to ops. Each .cu needs its own build() call (one extension per file).
row_ext = build(
    Path(__file__).with_name("row.cu"),
    cpp_decls="torch::Tensor matmul_row(torch::Tensor a, torch::Tensor b);",
    functions=["matmul_row"],
)
col_ext = build(
    Path(__file__).with_name("col.cu"),
    cpp_decls="torch::Tensor matmul_col(torch::Tensor a, torch::Tensor b);",
    functions=["matmul_col"],
)

ops = {"row": row_ext.matmul_row, "col": col_ext.matmul_col}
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

check_sizes = [1, 2, 31, 255, 256, 257, 1000]  # n = rows of C; 257 spills into a 2nd block
sweep_k = (4, 10)  # sweep n = 2^k; one thread per row/col of C is slow, so stay small

if __name__ == "__main__":
    explore.main(globals())
