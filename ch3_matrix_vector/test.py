"""ch3_matrix_vector declarations, used by `just test ch3_matrix_vector` and the root notebook."""

from pathlib import Path

import torch

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("matvec.cu"),
    cpp_decls="torch::Tensor matrix_vector(torch::Tensor B, torch::Tensor c);",
    functions=["matrix_vector"],
)

op = ext.matrix_vector
ref = torch.mv


def dims(n):
    """(matrix_rows, vector_size) for a = B (rows x size) @ c (size).

    Non-square, so swapping rows and size in the indexing shows up as a wrong
    answer (or a crash) instead of passing by accident.
    """
    return n, n + 7


def make_inputs(n):
    rows, size = dims(n)
    return (torch.randn(rows, size, device="cuda"), torch.randn(size, device="cuda"))


def bytes_moved(n):
    rows, size = dims(n)
    return 4 * (rows * size + size + rows)  # read B and c once, write a (float32)


def flops(n):
    rows, size = dims(n)
    return 2 * rows * size  # one multiply + one add per element of B


# Summing `size` products in a different order than cuBLAS drifts by a few ulps.
rtol, atol = 1e-4, 1e-3

check_sizes = [1, 2, 31, 255, 256, 257, 1000, 4097]  # n = rows of B; 257 spills into a 2nd block
sweep_k = (6, 13)  # sweep n = 2^k; B is n x (n+7), so 2^13 is ~256 MB

if __name__ == "__main__":
    explore.main(globals())
