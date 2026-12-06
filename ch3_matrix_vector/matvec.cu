#include <cstdio>
#include <cuda_runtime.h>

#include "cuda_check.cuh"

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

__global__ void matrix_vector_kernel(float *a, float *B, float *c,
                                     int vector_size, int matrix_rows) {

  int row = threadIdx.x + blockIdx.x * blockDim.x;

  if (row < matrix_rows) {
    int row_idx = row * vector_size;
    float acc = 0;
    for (int i = 0; i < vector_size; i++) {
      float cur_b = B[row_idx + i];
      float cur_c = c[i];
      acc += cur_b * cur_c;
    }
    a[row] = acc;
  }
}

void matrix_vector_launch(float *a, float *B, float *c, int vector_size,
                          int matrix_rows) {
  int threads = 256;
  int blocks = (threads + matrix_rows - 1) / threads;
  matrix_vector_kernel<<<blocks, threads>>>(a, B, c, vector_size, matrix_rows);
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
// a = B @ c, with B (matrix_rows x vector_size) and c (vector_size), like torch.mv
torch::Tensor matrix_vector(torch::Tensor B, torch::Tensor c) {
  TORCH_CHECK(B.is_cuda() && c.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(B.dim() == 2 && c.dim() == 1, "expected a matrix and a vector");
  TORCH_CHECK(B.scalar_type() == torch::kFloat32 &&
                  c.scalar_type() == torch::kFloat32,
              "inputs must be float32");

  B = B.contiguous();
  c = c.contiguous();
  int matrix_rows = B.size(0);
  int vector_size = B.size(1);

  TORCH_CHECK(vector_size == c.size(0), "shape mismatch");
  auto options =
      torch::TensorOptions().dtype(B.scalar_type()).device(torch::kCUDA);
  auto a = torch::empty({matrix_rows}, options);

  matrix_vector_launch(a.data_ptr<float>(), B.data_ptr<float>(),
                       c.data_ptr<float>(), vector_size, matrix_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return a;
}

#endif

#ifdef STANDALONE
void matrix_vector(float *a_h, float *B_h, float *c_h, int vector_size,
                   int matrix_rows) {

  int size_a = matrix_rows * sizeof(float);
  int size_b = matrix_rows * vector_size * sizeof(float);
  int size_c = vector_size * matrix_rows * sizeof(float);

  float *a_d, *B_d, *c_d;

  // alloc
  CUDA_CHECK(cudaMalloc((void **)&a_d, size_a));
  CUDA_CHECK(cudaMalloc((void **)&B_d, size_b));
  CUDA_CHECK(cudaMalloc((void **)&c_d, size_c));

  CUDA_CHECK(cudaMemcpy(B_d, B_h, size_b, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(c_d, c_h, size_c, cudaMemcpyHostToDevice));

  matrix_vector_launch(a_d, B_d, c_d, vector_size, matrix_rows);
  CUDA_CHECK(cudaGetLastError());

  // move result d -> h
  CUDA_CHECK(cudaMemcpy(a_h, a_d, size_a, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaFree(a_d));
  CUDA_CHECK(cudaFree(B_d));
  CUDA_CHECK(cudaFree(c_d));
}

void printMatrix(const char *name, const float *M, int rows, int cols) {
  printf("%s =\n", name);
  for (int r = 0; r < rows; r++) {
    for (int c = 0; c < cols; c++) {
      printf("%8.2f", M[r * cols + c]);
    }
    printf("\n");
  }
}

int main() {
  const int vector_size = 2, matrix_rows = 5;

  // A is m x k, B is k x n, C is m x n (all row-major)
  float a[matrix_rows] = {0};
  float B[matrix_rows * vector_size] = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
  };
  float c[vector_size] = {1, 2};

  matrix_vector(a, B, c, vector_size, matrix_rows);

  printMatrix("B", B, matrix_rows, vector_size);
  printMatrix("C", c, vector_size, 1);
  printMatrix("A", a, matrix_rows, 1);
  return 0;
}
#endif
