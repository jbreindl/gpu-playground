#include <cstdio>
#include <cuda_runtime.h>

#include "cuda_check.cuh"

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

__global__ void MatrixMulRow(const float *A, const float *B, float *C, int m,
                             int n, int k) {
  // get row idx
  int idx_y = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx_y < m) {
    int base_offset = idx_y * k;
    // cols in B
    for (int col = 0; col < n; col++) {
      float acc = 0;
      // paired elems
      for (int elem = 0; elem < k; elem++) {
        int idx_a = base_offset + elem;
        int idx_b = col + elem * n;
        float cur_a = A[idx_a];
        float cur_b = B[idx_b];
        acc += cur_a * cur_b;
      }
      C[idx_y * n + col] = acc;
    }
  }
}

// Takes device pointers; shared by the standalone build and the torch wrapper.
void matmulLaunch(const float *A_d, const float *B_d, float *C_d, int m, int n,
                  int k) {
  int threads = 256;
  int blocks = (m + threads - 1) / threads;

  MatrixMulRow<<<blocks, threads>>>(A_d, B_d, C_d, m, n, k);
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor matmul_row(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");

  a = a.contiguous();
  b = b.contiguous();
  int m = a.size(0);
  int n = b.size(1);
  int k = a.size(1);

  TORCH_CHECK(k == b.size(0), "shape mismatch");
  auto options =
      torch::TensorOptions().dtype(a.scalar_type()).device(torch::kCUDA);
  auto c = torch::empty({m, n}, options);

  matmulLaunch(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m,
               n, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}

#endif

#ifdef STANDALONE
void matmulRow(float *A_h, float *B_h, float *C_h, int m, int n, int k) {
  int size_a = m * k * sizeof(float);
  int size_b = n * k * sizeof(float);
  int size_c = m * n * sizeof(float);

  float *A_d, *B_d, *C_d;

  // alloc
  CUDA_CHECK(cudaMalloc((void **)&A_d, size_a));
  CUDA_CHECK(cudaMalloc((void **)&B_d, size_b));
  CUDA_CHECK(cudaMalloc((void **)&C_d, size_c));

  // move h -> d
  CUDA_CHECK(cudaMemcpy(A_d, A_h, size_a, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(B_d, B_h, size_b, cudaMemcpyHostToDevice));

  matmulLaunch(A_d, B_d, C_d, m, n, k);
  CUDA_CHECK(cudaGetLastError());

  // move result d -> h
  CUDA_CHECK(cudaMemcpy(C_h, C_d, size_c, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaFree(A_d));
  CUDA_CHECK(cudaFree(B_d));
  CUDA_CHECK(cudaFree(C_d));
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
  const int m = 2, n = 2, k = 3;

  // A is m x k, B is k x n, C is m x n (all row-major)
  float A_h[m * k] = {1, 2, 3, 4, 5, 6};
  float B_h[k * n] = {7, 8, 9, 10, 11, 12};
  float C_h[m * n] = {0};

  matmulRow(A_h, B_h, C_h, m, n, k);

  printMatrix("A", A_h, m, k);
  printMatrix("B", B_h, k, n);
  printMatrix("C", C_h, m, n);
  return 0;
}
#endif
