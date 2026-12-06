#include <cstdio>
#include <cuda_runtime.h>

#include "cuda_check.cuh"

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

// TODO: swap this out with the dynamic version
#define TILE_WIDTH 16

// C = A @ B, with A (M x K), B (K x N), C (M x N), all row-major
__global__ void matrix_multiplication_kernel(const float *A, const float *B,
                                             float *C, int M, int N, int K) {
  // init shared mem
  __shared__ float Ads[TILE_WIDTH][TILE_WIDTH];
  __shared__ float Bds[TILE_WIDTH][TILE_WIDTH];

  int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
  int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

  float acc = 0;

  // I think the tile checking here is incorrect
  for (int tile_k = 0; tile_k < (K + TILE_WIDTH - 1) / TILE_WIDTH; tile_k++) {
    // phase 1: load into smem
    float A_val = 0.0;
    float B_val = 0.0;

    int A_col = threadIdx.x + tile_k * TILE_WIDTH;
    if (row < M && A_col < K) {
      A_val = A[row * K + A_col];
    }

    int B_row = threadIdx.y + tile_k * TILE_WIDTH;
    if (col < N && B_row < K) {
      B_val = B[B_row * N + col];
    }
    Ads[threadIdx.y][threadIdx.x] = A_val;
    Bds[threadIdx.y][threadIdx.x] = B_val;

    __syncthreads();

    // not a fan of naming this little k
    // update accumulator
    for (int k = 0; k < TILE_WIDTH; k++) {
      acc += Ads[threadIdx.y][k] * Bds[k][threadIdx.x];
    }
    __syncthreads();
  }

  if (row < M && col < N) {
    C[row * N + col] = acc;
  }
}

// Takes device pointers; shared by the standalone build and the torch wrapper.
void matmul_launch(const float *A, const float *B, float *C, int M, int N,
                   int K) {
  // tile width uses SMEM and # threads
  int devId, max_threads, shared_mem;
  cudaGetDevice(&devId);
  cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerBlock, devId);
  cudaDeviceGetAttribute(&shared_mem, cudaDevAttrMaxSharedMemoryPerBlock,
                         devId);
  int tile_width;
  // works on gpu I use, will deepen later
  if (2 * max_threads * sizeof(float) < shared_mem) {
    tile_width = sqrt(max_threads);
  }
  size_t size = (tile_width * tile_width) * sizeof(float) * 2;
  dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
  dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                     (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

  matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M,
                                                                   N, K);
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor matmul(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "expected two matrices");
  TORCH_CHECK(a.scalar_type() == torch::kFloat32 &&
                  b.scalar_type() == torch::kFloat32,
              "inputs must be float32");

  a = a.contiguous();
  b = b.contiguous();
  int M = a.size(0);
  int K = a.size(1);
  int N = b.size(1);

  TORCH_CHECK(K == b.size(0), "shape mismatch");
  auto options =
      torch::TensorOptions().dtype(a.scalar_type()).device(torch::kCUDA);
  auto c = torch::empty({M, N}, options);

  matmul_launch(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(),
                M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}

#endif

#ifdef STANDALONE
void matmul(const float *A_h, const float *B_h, float *C_h, int M, int N,
            int K) {
  int size_a = M * K * sizeof(float);
  int size_b = K * N * sizeof(float);
  int size_c = M * N * sizeof(float);

  float *A_d, *B_d, *C_d;

  // alloc
  CUDA_CHECK(cudaMalloc((void **)&A_d, size_a));
  CUDA_CHECK(cudaMalloc((void **)&B_d, size_b));
  CUDA_CHECK(cudaMalloc((void **)&C_d, size_c));

  // move h -> d
  CUDA_CHECK(cudaMemcpy(A_d, A_h, size_a, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(B_d, B_h, size_b, cudaMemcpyHostToDevice));

  matmul_launch(A_d, B_d, C_d, M, N, K);
  CUDA_CHECK(cudaGetLastError());

  // move result d -> h
  CUDA_CHECK(cudaMemcpy(C_h, C_d, size_c, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaFree(A_d));
  CUDA_CHECK(cudaFree(B_d));
  CUDA_CHECK(cudaFree(C_d));
}

void printMatrix(const char *name, const float *mat, int rows, int cols) {
  printf("%s =\n", name);
  for (int r = 0; r < rows; r++) {
    for (int c = 0; c < cols; c++) {
      printf("%8.2f", mat[r * cols + c]);
    }
    printf("\n");
  }
}

int main() {
  const int M = 2, N = 4, K = 3;

  // A is M x K, B is K x N, C is M x N (all row-major)
  float A_h[M * K] = {1, 2, 3, 4, 5, 6};
  float B_h[K * N] = {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
  float C_h[M * N] = {0};

  matmul(A_h, B_h, C_h, M, N, K);

  printMatrix("A", A_h, M, K);
  printMatrix("B", B_h, K, N);
  printMatrix("C", C_h, M, N);
  return 0;
}
#endif
