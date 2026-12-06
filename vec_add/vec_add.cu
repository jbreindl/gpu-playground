#include <cstdio>
#include <cuda_runtime.h>

#include "cuda_check.cuh"

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

__global__ void vecAddKernel(const float *A, const float *B, float *C, int n) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;

  if (i < n) {
    C[i] = A[i] + B[i];
  }
}

// Takes device pointers; shared by the standalone build and the torch wrapper.
void vecAddLaunch(const float *A_d, const float *B_d, float *C_d, int n,
                  cudaStream_t stream = 0) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  vecAddKernel<<<blocks, threads, 0, stream>>>(A_d, B_d, C_d, n);
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor vec_add(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(a.scalar_type() == torch::kFloat32 &&
                  b.scalar_type() == torch::kFloat32,
              "inputs must be float32");
  TORCH_CHECK(a.sizes() == b.sizes(), "shape mismatch");

  a = a.contiguous();
  b = b.contiguous();
  auto c = torch::empty_like(a);

  vecAddLaunch(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(),
               a.numel(), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}

#endif

#ifdef STANDALONE
// ---- standalone program (CMake defines STANDALONE) ----
void vecAdd(float *A_h, float *B_h, float *C_h, int n) {
  int size = n * sizeof(float);

  float *A_d, *B_d, *C_d;

  // alloc
  CUDA_CHECK(cudaMalloc((void **)&A_d, size));
  CUDA_CHECK(cudaMalloc((void **)&B_d, size));
  CUDA_CHECK(cudaMalloc((void **)&C_d, size));

  // move h -> d
  CUDA_CHECK(cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice));

  vecAddLaunch(A_d, B_d, C_d, n);
  CUDA_CHECK(cudaGetLastError());

  // move result d -> h
  CUDA_CHECK(cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaFree(A_d));
  CUDA_CHECK(cudaFree(B_d));
  CUDA_CHECK(cudaFree(C_d));
}

int main() {
  const int n = 1 << 20;
  float *A = new float[n], *B = new float[n], *C = new float[n];
  for (int i = 0; i < n; ++i) {
    A[i] = i;
    B[i] = 2.0f * i;
  }

  vecAdd(A, B, C, n);

  int errors = 0;
  for (int i = 0; i < n; ++i) {
    if (C[i] != 3.0f * i)
      ++errors;
  }
  printf("vec_add n=%d: %s (%d mismatches)\n", n, errors ? "FAIL" : "OK",
         errors);

  delete[] A;
  delete[] B;
  delete[] C;
  return errors ? 1 : 0;
}
#endif
