#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>

#include "cuda_check.cuh"

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

__device__ __inline__ float2 warp_reduce(float max, float sum) {
  for (int stride = warpSize / 2; stride > 0; stride /= 2) {
    float remote_max = __shfl_down_sync(0xffffffff, max, stride);
    float remote_sum = __shfl_down_sync(0xffffffff, sum, stride);
    if (max == -INFINITY) {
      max = remote_max;
      sum = remote_sum;
    } else {
      float new_max = fmax(max, remote_max);
      sum = sum * __expf(max - new_max) +
            remote_sum * __expf(remote_max - new_max);
      max = new_max;
    }
  }
  float2 ret_val;
  ret_val.x = max;
  ret_val.y = sum;
  return ret_val;
}

__global__ void online_max_sum(const float *input, float *output_max,
                               float *output_sum, int N) {
  int warp_idx = threadIdx.x / warpSize;
  int lane_id = threadIdx.x % warpSize;

  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  float2 init;

  init.x = -INFINITY;
  init.y = 0.0;
  extern __shared__ float2 partials[];
  if (threadIdx.x < 32)
    partials[threadIdx.x] = init;

  if (idx < N) {
    init.x = input[idx];
    init.y = 1.0f;
  }
  float2 reduced = warp_reduce(init.x, init.y);
  if (lane_id == 0) {
    partials[warp_idx] = reduced;
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    float2 partial_r = partials[threadIdx.x];
    partial_r = warp_reduce(partial_r.x, partial_r.y);
    if (threadIdx.x == 0) {
      output_max[blockIdx.x] = partial_r.x;
      output_sum[blockIdx.x] = partial_r.y;
    }
  }
}

// Takes device pointers; shared by the standalone build and the torch wrapper.
void onlineMaxSumLaunch(const float *input_d, float *output_max_d,
                        float *output_sum_d, int n, int block_size = 512,
                        cudaStream_t stream = 0) {
  int blocks = (n + block_size - 1) / block_size;
  size_t shmem_bytes = ((block_size + 31) / 32) * sizeof(float2);
  online_max_sum<<<blocks, block_size, shmem_bytes, stream>>>(
      input_d, output_max_d, output_sum_d, n);
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor softmax_reduce(torch::Tensor input, int64_t block_size) {
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
  TORCH_CHECK(input.dim() == 1, "input must be 1D");
  TORCH_CHECK(input.numel() > 0, "input must be non-empty");
  TORCH_CHECK(block_size > 0 && block_size <= 1024 && block_size % 32 == 0,
              "block_size must be a multiple of 32 in (0, 1024]");

  input = input.contiguous();
  int n = static_cast<int>(input.numel());
  int bs = static_cast<int>(block_size);
  int blocks = (n + bs - 1) / bs;
  auto out = torch::empty({2, blocks}, input.options());

  onlineMaxSumLaunch(input.data_ptr<float>(), out[0].data_ptr<float>(),
                     out[1].data_ptr<float>(), n, bs,
                     at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

#endif

#ifdef STANDALONE
// ---- standalone program (CMake / nvcc -DSTANDALONE) ----
void onlineMaxSum(const float *input_h, float *output_max_h,
                  float *output_sum_h, int n, int block_size = 512) {
  int blocks = (n + block_size - 1) / block_size;
  size_t in_bytes = static_cast<size_t>(n) * sizeof(float);
  size_t out_bytes = static_cast<size_t>(blocks) * sizeof(float);

  float *input_d, *output_max_d, *output_sum_d;
  CUDA_CHECK(cudaMalloc((void **)&input_d, in_bytes));
  CUDA_CHECK(cudaMalloc((void **)&output_max_d, out_bytes));
  CUDA_CHECK(cudaMalloc((void **)&output_sum_d, out_bytes));

  CUDA_CHECK(cudaMemcpy(input_d, input_h, in_bytes, cudaMemcpyHostToDevice));

  onlineMaxSumLaunch(input_d, output_max_d, output_sum_d, n, block_size);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaMemcpy(output_max_h, output_max_d, out_bytes,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(output_sum_h, output_sum_d, out_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaFree(input_d));
  CUDA_CHECK(cudaFree(output_max_d));
  CUDA_CHECK(cudaFree(output_sum_d));
}

int main() {
  const int n = 1 << 20;
  const int block_size = 512;
  const int blocks = (n + block_size - 1) / block_size;

  float *input = new float[n];
  float *out_max = new float[blocks];
  float *out_sum = new float[blocks];
  for (int i = 0; i < n; ++i) {
    input[i] = std::sin(static_cast<float>(i) * 0.01f);
  }

  onlineMaxSum(input, out_max, out_sum, n, block_size);

  int errors = 0;
  for (int b = 0; b < blocks; ++b) {
    int start = b * block_size;
    int end = start + block_size < n ? start + block_size : n;
    float ref_max = -INFINITY;
    for (int i = start; i < end; ++i) {
      ref_max = std::fmax(ref_max, input[i]);
    }
    float ref_sum = 0.0f;
    for (int i = start; i < end; ++i) {
      ref_sum += std::exp(input[i] - ref_max);
    }
    if (!(std::fabs(out_max[b] - ref_max) <= 1e-4f &&
          std::fabs(out_sum[b] - ref_sum) <= 1e-3f)) {
      ++errors;
    }
  }
  printf("softmax_reduce n=%d (blocks=%d): %s (%d mismatches)\n", n, blocks,
         errors ? "FAIL" : "OK", errors);

  delete[] input;
  delete[] out_max;
  delete[] out_sum;
  return errors ? 1 : 0;
}
#endif
