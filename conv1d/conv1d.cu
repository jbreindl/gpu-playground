#include <cuda_runtime.h>

#include "cuda_check.cuh"

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

// TODO: 1D convolution kernel (zero ghost cells, output same size as input)
__global__ void convolution_1d_kernel(const float* input, const float* kernel, float* output,
                                      int input_size, int kernel_size) {    
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < input_size) {
        // load relevant elems for this output
        float acc = 0.0;
        int radius = kernel_size / 2;
        for (int i = -radius; i < radius + 1; i++) { 
            int input_idx = idx + i;
            float i_elem = (input_idx >= 0 && input_idx < input_size)?input[input_idx]: 0.0f;
            float k_elem = kernel[i + radius];
            acc += k_elem * i_elem;
        }
        output[idx] = acc;
    }
}


// f_d holds the (2r+1)^1 filter, row-major.
void conv1dLaunch(const float *x_d, const float *f_d, float *y_d, int n, int r,
                  cudaStream_t stream = 0) {
  int kernel_size = r*2+1;
  int threadsPerBlock = 256;
  int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

  convolution_1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(x_d, f_d, y_d, n,
                                                            kernel_size);
  cudaDeviceSynchronize();
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor conv1d(torch::Tensor x, torch::Tensor f) {
  TORCH_CHECK(x.is_cuda() && f.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                  f.scalar_type() == torch::kFloat32,
              "inputs must be float32");
  TORCH_CHECK(x.dim() == 1 && f.dim() == 1, "inputs must be 1D");
  TORCH_CHECK(f.size(0) % 2 == 1, "filter size must be odd");

  x = x.contiguous();
  f = f.contiguous();
  auto y = torch::empty_like(x);
  if (x.numel() == 0) {
    return y;
  }

  conv1dLaunch(x.data_ptr<float>(), f.data_ptr<float>(), y.data_ptr<float>(),
               static_cast<int>(x.size(0)), static_cast<int>(f.size(0) / 2),
               at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
#endif
