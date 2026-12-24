#include <cuda_runtime.h>

#include "cuda_check.cuh"

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

// TODO: sum reduction kernel(s)

// y_d is a single float and arrives uninitialized.
void reduceSumLaunch(const float *x_d, float *y_d, int n,
                     cudaStream_t stream = 0) {
  (void)x_d;
  (void)y_d;
  (void)n;
  (void)stream;
  // TODO: launch kernel(s)
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor reduce_sum(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "input must be float32");
  TORCH_CHECK(x.dim() == 1, "input must be 1D");
  TORCH_CHECK(x.numel() > 0, "input must be non-empty");

  x = x.contiguous();
  auto y = torch::empty(at::IntArrayRef{}, x.options());

  reduceSumLaunch(x.data_ptr<float>(), y.data_ptr<float>(),
                  static_cast<int>(x.numel()),
                  at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
#endif
