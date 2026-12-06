#include <cstdio>
#include <cuda_runtime.h>

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

__global__ void grayscaleKernel(unsigned char *in, unsigned char *out, int h,
                                int w) {

  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (row < h && col < w) {

    int grayOffset = row * w + col;
    int rgbOffset = grayOffset * 3;

    unsigned char r = in[rgbOffset];
    unsigned char g = in[rgbOffset + 1];
    unsigned char b = in[rgbOffset + 2];
    out[grayOffset] = (0.299 * r + 0.587 * g + 0.114 * b);
  }
}

void grayscaleLaunch(unsigned char *A_d, unsigned char *C_d, int h, int w) {
  int threads = 16;

  dim3 dimGrid(ceil((float)w / threads), ceil((float)h / threads), 1);
  dim3 dimBlock(threads, threads, 1);
  grayscaleKernel<<<dimGrid, dimBlock>>>(A_d, C_d, h, w);
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor grayscale(torch::Tensor a) {
  TORCH_CHECK(a.is_cuda(), "inputs must be CUDA tensors");

  a = a.contiguous();
  int h = a.size(0);
  int w = a.size(1);

  auto c = torch::empty({h, w}, torch::kUInt8);
  c = c.to(torch::kCUDA);

  grayscaleLaunch(a.data_ptr<unsigned char>(), c.data_ptr<unsigned char>(), h,
                  w);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}

#endif

#ifdef STANDALONE
// TODO: standalone host code
int main() { return 0; }
#endif
