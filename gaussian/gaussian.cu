#include <cstdio>
#include <cuda_runtime.h>

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

__global__ void gaussianKernel(unsigned char *in, unsigned char *out, int h,
                               int w, int blur_size) {

  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int channel = threadIdx.z;
  int baseOffset = channel * h * w;

  if (row < h && col < w) {
    int pixVal = 0;
    int pixels = 0;

    for (int blurRow = -blur_size; blurRow < blur_size + 1; blurRow++) {
      for (int blurCol = -blur_size; blurCol < blur_size + 1; blurCol++) {
        int curRow = row + blurRow;
        int curCol = col + blurCol;

        if (curRow >= 0 && curRow < h && curCol >= 0 && curCol < w) {
          pixVal += in[baseOffset + curRow * w + curCol];
          ++pixels;
        }
      }
    }
    out[baseOffset + row * w + col] = (unsigned int)((float)pixVal / pixels);
  }
}

void gaussianLaunch(unsigned char *A_d, unsigned char *C_d, int c, int h, int w,
                    int blur_size) {
  int threads = 16;

  dim3 dimGrid(ceil((float)w / threads), ceil((float)h / threads), 1);
  dim3 dimBlock(threads, threads, c);
  gaussianKernel<<<dimGrid, dimBlock>>>(A_d, C_d, h, w, blur_size);
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor gaussian(torch::Tensor a, int ksize) {
  TORCH_CHECK(a.is_cuda(), "inputs must be CUDA tensors");

  a = a.contiguous();
  int c = a.size(0);
  int h = a.size(1);
  int w = a.size(2);

  int blur_size = ksize / 2;

  auto out = torch::empty_like(a);

  gaussianLaunch(a.data_ptr<unsigned char>(), out.data_ptr<unsigned char>(), c,
                 h, w, blur_size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

#endif

#ifdef STANDALONE
// TODO: standalone host code
int main() { return 0; }
#endif
