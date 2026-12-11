#include <cuda_runtime.h>

#include "cuda_check.cuh"

// Torch headers sit up here so clangd caches them in the preamble.
#ifdef TORCH_EXTENSION_NAME
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
#endif

#define OUTPUT_TILE_W 32
#define OUTPUT_TILE_H 4

__constant__ float K[31 * 31];

__global__ void conv2d_kernel(const float *input, float *output, int h, int w,
                              int r) {
  // set up shared memory
  extern __shared__ float s_input[];
  int kernel_size = 2 * r + 1;
  int input_tile_width = OUTPUT_TILE_W + kernel_size - 1;
  int input_tile_height = OUTPUT_TILE_H + kernel_size - 1;

  int out_row = threadIdx.y + blockDim.y * blockIdx.y;
  int out_col = threadIdx.x + blockDim.x * blockIdx.x;

  int tile_r0 = blockIdx.y * OUTPUT_TILE_H - r;
  int tile_c0 = blockIdx.x * OUTPUT_TILE_W - r;

  // load into shared memory
  for (int in_row = threadIdx.y; in_row < input_tile_height;
       in_row += blockDim.y) {
    int global_r = tile_r0 + in_row;

    for (int in_col = threadIdx.x; in_col < input_tile_width;
         in_col += blockDim.x) {
      int global_c = tile_c0 + in_col;
      int s_idx = in_row * input_tile_width + in_col;

      if (global_r >= 0 && global_r < h && global_c >= 0 && global_c < w) {
        s_input[s_idx] = input[global_r * w + global_c];
      } else {
        s_input[s_idx] = 0.0f;
      }
    }
  }
  __syncthreads();
  int s_row_base = threadIdx.y + r;
  int s_col_base = threadIdx.x + r;

  // do computation
  if (out_row < h && out_col < w) {
    float acc = 0;
    for (int m = -r; m < r + 1; m++) {
      int in_row_offset = (m + s_row_base) * input_tile_width;
      int k_row_offset = (m + r) * kernel_size;
      for (int n = -r; n < r + 1; n++) {
        int in_col = n + s_col_base;
        acc += K[k_row_offset + (n + r)] * s_input[in_row_offset + in_col];
      }
    }
    output[out_row * w + out_col] = acc;
  }
}

// f_d holds the (2r+1)^2 filter, row-major.
void conv2dLaunch(const float *x_d, const float *f_h, float *y_d, int h, int w,
                  int r, cudaStream_t stream = 0) {
  dim3 threadsPerBlock(OUTPUT_TILE_W, OUTPUT_TILE_H);
  dim3 blocksPerGrid((w + threadsPerBlock.x - 1) / threadsPerBlock.x,
                     (h + threadsPerBlock.y - 1) / threadsPerBlock.y);

  int kernel_size = (2 * r + 1);
  int input_tile_width = OUTPUT_TILE_W + kernel_size - 1;
  int input_tile_height = OUTPUT_TILE_H + kernel_size - 1;
  int input_tile_size = input_tile_width * input_tile_height;
  size_t smem = input_tile_size * sizeof(float);
  cudaMemcpyToSymbol(K, f_h, kernel_size * kernel_size * sizeof(float), 0,
                     cudaMemcpyDeviceToDevice);
  conv2d_kernel<<<blocksPerGrid, threadsPerBlock, smem>>>(x_d, y_d, h, w, r);
  cudaDeviceSynchronize();
}

#ifdef TORCH_EXTENSION_NAME
// ---- torch entry point (compiled only via load_inline) ----
torch::Tensor conv2d(torch::Tensor x, torch::Tensor f) {
  TORCH_CHECK(x.is_cuda() && f.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                  f.scalar_type() == torch::kFloat32,
              "inputs must be float32");
  TORCH_CHECK(x.dim() == 2 && f.dim() == 2, "inputs must be 2D");
  TORCH_CHECK(f.size(0) % 2 == 1 && f.size(0) == f.size(1),
              "filter must be square with odd size");

  x = x.contiguous();
  f = f.contiguous();
  auto y = torch::empty_like(x);
  if (x.numel() == 0) {
    return y;
  }

  conv2dLaunch(x.data_ptr<float>(), f.data_ptr<float>(), y.data_ptr<float>(),
               static_cast<int>(x.size(0)), static_cast<int>(x.size(1)),
               static_cast<int>(f.size(0) / 2),
               at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
#endif

#ifdef STANDALONE
#include <cmath>
#include <cstdio>
#include <vector>

// ---- standalone program (compiled with -DSTANDALONE) ----
void conv2dHost(const float *x_h, const float *f_h, float *y_h, int h, int w,
                int r) {
  int k = 2 * r + 1;
  size_t img_bytes = static_cast<size_t>(h) * w * sizeof(float);
  size_t flt_bytes = static_cast<size_t>(k) * k * sizeof(float);

  float *x_d = nullptr, *f_d = nullptr, *y_d = nullptr;
  CUDA_CHECK(cudaMalloc(&x_d, img_bytes));
  CUDA_CHECK(cudaMalloc(&f_d, flt_bytes));
  CUDA_CHECK(cudaMalloc(&y_d, img_bytes));

  CUDA_CHECK(cudaMemcpy(x_d, x_h, img_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(f_d, f_h, flt_bytes, cudaMemcpyHostToDevice));

  conv2dLaunch(x_d, f_d, y_d, h, w, r);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(y_h, y_d, img_bytes, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaFree(x_d));
  CUDA_CHECK(cudaFree(f_d));
  CUDA_CHECK(cudaFree(y_d));
}

int main() {
  const int h = 35, w = 50, r = 2;
  const int k = 2 * r + 1;

  std::vector<float> x(h * w), f(k * k), y(h * w, 0.0f);
  for (int i = 0; i < h * w; ++i) {
    x[i] = static_cast<float>((i % 7) - 3);
  }
  for (int i = 0; i < k * k; ++i) {
    f[i] = static_cast<float>((i % 5) - 2) * 0.25f;
  }

  conv2dHost(x.data(), f.data(), y.data(), h, w, r);

  int errors = 0;
  for (int row = 0; row < h; ++row) {
    for (int col = 0; col < w; ++col) {
      float expected = 0.0f;
      for (int dr = -r; dr <= r; ++dr) {
        for (int dc = -r; dc <= r; ++dc) {
          int rr = row + dr;
          int cc = col + dc;
          if (rr >= 0 && rr < h && cc >= 0 && cc < w) {
            expected += x[rr * w + cc] * f[(dr + r) * k + (dc + r)];
          }
        }
      }
      float got = y[row * w + col];
      if (std::fabs(got - expected) > 1e-4f) {
        if (errors < 10) {
          printf("mismatch at (%d, %d): got %.4f, expected %.4f\n", row, col,
                 got, expected);
        }
        ++errors;
      }
    }
  }

  printf("conv2d (%dx%d, r=%d): %s (%d mismatches)\n", h, w, r,
         errors ? "FAIL" : "OK", errors);
  return errors ? 1 : 0;
}
#endif
