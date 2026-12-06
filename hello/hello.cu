#include <cstdio>
#include <cuda_runtime.h>

#include "cuda_check.cuh"

__global__ void hello_kernel()
{
    printf("Hello from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main()
{
    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    printf("Running on %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);

    hello_kernel<<<2, 4>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("Hello from the host!\n");
    return 0;
}
