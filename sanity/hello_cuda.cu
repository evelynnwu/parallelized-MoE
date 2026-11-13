// Lists the GPUs on this machine and runs one kernel (saxpy) to prove the
// toolchain, driver, and GPU_ARCHS setting all line up.

#include <cmath>
#include <cstdio>
#include <vector>

#include "common.h"

__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    printf("Found %d CUDA device(s)\n", count);
    for (int d = 0; d < count; d++) {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, d));
        printf("  [%d] %s  sm_%d%d  %d SMs  %.1f GB\n", d, p.name, p.major, p.minor,
               p.multiProcessorCount, p.totalGlobalMem / 1e9);
    }

    const int n = 1 << 20;
    const float a = 2.f;
    std::vector<float> x(n), y(n);
    for (int i = 0; i < n; i++) {
        x[i] = (float)(i % 100);
        y[i] = 1.f;
    }

    float *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, y.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    const int block = 256;
    saxpy<<<(n + block - 1) / block, block>>>(n, a, dx, dy);
    CUDA_CHECK(cudaGetLastError());  // launch errors (bad arch, bad config)
    CUDA_CHECK(cudaMemcpy(y.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int i = 0; i < n; i++)
        if (std::fabs(y[i] - (a * x[i] + 1.f)) > 1e-5f) bad++;

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));

    printf("saxpy on %d elements: %s\n", n, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
