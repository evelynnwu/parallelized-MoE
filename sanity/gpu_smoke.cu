#include <cstdio>

#include "common.h"
#include "gpu_smoke.h"

__global__ void fillKernel(int rank, int n, int* buf) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) buf[j] = rank * 1000 + j;
}

__global__ void checkKernel(int rank, int n, const int* buf, int* mismatches) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && buf[j] != j * 1000 + rank) atomicAdd(mismatches, 1);
}

int gpuSelectDevice(int localRank, int* deviceCount, char* name, int len) {
    CUDA_CHECK(cudaGetDeviceCount(deviceCount));
    int dev = localRank % *deviceCount;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    snprintf(name, len, "%s (sm_%d%d)", p.name, p.major, p.minor);
    return dev;
}

void gpuFillSendBuffer(int rank, int n, int* out) {
    int* d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(int)));
    fillKernel<<<(n + 255) / 256, 256>>>(rank, n, d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(out, d, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d));
}

int gpuCheckRecvBuffer(int rank, int n, const int* in) {
    int *d, *dBad, bad = 0;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dBad, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d, in, n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dBad, 0, sizeof(int)));
    checkKernel<<<(n + 255) / 256, 256>>>(rank, n, d, dBad);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&bad, dBad, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d));
    CUDA_CHECK(cudaFree(dBad));
    return bad;
}
