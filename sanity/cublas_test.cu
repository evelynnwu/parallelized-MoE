// Checks cublasGemmEx (FP16 inputs, FP32 accumulate, FP32 output) on row-major
// matrices against a CPU dot product, then times expert-sized GEMMs.
//
// cuBLAS is column-major. A row-major MxK matrix has the same bytes as a
// column-major KxM matrix, i.e. its transpose. So to get row-major
// C = A * B we ask cuBLAS for C^T = B^T * A^T: pass B first, A second, and
// swap M and N. No data is ever transposed.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include "common.h"

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t st_ = (call);                                          \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n  in %s\n", (int)st_,  \
                    __FILE__, __LINE__, #call);                               \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// Row-major C[M,N] = A[M,K] * B[K,N]. A and B are FP16, C is FP32.
static void gemmRowMajor(cublasHandle_t handle, int M, int N, int K,
                         const __half* A, const __half* B, float* C) {
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                              N, M, K, &alpha,
                              B, CUDA_R_16F, N,
                              A, CUDA_R_16F, K,
                              &beta,
                              C, CUDA_R_32F, N,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// 2x3 * 3x2 with a known answer, printed so row/column-major mixups are
// obvious by eye. Every value is exact in FP16, so the result must be exact.
static bool runTiny(cublasHandle_t handle) {
    const float a[6] = {1, 2, 3,
                        4, 5, 6};
    const float b[6] = {7, 8,
                        9, 10,
                        11, 12};
    const float want[4] = {58, 64,
                           139, 154};

    __half ha[6], hb[6];
    for (int i = 0; i < 6; i++) {
        ha[i] = __float2half(a[i]);
        hb[i] = __float2half(b[i]);
    }

    __half *dA, *dB;
    float* dC;
    CUDA_CHECK(cudaMalloc(&dA, sizeof ha));
    CUDA_CHECK(cudaMalloc(&dB, sizeof hb));
    CUDA_CHECK(cudaMalloc(&dC, 4 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, ha, sizeof ha, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hb, sizeof hb, cudaMemcpyHostToDevice));

    gemmRowMajor(handle, 2, 2, 3, dA, dB, dC);

    float got[4];
    CUDA_CHECK(cudaMemcpy(got, dC, sizeof got, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));

    bool ok = std::equal(got, got + 4, want);
    printf("tiny 2x3 * 3x2: [[%g %g] [%g %g]]  expected [[58 64] [139 154]]  %s\n",
           got[0], got[1], got[2], got[3], ok ? "ok" : "FAIL");
    return ok;
}

// Random row-major C = A * B with A: MxK, B: KxN. Checks `samples` random
// entries of C against a CPU dot product (every entry if samples <= 0), then
// times `iters` more GEMMs. Returns true if every checked entry matches.
static bool runCase(cublasHandle_t handle, const char* label, int M, int N, int K,
                    int samples, int iters) {
    std::mt19937 rng(418);
    std::uniform_real_distribution<float> unit(-1.f, 1.f);

    // fA/fB hold the same values as hA/hB after rounding to FP16, so the CPU
    // reference sees exactly the inputs the GPU sees.
    std::vector<__half> hA((size_t)M * K), hB((size_t)K * N);
    std::vector<float> fA(hA.size()), fB(hB.size());
    for (size_t i = 0; i < hA.size(); i++) {
        hA[i] = __float2half(unit(rng));
        fA[i] = __half2float(hA[i]);
    }
    for (size_t i = 0; i < hB.size(); i++) {
        hB[i] = __float2half(unit(rng));
        fB[i] = __half2float(hB[i]);
    }

    __half *dA, *dB;
    float* dC;
    CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half), cudaMemcpyHostToDevice));

    gemmRowMajor(handle, M, N, K, dA, dB, dC);  // also warms up cuBLAS before timing
    std::vector<float> hC((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int checked = 0, bad = 0;
    double maxErr = 0;
    auto check = [&](int i, int j) {
        double ref = 0;
        for (int k = 0; k < K; k++) ref += (double)fA[(size_t)i * K + k] * fB[(size_t)k * N + j];
        double err = std::fabs(hC[(size_t)i * N + j] - ref);
        maxErr = std::max(maxErr, err);
        if (err > 1e-3 * (1.0 + std::fabs(ref))) bad++;
        checked++;
    };
    if (samples <= 0) {
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) check(i, j);
    } else {
        for (int s = 0; s < samples; s++) check(rng() % M, rng() % N);
    }

    printf("%-20s M=%-5d N=%-5d K=%-5d checked=%-6d maxErr=%.2e  %s", label, M, N, K,
           checked, maxErr, bad ? "FAIL" : "ok");

    if (iters > 0) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int it = 0; it < iters; it++) gemmRowMajor(handle, M, N, K, dA, dB, dC);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        printf("  %.3f ms/gemm  %.1f TFLOP/s", ms / iters, 2.0 * M * N * K * iters / (ms * 1e9));
    }
    printf("\n");

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return bad == 0;
}

int main() {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    bool ok = runTiny(handle);
    // Odd, unequal sizes: a swapped M/N/K or leading dimension fails here.
    ok &= runCase(handle, "odd shape", 37, 53, 29, 0, 0);
    // Expert FFN shapes from the proposal (d_model = 1024, d_ff = 4096) for
    // 512 tokens: x * W1 then h * W2. Spot-checked, then timed.
    ok &= runCase(handle, "expert W1 (up)", 512, 4096, 1024, 2000, 50);
    ok &= runCase(handle, "expert W2 (down)", 512, 1024, 4096, 2000, 50);

    CUBLAS_CHECK(cublasDestroy(handle));
    printf("cuBLAS GEMM: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
