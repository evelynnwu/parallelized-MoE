#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>

#include "cuda_check.h"
#include "moe.h"

// Router, one thread per token t:
//   logits[e] = sum_k x[t, k] * Wg[k, e] + b[e]  
//   probs     = softmax(logits)
//   indices[t] = argmax_e probs[e]  
//   weights[t] = probs[indices[t]]
#define MAX_E 128
#define MAX_N 4096

__global__ void kernelRouter(int N, int D, int E, const __half* x, const float* Wg,
                             const float* b, int32_t* indices, float* weights) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;

    // line 37 from sequential_moe.py, logits[e] = x[t] . Wg[:, e] + b[e]
    float logits[MAX_E];
    for (int e = 0; e < E; e++) {
        logits[e] = b[e];
        for (int i = 0; i < D; i++) {
            logits[e] += __half2float(x[t * D + i]) * Wg[i * E + e];
        }
    }

    // find argmax (see next step)
    int best = 0;
    for (int e = 1; e < E; e++) {
        if (logits[e] > logits[best]) best = e; 
    }

    // softmax (first subtract logits[best] from each element so we don't have any overflow)
    float sum = 0.f;
    for (int e = 0; e < E; e++) {
        sum += expf(logits[e] - logits[best]);
    }

    // line 38
    indices[t] = best;
    weights[t] = expf(logits[best] - logits[best]) / sum; 
}

// One thread per token. Token t takes the next free position in its expert with
// atomicAdd, so positions are unique but in arbitrary order (not token order):
// with drops, which tokens are kept differs from the reference.
// Tokens with position >= cap are dropped. Empty slots are already -1 / zero.
// After the kernel, cursor[e] = tokens routed to e (including dropped ones).
__global__ void kernelDispatch(int N, int D, int E, int cap, const int32_t* indices,
                               const __half* x, int32_t* cursor, int32_t* slotToken, __half* expertIn) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;

    int e = indices[t];
    int pos = atomicAdd(&cursor[e], 1);  // old value, so each token gets its own position
    if (pos >= cap) return;              // expert full: drop

    int slot = e * cap + pos;
    slotToken[slot] = t;
    for (int k = 0; k < D; k++) {
        expertIn[(size_t)slot * D + k] = x[(size_t)t * D + k];
    }
}

// One thread per element: out[i] = GELU(in[i]):
// PyTorch equation:  0.5f * h * (1.f + erff(h * 0.70710678f)), h represents hidden layer input
// Output is fp16 because it feeds the second (fp16) GEMM.
__global__ void kernelGelu(size_t n, const float* in, __half* out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float h = in[i];
    float g = 0.5f * h * (1.f + erff(h * 0.70710678f));
    out[i] = __float2half(g);
}

// Line 47 equivalent from sequential_moe.py
__global__ void kernelCombine(int numSlots, int D, const int32_t* slotToken,
                              const float* weights, const float* expertOut, float* y) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; // total number of threads is numSlots * D (number of columns aka d_model)
    if (i >= (size_t) numSlots * D) {
        return;
    }
    size_t slot = i / D; // each expert gets cap number of slots
    size_t col = i % D; // col is the d_model index (a specific embedding index for each token)
    int32_t t = slotToken[slot]; // if slotToken = [2, 1, 3, -1, -1] then 2, 1, 3 are relevant_token_ids and -1 means no tokens 
    if (t >= 0) { // there is a token here (it's -1 otherwise). 
        y[t * D + col] = weights[t] * expertOut[slot * D + col];
    }
}

////////////////////////////////////////////////////////////////////////////////
// cuBLAS helper (from sanity/cublas_test.cu)
////////////////////////////////////////////////////////////////////////////////

// Row-major C[M,N] = A[M,K] * B[K,N]; A and B fp16, C fp32, fp32 accumulate.
// cuBLAS is column-major, so compute C^T = B^T * A^T by swapping A/B and M/N.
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

static const __half* asHalf(const uint16_t* p) { return reinterpret_cast<const __half*>(p); }
static __half* asHalf(uint16_t* p) { return reinterpret_cast<__half*>(p); }

////////////////////////////////////////////////////////////////////////////////
// CudaMoE
////////////////////////////////////////////////////////////////////////////////

CudaMoE::CudaMoE() {}

CudaMoE::~CudaMoE() {
    if (cublas) cublasDestroy(cublas);
    cudaFree(dX);
    cudaFree(dWg);
    cudaFree(dB);
    cudaFree(dW1);
    cudaFree(dW2);
    cudaFree(dIndices);
    cudaFree(dWeights);
    cudaFree(dCursor);
    cudaFree(dSlotToken);
    cudaFree(dExpertIn);
    cudaFree(dHidden);
    cudaFree(dHiddenAct);
    cudaFree(dExpertOut);
    cudaFree(dY);
}

void CudaMoE::setup(const MoEData& data, int this_gpu_first_token, int this_gpu_num_tokens, int this_gpu_rank) {
    int num_gpus = -1;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    if (num_gpus <= 0) {
        fprintf(stderr, "No CUDA devices found\n");
        exit(1);
    }
    CUDA_CHECK(cudaSetDevice(this_gpu_rank % num_gpus));

    if (this_gpu_first_token < 0 || this_gpu_num_tokens <= 0 ||
        this_gpu_first_token + this_gpu_num_tokens > data.cfg.N) 
    {
        printf("incorrect token slicing: first_token=%d, num_tokens=%d, but N=%d\n",
                this_gpu_first_token, this_gpu_num_tokens, data.cfg.N);
        exit(1);
    }

    cfg = data.cfg;
    cfg.N = this_gpu_num_tokens;
    if (this_gpu_num_tokens != data.cfg.N)
        cfg.cap = (int)std::ceil((double)cfg.C * this_gpu_num_tokens / cfg.E);

    const size_t N = cfg.N, D = cfg.d_model, F = cfg.d_ff, E = cfg.E, slots = E * cfg.cap;
    if (cfg.E > MAX_E) {
        fprintf(stderr, "E=%d is larger than MAX_E=%d in moe.cu; raise MAX_E\n", cfg.E, MAX_E);
        exit(1);
    }

    CUBLAS_CHECK(cublasCreate(&cublas));

    CUDA_CHECK(cudaMalloc(&dX, N * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dWg, D * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dW1, E * D * F * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dW2, E * F * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dIndices, N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dWeights, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dCursor, E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dSlotToken, slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dExpertIn, slots * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dHidden, slots * F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dHiddenAct, slots * F * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dExpertOut, slots * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, N * D * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(dX, data.x.data() + (size_t)this_gpu_first_token * D, N * D * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWg, data.Wg.data(), D * E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, data.b.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW1, data.W1.data(), E * D * F * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW2, data.W2.data(), E * F * D * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

void CudaMoE::forward() {
    const int N = cfg.N, D = cfg.d_model, F = cfg.d_ff, E = cfg.E, cap = cfg.cap;
    const size_t slots = (size_t)E * cap;
    const int block = 256;
    auto blocks = [&](size_t n) { return (unsigned)((n + block - 1) / block); };

    // 1. Router: top-1 expert and gate weight per token.
    kernelRouter<<<blocks(N), block>>>(N, D, E, asHalf(dX), dWg, dB, dIndices, dWeights);
    CUDA_CHECK(cudaGetLastError());

    // 2. Dispatch into the [E, cap, D] buffer. Empty slots must read as -1 / zero rows.
    CUDA_CHECK(cudaMemset(dSlotToken, 0xff, slots * sizeof(int32_t)));  // all bytes 0xff = -1
    CUDA_CHECK(cudaMemset(dExpertIn, 0, slots * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(dCursor, 0, E * sizeof(int32_t)));  // every forward() starts with empty experts
    kernelDispatch<<<blocks(N), block>>>(N, D, E, cap, dIndices, asHalf(dX), dCursor, dSlotToken,
                                         asHalf(dExpertIn));
    CUDA_CHECK(cudaGetLastError());

    // 3. Expert FFNs: GELU(in * W1[e]) * W2[e], on all cap rows of each expert
    //    (empty slots are zero rows, wasted but harmless).
    for (int e = 0; e < E; e++)
        // gemmRowMajor(handle, M, N, K, A, B, C) computes C[MxN] = A[MxK] * B[KxN]
        gemmRowMajor(cublas, cap, F, D, asHalf(dExpertIn) + (size_t)e * cap * D,
                     asHalf(dW1) + (size_t)e * D * F, dHidden + (size_t)e * cap * F);
    kernelGelu<<<blocks(slots * F), block>>>(slots * F, dHidden, asHalf(dHiddenAct));
    CUDA_CHECK(cudaGetLastError());
    for (int e = 0; e < E; e++)
        gemmRowMajor(cublas, cap, D, F, asHalf(dHiddenAct) + (size_t)e * cap * F,
                     asHalf(dW2) + (size_t)e * F * D, dExpertOut + (size_t)e * cap * D);

    // 4. Combine back into token order, scaled by the gate weight.
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)N * D * sizeof(float)));
    kernelCombine<<<blocks(slots * D), block>>>((int)slots, D, dSlotToken, dWeights,
                                                dExpertOut, dY);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaMoE::getRouting(int32_t* indices, float* weights) {
    CUDA_CHECK(cudaMemcpy(indices, dIndices, cfg.N * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(weights, dWeights, cfg.N * sizeof(float), cudaMemcpyDeviceToHost));
}

void CudaMoE::getOutput(float* y) {
    CUDA_CHECK(cudaMemcpy(y, dY, (size_t)cfg.N * cfg.d_model * sizeof(float),
                          cudaMemcpyDeviceToHost));
}
