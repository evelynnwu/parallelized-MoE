#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>

#include "cuda_check.h"
#include "moe.h"

// Router, one thread per token t. rawLogits = x * Wg comes from a cuBLAS SGEMM
// in forward(), so each thread only loops over the E experts:
//   logits[e] = rawLogits[t, e] + b[e]
//   probs     = softmax(logits)
//   indices[t] = argmax_e probs[e]  
//   weights[t] = probs[indices[t]]
#define MAX_E 128
#define MAX_N 4096

__global__ void kernelRouter(int N, int E, const float* rawLogits, const float* b,
                             int32_t* indices, float* weights) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;

    // line 37 from sequential_moe.py, logits[e] = x[t] . Wg[:, e] + b[e]
    float logits[MAX_E];
    for (int e = 0; e < E; e++) {
        logits[e] = rawLogits[(size_t)t * E + e] + b[e];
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

// One thread per element: out[i] = float(in[i]). Used once in setup() to give the
// fp32 router GEMM an fp32 copy of x.
__global__ void kernelHalfToFloat(size_t n, const __half* in, float* out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __half2float(in[i]);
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

// Row-major C[M,N] = A[M,K] * B[K,N]; A and B have type `in` (CUDA_R_16F for the
// experts, CUDA_R_32F for the router, which the reference runs in fp32), C is
// fp32, fp32 accumulate. With fp32 inputs this is a plain fp32 GEMM (no TF32).
// cuBLAS is column-major, so compute C^T = B^T * A^T by swapping A/B and M/N.
// A and B are void*, so `in` must match what they point to.
static void gemmRowMajor(cublasHandle_t handle, int M, int N, int K, cudaDataType_t in,
                         const void* A, const void* B, float* C) {
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                              N, M, K, &alpha,
                              B, in, N,
                              A, in, K,
                              &beta,
                              C, CUDA_R_32F, N,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

static const __half* asHalf(const uint16_t* p) { return reinterpret_cast<const __half*>(p); }
static __half* asHalf(uint16_t* p) { return reinterpret_cast<__half*>(p); }

static const int kBlock = 256;
static unsigned blocks(size_t n) { return (unsigned)((n + kBlock - 1) / kBlock); }

////////////////////////////////////////////////////////////////////////////////
// CudaMoE
////////////////////////////////////////////////////////////////////////////////

CudaMoE::CudaMoE() {}

CudaMoE::~CudaMoE() {
    if (cublas) cublasDestroy(cublas);
    cudaFree(dX);
    cudaFree(dWg);
    cudaFree(dXfloat);
    cudaFree(dLogits);
    cudaFree(dB);
    cudaFree(dW1);
    cudaFree(dW2);
    cudaFree(dIndices);
    cudaFree(dWeights);
    cudaFree(dCursor);
    cudaFree(dSlotToken);
    cudaFree(dTokensByExpert);
    cudaFree(dRecvTokens);
    cudaFree(dHidden);
    cudaFree(dHiddenAct);
    cudaFree(dExpertOut);
    cudaFree(dRecvResults);
    cudaFree(dY);
}

void CudaMoE::setup(const MoEData& data, int this_gpu_first_token, int this_gpu_num_tokens, int this_gpu_rank,
                    int this_gpu_first_expert, int this_gpu_num_experts, int ep_ranks, int this_gpu_slice_start,
                    int this_gpu_within_slice_count) {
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
    if (ep_ranks > 0) {
        // Every rank sends every other rank cap rows per expert, so all ranks
        // must use the same cap: size it for the largest token slice.
        const int max_tokens = (data.cfg.N + ep_ranks - 1) / ep_ranks;
        cfg.cap = (int)std::ceil((double)cfg.C * max_tokens / cfg.E);
    } else if (this_gpu_num_tokens != data.cfg.N) {
        cfg.cap = (int)std::ceil((double)cfg.C * this_gpu_num_tokens / cfg.E);
    }

    expertParallel = ep_ranks > 0;
    numSrcBlocks = expertParallel ? ep_ranks : 1;
    firstExpert = expertParallel ? this_gpu_first_expert : 0;
    numLocalExperts = expertParallel ? this_gpu_num_experts : cfg.E;
    if (firstExpert < 0 || numLocalExperts <= 0 || firstExpert + numLocalExperts > cfg.E) {
        printf("incorrect expert slicing: first_expert=%d, num_experts=%d, but E=%d\n",
               firstExpert, numLocalExperts, cfg.E);
        exit(1);
    }

    int global_F = data.cfg.d_ff;
    int ff_start = (this_gpu_within_slice_count > 0) ? this_gpu_slice_start : 0;
    int ff_count = (this_gpu_within_slice_count > 0) ? this_gpu_within_slice_count : global_F;
    if (ff_start < 0 || ff_start + ff_count > global_F) {
        fprintf(stderr, "slicing was done incorrectly, resulting in impossible combination of values!\n");
        exit(1);
    }
    cfg.d_ff = ff_count;

    const size_t N = cfg.N, D = cfg.d_model, F = cfg.d_ff, E = cfg.E, LE = numLocalExperts;
    numSlots = E * cfg.cap;
    numRecvSlots = (size_t)numSrcBlocks * LE * cfg.cap;
    const size_t slots = numSlots, rows = numRecvSlots;
    if (cfg.E > MAX_E) {
        fprintf(stderr, "E=%d is larger than MAX_E=%d in moe.cu; raise MAX_E\n", cfg.E, MAX_E);
        exit(1);
    }

    CUBLAS_CHECK(cublasCreate(&cublas));

    CUDA_CHECK(cudaMalloc(&dX, N * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dWg, D * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dXfloat, N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dLogits, N * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dW1, LE * D * F * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dW2, LE * F * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dIndices, N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dWeights, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dCursor, E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dSlotToken, slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dTokensByExpert, slots * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dHidden, rows * F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dHiddenAct, rows * F * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dExpertOut, rows * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, N * D * sizeof(float)));
    if (expertParallel) {
        CUDA_CHECK(cudaMalloc(&dRecvTokens, rows * D * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dRecvResults, slots * D * sizeof(float)));
    }

    size_t GF = global_F;
    size_t w_first = (size_t)firstExpert * D * GF;
    CUDA_CHECK(cudaMemcpy(dX, data.x.data() + (size_t)this_gpu_first_token * D, N * D * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWg, data.Wg.data(), D * E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, data.b.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy2D(dW1, F * sizeof(uint16_t), data.W1.data() + w_first + ff_start, GF * sizeof(uint16_t),
                            F * sizeof(uint16_t), LE * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy2D(dW2, F * D * sizeof(uint16_t), data.W2.data() + w_first + (size_t)ff_start * D, GF * D * sizeof(uint16_t),
                            F * D * sizeof(uint16_t), LE, cudaMemcpyHostToDevice));

    // x never changes between forward() calls, so convert it to fp32 once here.
    kernelHalfToFloat<<<blocks(N * D), kBlock>>>(N * D, asHalf(dX), dXfloat);
    CUDA_CHECK(cudaGetLastError());
}

void CudaMoE::forward() {
    route();
    orderTokensByExpert();
    expertCompute();
    combine();
}

void CudaMoE::route() {
    const int N = cfg.N, D = cfg.d_model, E = cfg.E;

    // 1. Router: rawLogits[N, E] = x * Wg on cuBLAS, then top-1 expert and gate
    //    weight per token.
    gemmRowMajor(cublas, N, E, D, CUDA_R_32F, dXfloat, dWg, dLogits);
    kernelRouter<<<blocks(N), kBlock>>>(N, E, dLogits, dB, dIndices, dWeights);
    CUDA_CHECK(cudaGetLastError());
}

void CudaMoE::orderTokensByExpert() {
    const int N = cfg.N, D = cfg.d_model, E = cfg.E, cap = cfg.cap;
    const size_t slots = numSlots;

    // 2. Dispatch into the [E, cap, D] buffer. Empty slots must read as -1 / zero rows.
    CUDA_CHECK(cudaMemset(dSlotToken, 0xff, slots * sizeof(int32_t)));  // all bytes 0xff = -1
    CUDA_CHECK(cudaMemset(dTokensByExpert, 0, slots * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(dCursor, 0, E * sizeof(int32_t)));  // every forward() starts with empty experts
    kernelDispatch<<<blocks(N), kBlock>>>(N, D, E, cap, dIndices, asHalf(dX), dCursor, dSlotToken,
                                          asHalf(dTokensByExpert));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaMoE::expertCompute() {
    const int D = cfg.d_model, F = cfg.d_ff, cap = cfg.cap, LE = numLocalExperts;
    const size_t rows = numRecvSlots;

    // 3. Expert FFNs: GELU(in * W1[e]) * W2[e], on all cap rows of each expert
    // Each rank (numSrcBlocks) sends cap * LE tokens (padded for empty slots)
    const __half* in = asHalf(expertParallel ? dRecvTokens : dTokensByExpert);
    for (int el = 0; el < LE; el++) {// for each of the local experts on this GPU
       for (int s = 0; s < numSrcBlocks; s++)  { // for each rank that we are receiving tokens from (For EP, its just the number of ranks)
            const size_t row = ((size_t)s * LE + el) * cap; 
            // gemmRowMajor(handle, M, N, K, type, A, B, C) computes C[MxN] = A[MxK] * B[KxN]
            gemmRowMajor(cublas, cap, F, D, CUDA_R_16F, in + row * D,
                         asHalf(dW1) + (size_t)el * D * F, dHidden + row * F); // finds the weights of the relevant local expert (all local experts' weights are stored in offsets of dW)
        }
    }
    kernelGelu<<<blocks(rows * F), kBlock>>>(rows * F, dHidden, asHalf(dHiddenAct));
    CUDA_CHECK(cudaGetLastError());
    for (int el = 0; el < LE; el++){
        for (int s = 0; s < numSrcBlocks; s++) {
            const size_t row = ((size_t)s * LE + el) * cap;
            gemmRowMajor(cublas, cap, D, F, CUDA_R_16F, asHalf(dHiddenAct) + row * F,
                         asHalf(dW2) + (size_t)el * F * D, dExpertOut + row * D);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaMoE::combine() {
    const int N = cfg.N, D = cfg.d_model;
    const size_t slots = numSlots;

    // 4. Combine back into token order, scaled by the gate weight. Under EP the
    //    rows came back from the expert ranks into dRecvResults, in slot order.
    const float* out = expertParallel ? dRecvResults : dExpertOut;
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)N * D * sizeof(float)));
    kernelCombine<<<blocks(slots * D), kBlock>>>((int)slots, D, dSlotToken, dWeights, out, dY);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaMoE::getSendTokens(uint16_t* x) {
    CUDA_CHECK(cudaMemcpy(x, dTokensByExpert, numSlots * cfg.d_model * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost));
}

void CudaMoE::setRecvTokens(const uint16_t* x) {
    CUDA_CHECK(cudaMemcpy(dRecvTokens, x, numRecvSlots * cfg.d_model * sizeof(uint16_t),
                          cudaMemcpyHostToDevice));
}

void CudaMoE::getSendResults(float* y) {
    CUDA_CHECK(cudaMemcpy(y, dExpertOut, numRecvSlots * cfg.d_model * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaMoE::setRecvResults(const float* y) {
    CUDA_CHECK(cudaMemcpy(dRecvResults, y, numSlots * cfg.d_model * sizeof(float),
                          cudaMemcpyHostToDevice));
}

void CudaMoE::getRouting(int32_t* indices, float* weights) {
    CUDA_CHECK(cudaMemcpy(indices, dIndices, cfg.N * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(weights, dWeights, cfg.N * sizeof(float), cudaMemcpyDeviceToHost));
}

void CudaMoE::getOutput(float* y) {
    CUDA_CHECK(cudaMemcpy(y, dY, (size_t)cfg.N * cfg.d_model * sizeof(float),
                          cudaMemcpyDeviceToHost));
}
