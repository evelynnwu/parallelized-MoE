#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>  

#include "cuda_check.h"
#include "moe.h"

// Router: picks each token's expert and its gate weight. One thread per token t.
// rawLogits = x * Wg comes from a cuBLAS SGEMM in route(), so each thread only
// loops over the E experts:
//   logits[e] = rawLogits[t, e] + b[e]
//   probs     = softmax(logits)
//   indices[t] = argmax_e probs[e]
//   weights[t] = probs[indices[t]]
//
// Inputs:
//   N, E       tokens on this GPU, number of experts
//   rawLogits  [N, E] fp32  router score of every token for every expert (no bias yet)
//   b          [E]    fp32  router bias
// Outputs:
//   indices    [N] int32  expert each token goes to (0..E-1)
//   weights    [N] fp32   that expert's softmax probability (scales the output in combine)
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

// Dispatch puts each token's row into its expert's block of slots, in two kernels:
//   1. kernelAssignSlots: one thread per token, claims the token's slot.
//   2. kernelCopyToSlots: one thread per value of each token, copies the values.
//
// Why two kernels: if one thread copied a whole token, the 32 threads of a warp
// would each read a different token's row, so every load touches 32 different
// memory chunks. With one thread per value, neighboring threads read
// neighboring values of the same token, so their loads are coalesced.
//
// Dispatch, step 1: claim each token's slot. One thread per token.
// Token t takes the next free position in its expert with atomicAdd, so
// positions are unique but in arbitrary order (not token order): with drops,
// which tokens are kept differs from the reference.
// Tokens with position >= cap are dropped. Empty slots are already -1.
//
// Inputs:
//   N, cap     tokens on this GPU, slots per expert
//   indices    [N]   int32  expert of each token (from kernelRouter)
// In/out:
//   cursor     [E]   int32  must be 0 on entry; after: # tokens routed to e
// Outputs:
//   tokenSlot  [N]          int32  slot each token goes to, -1 if dropped (read by step 2)
//   slotToken  [E * cap]    int32  token in each slot (slot = e * cap + pos), -1 if empty
__global__ void kernelAssignSlots(int N, int cap, const int32_t* indices, int32_t* cursor,
                                  int32_t* tokenSlot, int32_t* slotToken) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;

    int e = indices[t];
    int pos = atomicAdd(&cursor[e], 1);  // old value, so each token gets its own position
    if (pos >= cap) {                    // expert full: drop
        tokenSlot[t] = -1;
        return;
    }

    int slot = e * cap + pos;
    tokenSlot[t] = slot;
    slotToken[slot] = t;
}

// Dispatch, step 2: copy each token's values into its slot. One thread per
// value: blockIdx.y picks the token, and the threads of a block cover
// neighboring values (columns) of that token.
// Rows of empty slots are left as they are (not zeroed): combine skips them.
//
// Inputs:
//   D          d_model
//   tokenSlot  [N]          int32  slot of each token, -1 if dropped (from step 1)
//   x          [N, D]       fp16   token rows
// Outputs:
//   expertIn   [E * cap, D] fp16   token rows grouped by expert (dTokensByExpert)
__global__ void kernelCopyToSlots(int D, const int32_t* tokenSlot, const __half* x, __half* expertIn) {
    int t = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= D) return;

    int slot = tokenSlot[t];
    if (slot < 0) return;  // dropped
    expertIn[(size_t)slot * D + k] = x[(size_t)t * D + k];
}

// fp16 -> fp32 copy. One thread per element: out[i] = float(in[i]). Used once in
// setup() to give the fp32 router GEMM an fp32 copy of x.
//
// Inputs:
//   n    number of elements (N * D for x)
//   in   [n] fp16  values to convert (dX)
// Outputs:
//   out  [n] fp32  same values in fp32 (dXfloat)
__global__ void kernelHalfToFloat(size_t n, const __half* in, float* out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __half2float(in[i]);
}

// GELU activation between the two expert GEMMs. One thread per element:
// out[i] = GELU(in[i]), with PyTorch's equation
// 0.5f * h * (1.f + erff(h * 0.70710678f)), h = hidden layer value.
// Output is fp16 because it feeds the second (fp16) GEMM.
//
// Inputs:
//   n    number of elements (expert rows * d_ff)
//   in   [rows, d_ff] fp32  hidden layer, tokens * W1 (dHidden)
// Outputs:
//   out  [rows, d_ff] fp16  GELU(hidden), input to the W2 GEMM (dHiddenAct)
__global__ void kernelGelu(size_t n, const float* in, __half* out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float h = in[i];
    float g = 0.5f * h * (1.f + erff(h * 0.70710678f));
    out[i] = __float2half(g);
}

// Combine: puts each expert output row back at its token's position, scaled by
// the gate weight (line 47 equivalent from sequential_moe.py). One thread per
// (slot, column) element.
//
// Inputs:
//   numSlots, D  E * cap slots, d_model
//   slotToken    [E * cap]    int32  token in each slot, -1 if empty (from kernelAssignSlots)
//   weights      [N]          fp32   gate weight of each token (from kernelRouter)
//   expertOut    [E * cap, D] fp32   expert output rows in slot order
//                                    (dExpertOut, or dRecvResults under EP)
// Outputs:
//   y            [N, D]       fp32   layer output in token order. Must be zeroed
//                                    first: dropped tokens' rows are never written.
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

// updated: batched gemmRowMajor, one launch for C[i] = A[i] * B[i], for all i < batch.
// Every entry has the same dimensions M, N, K; only the pointers (locations in the overall weight array) differ.
static void gemmBatchedRowMajor(cublasHandle_t handle, int M, int N, int K, cudaDataType_t in,
                                const void* const* A, const void* const* B, void* const* C,
                                int batch) {
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     N, M, K, &alpha,
                                     B, in, N,
                                     A, in, K,
                                     &beta,
                                     C, CUDA_R_32F, N,
                                     batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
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
    cudaFree(dTokenSlot);
    cudaFree(dTokensByExpert);
    cudaFree(dRecvTokens);
    cudaFree(dExpertIn);
    cudaFree(dHidden);
    cudaFree(dHiddenAct);
    cudaFree(dExpertOut);
    cudaFree(dSendResults);
    cudaFree(dRecvResults);
    cudaFree(dY);
    cudaFree(dBatchPtrs);  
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
    CUDA_CHECK(cudaMalloc(&dTokenSlot, N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dTokensByExpert, slots * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dHidden, rows * F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dHiddenAct, rows * F * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dExpertOut, rows * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, N * D * sizeof(float)));
    if (expertParallel) {
        CUDA_CHECK(cudaMalloc(&dRecvTokens, rows * D * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dExpertIn, rows * D * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dSendResults, rows * D * sizeof(float)));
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

    // Pointers for the batched expert GEMMs, worked out once here since the
    // buffers never move.
    //
    // One GEMM per local expert. Each GEMM multiplies all of that expert's
    // token rows (cap from each of the P ranks, so M = P * cap rows) by the
    // expert's weights. Example, EP with P = 4 and cap = 10: expert 0's GEMM
    // takes 40 rows, 10 from each rank. Without EP, P = 1 and M = cap.
    //
    // This only works because each expert's M rows sit next to each other.
    // expertCompute() makes sure of that under EP (see the copy there).
    //
    // ptrs holds 6 lists, each with one pointer per expert:
    //   A1  the expert's token rows      B1  its W1      C1  where W1's output goes
    //   A2  GELU of that output          B2  its W2      C2  where W2's output goes
    numBatches = numLocalExperts;
    const size_t nb = numBatches, M = (size_t)numSrcBlocks * cfg.cap;
    const __half* in = asHalf(expertParallel ? dExpertIn : dTokensByExpert);
    std::vector<void*> ptrs(6 * nb);
    for (size_t el = 0; el < LE; el++) {
        const size_t row = el * M;  // expert el's rows start here
        ptrs[0 * nb + el] = (void*)(in + row * D);                    // A1: tokens
        ptrs[1 * nb + el] = (void*)(asHalf(dW1) + el * D * F);         // B1: W1[el]
        ptrs[2 * nb + el] = (void*)(dHidden + row * F);                // C1: hidden
        ptrs[3 * nb + el] = (void*)(asHalf(dHiddenAct) + row * F);     // A2: GELU(hidden)
        ptrs[4 * nb + el] = (void*)(asHalf(dW2) + el * F * D);         // B2: W2[el]
        ptrs[5 * nb + el] = (void*)(dExpertOut + row * D);             // C2: expert out
    }
    CUDA_CHECK(cudaMalloc(&dBatchPtrs, 6 * nb * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(dBatchPtrs, ptrs.data(), 6 * nb * sizeof(void*), cudaMemcpyHostToDevice));
}

void CudaMoE::forward() {
    route();
    orderTokensByExpert();
    expertCompute();
    combine();
    sync();
}

void CudaMoE::sync() {
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaMoE::route(int first, int count) {
    const int N = cfg.N, D = cfg.d_model, E = cfg.E;
    if (count < 0) count = N - first;
    if (count <= 0) return;

    // 1. Router: rawLogits[N, E] = x * Wg on cuBLAS, then top-1 expert and gate
    //    weight per token.
    gemmRowMajor(cublas, count, E, D, CUDA_R_32F, dXfloat + (size_t)first * D, dWg, dLogits + (size_t)first * E);
    kernelRouter<<<blocks(count), kBlock>>>(count, E, dLogits + (size_t)first * E, dB, dIndices + first, dWeights + first);
    CUDA_CHECK(cudaGetLastError());
}

void CudaMoE::orderTokensByExpert() {
    const int N = cfg.N, D = cfg.d_model, E = cfg.E, cap = cfg.cap;
    const size_t slots = numSlots;

    // 2. Dispatch into the [E, cap, D] buffer.
    //    Empty slots are marked -1 in slotToken. We don't zero their rows in
    //    dTokensByExpert: whatever is left there from the last pass never
    //    reaches the output, because combine skips slots marked -1 (and each
    //    GEMM row is computed on its own, so it can't affect other rows).
    CUDA_CHECK(cudaMemset(dSlotToken, 0xff, slots * sizeof(int32_t)));  // initialize slotToken with -1
    CUDA_CHECK(cudaMemset(dCursor, 0, E * sizeof(int32_t)));  // every forward() starts with empty experts
    kernelAssignSlots<<<blocks(N), kBlock>>>(N, cap, dIndices, dCursor, dTokenSlot, dSlotToken);
    CUDA_CHECK(cudaGetLastError());
    const dim3 copyGrid(blocks(D), N);  // y: one token per row of blocks, x: enough blocks to cover its D values
    kernelCopyToSlots<<<copyGrid, kBlock>>>(D, dTokenSlot, asHalf(dX), asHalf(dTokensByExpert));
    CUDA_CHECK(cudaGetLastError());
}

void CudaMoE::expertCompute() {
    const int D = cfg.d_model, F = cfg.d_ff;
    const size_t rows = numRecvSlots, P = numSrcBlocks, LE = numLocalExperts, cap = cfg.cap;
    const int M = (int)(P * cap);  // rows per expert: cap from each of the P ranks

    // EP: reorder the received tokens so each expert's rows are together.
    //
    // MPI delivers them grouped by sending rank:
    //   [rank 0: e0 e1 e2 ...][rank 1: e0 e1 e2 ...] ...
    // We want them grouped by expert, so each expert is one block for one GEMM:
    //   [e0: rank 0, rank 1, ...][e1: rank 0, rank 1, ...] ...
    //
    // Each piece (one rank's cap rows for one expert) is blk bytes. For each
    // rank s, one cudaMemcpy2D copies its LE pieces, which sit next to each
    // other in dRecvTokens, into slot s of each expert's block in dExpertIn
    // (pieces P * blk apart).
    if (expertParallel) {
        const size_t blk = cap * D * sizeof(uint16_t);
        for (size_t s = 0; s < P; s++)
            CUDA_CHECK(cudaMemcpy2DAsync(dExpertIn + s * cap * D, P * blk,       // to:   slot s, every P pieces
                                         dRecvTokens + s * LE * cap * D, blk,    // from: rank s's pieces, in a row
                                         blk, LE, cudaMemcpyDeviceToDevice));     // LE pieces of blk bytes
    }

    // 3. Expert FFNs: GELU(tokens * W1) * W2 for each expert, one GEMM per
    // expert for each of W1 and W2, all launched in one batched call.
    const size_t nb = numBatches;
    void* const* p = dBatchPtrs;
    gemmBatchedRowMajor(cublas, M, F, D, CUDA_R_16F, p + 0 * nb, p + 1 * nb, p + 2 * nb, numBatches);
    kernelGelu<<<blocks(rows * F), kBlock>>>(rows * F, dHidden, asHalf(dHiddenAct));
    CUDA_CHECK(cudaGetLastError());
    gemmBatchedRowMajor(cublas, M, D, F, CUDA_R_16F, p + 3 * nb, p + 4 * nb, p + 5 * nb, numBatches);

    // EP: undo the reorder for the results. The results go back to the rank
    // that sent each token, so MPI needs them grouped by rank again. Same copy
    // as above with "to" and "from" swapped (and fp32 instead of fp16).
    if (expertParallel) {
        const size_t blk = cap * D * sizeof(float);
        for (size_t s = 0; s < P; s++)
            CUDA_CHECK(cudaMemcpy2DAsync(dSendResults + s * LE * cap * D, blk,  // to:   rank s's pieces, in a row
                                         dExpertOut + s * cap * D, P * blk,     // from: slot s, every P pieces
                                         blk, LE, cudaMemcpyDeviceToDevice));
    }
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
    CUDA_CHECK(cudaMemcpy(y, dSendResults, numRecvSlots * cfg.d_model * sizeof(float),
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

void CudaMoE::setRouting(int32_t* indices, float* weights) {
    CUDA_CHECK(cudaMemcpy(dIndices, indices, cfg.N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWeights, weights, cfg.N * sizeof(float), cudaMemcpyHostToDevice));
}

void CudaMoE::getOutput(float* y) {
    CUDA_CHECK(cudaMemcpy(y, dY, (size_t)cfg.N * cfg.d_model * sizeof(float),
                          cudaMemcpyDeviceToHost));
}
