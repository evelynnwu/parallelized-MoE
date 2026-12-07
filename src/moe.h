#pragma once

#include <cstdint>

#include "dataio.h"

struct cublasContext;  // cublasHandle_t is cublasContext*; avoids including cuBLAS here

// Single-GPU MoE forward pass. Like asst2's CudaRenderer, this header has no
// CUDA types, so main.cpp builds with a plain host (or MPI) compiler.
class CudaMoE {
public:
    CudaMoE();
    ~CudaMoE();

    // cudaMalloc every buffer and copy inputs and weights to the GPU.
    // ep_ranks = 0: this GPU runs all E experts on its own tokens (single, DP).
    // ep_ranks = P: expert parallel. This GPU stores only experts
    // [first_expert, first_expert + num_experts), and cap is sized for the
    // largest token slice, ceil(N / P), so every rank agrees on it.
    void setup(const MoEData& data, int this_gpu_first_token, int this_gpu_num_tokens, int this_gpu_rank,
               int this_gpu_first_expert = 0, int this_gpu_num_experts = 0, int ep_ranks = 0,
               int this_gpu_slice_start = 0, int this_gpu_within_slice_count = 0);

    // router -> dispatch -> expert FFNs -> combine. Returns once the GPU is done.
    // Single GPU, DP, and TP only. EP calls the stages itself with MPI in between.
    void forward();
    
    // wait for all of the GPU work to finish
    void sync();

    // The stages of forward().
    void route(int first = 0, int count = -1);                // dIndices, dWeights
    void orderTokensByExpert();  // dTokensByExpert, dSlotToken
    void expertCompute();        // dTokensByExpert -> dExpertOut (EP: dRecvTokens -> dSendResults)
    void combine();              // dExpertOut (or dRecvResults under EP) -> dY

    // EP exchange through the host (works with MPI that is not CUDA-aware).
    // Send side is [E * cap, d_model] in slot order, so the rows for rank j are
    // one contiguous block. Receive side is [P][local experts][cap, d_model].
    void getSendTokens(uint16_t* x);        // dTokensByExpert -> host, sendSlots() rows
    void setRecvTokens(const uint16_t* x);  // host -> dRecvTokens,  recvSlots() rows
    void getSendResults(float* y);          // dSendResults -> host, recvSlots() rows
    void setRecvResults(const float* y);    // host -> dRecvResults, sendSlots() rows
    int cap() const { return cfg.cap; }
    size_t sendSlots() const { return numSlots; }
    size_t recvSlots() const { return numRecvSlots; }

    // EP exchange straight from GPU memory (CUDA-aware MPI, e.g. Delta).
    void* sendTokensBuf()  { return dTokensByExpert; }  // my tokens, out to expert ranks
    void* recvTokensBuf()  { return dRecvTokens; }   // tokens for my experts
    void* sendResultsBuf() { return dSendResults; }  // my experts' results, back to token ranks
    void* recvResultsBuf() { return dRecvResults; }  // results for my tokens
    void* outputBuf()      { return dY; } // does the all-reduce for dY in place
    void* indicesBuf()     { return dIndices; }
    void* weightsBuf()     { return dWeights; }

    // Copy results back for checking. indices/weights are [N], y is [N, d_model].
    void getRouting(int32_t* indices, float* weights);
    void setRouting(int32_t* indices, float* weights);
    void getOutput(float* y);

private:
    MoEConfig cfg;
    cublasContext* cublas = nullptr;

    // Which experts this GPU runs, and how its expert buffers are laid out:
    // numSrcBlocks blocks (1, or P under EP) of numLocalExperts * cap rows each.
    bool   expertParallel = false;
    int    firstExpert = 0;
    int    numLocalExperts = 0;
    int    numSrcBlocks = 1;
    size_t numSlots = 0;             // E * cap: dispatch layout, every expert
    size_t numRecvSlots = 0;         // numSrcBlocks * numLocalExperts * cap: expert FFN rows

    // Inputs and weights. FP16 buffers are __half on the device; uint16_t here
    // only so this header stays CUDA-free.
    uint16_t* dX = nullptr;          // [N, d_model]        fp16
    float*    dWg = nullptr;         // [d_model, E]        fp32
    float*    dB = nullptr;          // [E]                 fp32
    uint16_t* dW1 = nullptr;         // [local experts, d_model, d_ff]  fp16
    uint16_t* dW2 = nullptr;         // [local experts, d_ff, d_model]  fp16

    // Router
    float*   dXfloat = nullptr;      // [N, d_model]  fp32 copy of x, input to the router SGEMM
    float*   dLogits = nullptr;      // [N, E]        x * Wg (no bias)
    int32_t* dIndices = nullptr;     // [N]  chosen expert
    float*   dWeights = nullptr;     // [N]  gate weight

    // Dispatch, fixed-capacity layout: slot = e * cap + (position within expert e)
    int32_t*  dCursor = nullptr;     // [E]                 next free position per expert; after dispatch, tokens routed to e
    int32_t*  dSlotToken = nullptr;  // [E * cap]           token in each slot, -1 if empty
    int32_t*  dTokenSlot = nullptr;  // [N]                 slot of each token, -1 if dropped (slotToken's reverse)
    uint16_t* dTokensByExpert = nullptr;  // [E * cap, d_model]  fp16, empty slots' rows hold leftovers (never read)

    // Expert FFNs, numRecvSlots rows (= E * cap without EP)
    // Two row orders show up here:
    //   by rank   [P][LE][cap]  what MPI sends and receives
    //   by expert [LE][P][cap]  what the GEMMs need (each expert's rows together)
    // Under EP, expertCompute() copies between the two.
    uint16_t* dRecvTokens = nullptr;   // [recv slots, d_model]  fp16, EP only: tokens other ranks sent here, by rank
    uint16_t* dExpertIn = nullptr;     // [recv slots, d_model]  fp16, EP only: dRecvTokens reordered by expert
    float*    dHidden = nullptr;       // [recv slots, d_ff]     x * W1, fp32
    uint16_t* dHiddenAct = nullptr;    // [recv slots, d_ff]     GELU(hidden), fp16 input to W2
    float*    dExpertOut = nullptr;    // [recv slots, d_model]  fp32, by expert
    float*    dSendResults = nullptr;  // [recv slots, d_model]  fp32, EP only: dExpertOut reordered by rank, to send back
    float*    dRecvResults = nullptr;  // [E * cap, d_model]     fp32, EP only: my tokens' rows, sent back

    // Batched expert GEMMs: one GEMM per local expert (numBatches =
    // numLocalExperts). dBatchPtrs is a GPU array of 6 * numBatches pointers
    // (A1 | B1 | C1 | A2 | B2 | C2), built once in setup().
    int    numBatches = 0;
    void** dBatchPtrs = nullptr;

    float* dY = nullptr;             // [N, d_model]        fp32
};
