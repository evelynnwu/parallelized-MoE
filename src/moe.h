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
    void setup(const MoEData& data, int this_gpu_first_token, int this_gpu_num_tokens, int this_gpu_rank);

    // router -> dispatch -> expert FFNs -> combine. Returns once the GPU is done.
    void forward();

    // Copy results back for checking. indices/weights are [N], y is [N, d_model].
    void getRouting(int32_t* indices, float* weights);
    void getOutput(float* y);

private:
    MoEConfig cfg;
    cublasContext* cublas = nullptr;

    // Inputs and weights. FP16 buffers are __half on the device; uint16_t here
    // only so this header stays CUDA-free.
    uint16_t* dX = nullptr;          // [N, d_model]        fp16
    float*    dWg = nullptr;         // [d_model, E]        fp32
    float*    dB = nullptr;          // [E]                 fp32
    uint16_t* dW1 = nullptr;         // [E, d_model, d_ff]  fp16
    uint16_t* dW2 = nullptr;         // [E, d_ff, d_model]  fp16

    // Router
    float*   dXfloat = nullptr;      // [N, d_model]  fp32 copy of x, input to the router SGEMM
    float*   dLogits = nullptr;      // [N, E]        x * Wg (no bias)
    int32_t* dIndices = nullptr;     // [N]  chosen expert
    float*   dWeights = nullptr;     // [N]  gate weight

    // Dispatch, fixed-capacity layout: slot = e * cap + (position within expert e)
    int32_t*  dCursor = nullptr;     // [E]                 next free position per expert; after dispatch, tokens routed to e
    int32_t*  dSlotToken = nullptr;  // [E * cap]           token in each slot, -1 if empty
    uint16_t* dExpertIn = nullptr;   // [E * cap, d_model]  fp16, zero rows for empty slots

    // Expert FFNs
    float*    dHidden = nullptr;     // [E * cap, d_ff]     x * W1, fp32
    uint16_t* dHiddenAct = nullptr;  // [E * cap, d_ff]     GELU(hidden), fp16 input to W2
    float*    dExpertOut = nullptr;  // [E * cap, d_model]  fp32

    float* dY = nullptr;             // [N, d_model]        fp32
};
