#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Sizes of one MoE layer, read from <dir>/config.txt.
struct MoEConfig {
    int N = 0;         // tokens in the batch
    int d_model = 0;   // token embedding size
    int d_ff = 0;      // hidden size of each expert
    int E = 0;         // number of experts
    int cap = 0;       // max tokens per expert, ceil(C * N / E)
    float C = 0.f;     // capacity factor
};

// Everything sequential_moe.py writes. FP16 tensors are kept as raw 16-bit
// patterns (uint16_t) so host code needs no CUDA headers; the GPU side
// reinterprets them as __half.
struct MoEData {
    MoEConfig cfg;

    // Inputs
    std::vector<uint16_t> x;        // [N, d_model]        fp16
    std::vector<float>    Wg;       // [d_model, E]        fp32
    std::vector<float>    b;        // [E]                 fp32
    std::vector<uint16_t> W1;       // [E, d_model, d_ff]  fp16
    std::vector<uint16_t> W2;       // [E, d_ff, d_model]  fp16

    // Expected results from the reference
    std::vector<int32_t>  indices;  // [N]           chosen expert per token
    std::vector<float>    weights;  // [N]           gate weight of that expert
    std::vector<float>    y;        // [N, d_model]  layer output
};

// Loads <dir>/config.txt and every .bin file. Exits with a message on any
// error, including a file whose size does not match config.txt.
MoEData loadMoEData(const std::string& dir);
