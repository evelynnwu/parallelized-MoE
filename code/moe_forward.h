#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

// MoE configuration
struct MoEConfig {
    int hidden;      // model hidden size
    int ffn;         // expert FFN width
    int num_experts; // total number of experts
    int top_k;       // number of selected experts per token
    int capacity;    // cap on number of tokens each expert can handle
};

struct MoEContext {
    cudaStream_t stream;
    cublasHandle_t cublas;
};