/*
this moe_forward.cu file defines the individual kernels and stage functions that 
are required in order to implement the forward pass for an MoE model. It uses thrust,
cuBLAS, and CUB to simplify the implementation (otherwise we would have to re-write
a lot of kernels from scratch, and likely in a suboptimal way)
*/

#include <climits>
#include <cstdio>

const int threads_per_block = 256;
const int max_experts = 128;

// inline helper functions
inline int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

inline int ceil_log2(int x) {
    return (x <= 1) ? 0 : std::bit_width((unsigned int)x - 1);
}

// helper function to convert thrust device pointers to raw device pointer
auto to_raw_ptr(auto& input_vector) {
    return thrust::raw_pointer_cast(input_vector.data());
} 

/*
We use cuBLAS to speed up the basic linear alegbra operations (most notably
GEMM). However, it performs the operation in a column-major fashion while
we want the operation to occur in a row-major fashion. To fix this, we wrote
this wrapper that passes in B first, then pass in A, then swap M and N, and
finally, give each row width as its leading dimension.
*/
cublasStatus_t gemm_rowmajor(cublasHandle_t handle, cublasOperation_t transA, cublasOperation_t transB,
                   int m,  // rows of A & C
                   int n, // columns of B & C
                   int k,  // columns of A & rows of B
                   const void* alpha,
                   const void* A, cudaDataType_t Atype, int lda, // lda = cols of A in mem
                   const void* B, cudaDataType_t Btype, int ldb, // ldb = cols of B in mem
                   const void* beta,
                   void* C, cudaDataType_t Ctype, int ldc,       // ldc = cols of C in mem
                   cublasComputeType_t computeType,
                   cublasGemmAlgo_t algo)
{
    return cublasGemmEx(
        handle,
        transB, // B becomes first operand
        transA, // A becomes second operand
        n,      // # rows of C^T
        m,      // # cols of C^T
        k,      // remains unchanged
        alpha,
        B, Btype, ldb,
        A, Atype, lda,
        beta, C, Ctype, ldc,
        computeType,
        algo
    );
}

/**************************************************************/
// Struct defining model weights. This gets stored in GPU global memory
/**************************************************************/
struct ModelWeights {
    thrust::device_vector<__half> router_weights;

    // this vector is for if we want to manually route tokens to some experts more often
    thrust::device_vector<float> router_bias;  

    // The gate, up, and down weights are just the weights of the expert FFNs. 
    // The gate and up projections expand the token representation into a
    // higher dim space, and run in parallel. Specifically, the up projection
    // extracts candidate features, while the gate projection decides which features
    // should pass through. The down projection finally compresses the result back 
    // to the model's standard hidden size.
    thrust::device_vector<__half> down_weights;

    // these variables define the [start, end) of which experts are stored on the current GPU
    int this_gpu_first_expert; // marks the first expert stored on this GPU
    int this_gpu_last_expert;  // marks the last expert (non-inclusive bound) stored on this GPU
};

struct Workspace {
    int max_tokens; // this is the largest batch we can handle
    
    // The largest number of dispatched rows we can handle. A dispatched
    // row is just a copy of the token's hidden state that is ready for 
    // the expert it was routed to to process it.
    int max_rows;  

    // Elements relating to routing
    thrust::device_vector<float> router_raw_output; // raw output of router
    thrust::device_vector<int> topk_indices; // the indices selected for this token
    thrust::device_vector<float> topk_weights; // weights of the top k selected expert FFNs

    // sort the (token, routed expert) pairs by expert using the CUB library
    // then have a histogram to keep track of how many tokens get routed to each 
    // of the selected top-k experts
    // This is needed because each token is sent through the top-k expert, not just one
    thrust::device_vector<int> assign_ids; // tagging each (token, routed expert) pair
    thrust::device_vector<int> topk_experts_sorted; // selected experts sorted in order
    thrust::device_vector<int> sorted_assign; // output of the CUB sort
    thrust::device_vector<int> expert_histogram; // shows how many pairs were routed to each expert
    thrust::device_vector<unsigned char> cub_temp_buffer; // the CUB operations need a temp buffer

    thrust::device_vector<int> token_to_row; // maps each (token, routed expert) pair to row in tokens_by_expert;
    thrust::device_vector<int> row_to_token; // does the reverse mapping
    
    // host-side vectors (stored in CPU memory)
    std::vector<int> host_expert_histogram; // CPU memory copy of the expert histogram
    std::vector<int> host_sorted_offsets; // this is where each expert's group starts in the sorted arrays
    std::vector<int> host_kept_counts; // pairs that we keep per expert after checking for token drops
    std::vector<int> host_kept_offsets; // offsets that we keep after checking for token drops

    // Expert FFN inputs and outputs
    thrust::device_vector<__half> tokens_by_expert; 
    thrust::device_vector<__half> ffn_hidden;
    thrust::device_vector<__half> down_output; 
};

struct ExpertTable {
    int sorted_offset[max_experts]; // keeps track of the starting location for each expert's group in the sorted arrays
    int kept_offset[max_experts]; // keeps track of each expert's rows start in tokens_by_expert
    int base[max_experts]; // in EP, this keeps track of how many (token, routed expert) pairs come
                           // from GPUs of a lower rank
};


/**************************************************************/
// Kernels begin here
/**************************************************************/

/*
Kernel 1: Router logic
*/
__global__ void router_topk_kernel(const float* router_raw_output,
                                   const float* router_bias,
                                   int num_tokens, int num_experts, int top_k,
                                   int* topk_indices,
                                   float* topk_weights)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x; // each thread has a token that it works on
    if (index >= num_tokens) return;

    // pointer to start of current token's logits
    const float* logits = router_raw_output + index * num_experts; 

    // local buffer to store the biased logits
    float scores[max_experts];

    // add the bias defined in the router bias vector
    float max_val = -INFINITY;
    for (int i = 0; i < num_experts; i++) { // iterating through logits for each exper for this token
        float val = logits[i];
        if (router_bias != nullptr) val += router_bias[i];

        scores[i] = val;
        if (val > max_val) {
            max_val = val;
        }
    }

    // compute the softmax to get a distribution across all experts
    // where the probabilities sum up to 1
    float sum = 0.0f;
    for (int i = 0; i < num_experts; i++) {
        scores[i] = expf(scores[i] - max_val);
        sum += scores[i];
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < num_experts; i++) {
        scores[i] = scores[i] * inv_sum;
    }

    // select the topk experts
    int out_offset = index * top_k;

    for (int k = 0; k < top_k; k++) {
        float best_score = -1.0f;
        int best_idx = -1;

        for (int i = 0; i < num_experts; i++) {
            if (scores[i] > best_score) {
                best_score = scores[i];
                best_idx = i;
            }
        }

        topk_indices[out_offset + k] = best_idx;
        topk_weights[out_offset + k] = best_score;
        
        // mask out the selected expert so you don't get it twice
        scores[best_idx] = -1.0f;
    }
}

/*
Kernel 2: write rows kernel
*/
__global__ void write_rows_kernel(const int* topk_experts_sorted,
                                  const int* sorted_assign,
                                  int num_assign, int top_k, int capacity,
                                  ExpertTable table,
                                  int* token_to_row,
                                  int* row_to_token)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_assign) return; // num_assign = num_tokens * top_k, since we need to keep track of all (token, routed expert) pairs

    int expert = topk_experts_sorted[index];
    int token_expert_pair = sorted_assign[index]; // sorted assign has the (token, routed expert) pairs sorted by routed expert first, then by token
    int token = token_expert_pair / top_k; // extracts the individual token

    int rank_within_expert = index - table.sorted_offset[expert];

    if (table.base[expert] + rank_within_expert >= capacity) {
        token_to_row[token_expert_pair] = -1;
    }
    else {
        int row = table.kept_offset[expert] + rank_within_expert;
        token_to_row[token_expert_pair] = row;
        row_to_token[row] = token;
    }
}

/*
Kernel 3: dispatch gather kernel 
This basically uses the row_to_token mapping vector to map each token
to the correct section of the tokens_by_expert buffer, which partitions
the tokens by which expert they have been routed to.
*/
__global__ void dispatch_gather_kernel(const __half* x,
                                       const int* row_to_token,
                                       int num_kept, int hidden,
                                       __half* tokens_by_expert)
{
    int row = blockIdx.x;
    if (row >= num_kept) return;

    int source_token = row_to_token[row]; // we get the token from the row_to_token mapping
    int source_start = hidden * source_token; // where we need to start in the source array

    int expert_start = hidden * row;
    
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        tokens_by_expert[expert_start + col] = x[source_start + col];
    }
}

/*
Kernel 4: GELU
This is basically the activation function that we are applying.
It applies the GELU operation for each datapoint.
*/
__global__ void gelu_kernel(__half* data, int count)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    const float one_by_sqrt2 = 0.7071067811865475f;

    if (index < count) {
        float elem = __half2float(data[index]);
        float elem_post_gelu = 0.5f * elem * (1.0f + erff(elem * one_by_sqrt2));
        data[index] = __float2half(elem_post_gelu);
    }
}


/*
Kernel 5: combine kernel
This kernel constructs the final output of the expert FFN (basically
it takes each token's weighted sum of its expert outputs)
*/
__global__ void combine_kernel(const __half* down_output, 
                               const int* token_to_row,
                               const float* topk_weights,
                               int num_tokens, int top_k, int hidden,
                               __half* ffn_output)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.x;
    
    long token_start = token * top_k; // starting position in the down_output and token_to_row vectors
    long output_start = token * hidden; // starting position of this token's output in ffn_output

    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float sum = 0;
        for (int i = 0; i < top_k; i++) {
            int row = token_to_row[token_start + i];
            if (token_to_row[token_start + i] == -1) continue;

            sum += topk_weights[token_start + i] * __half2float(down_output[row * hidden + col]); // multiplying each ffn output with corresponding weight
        }

        ffn_output[output_start + col] = __float2half(sum);
    }
}

