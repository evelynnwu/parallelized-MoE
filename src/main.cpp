// Loads a data directory written by sequential_moe.py, runs the GPU forward
// pass, and checks routing and output against the reference.
//
//   ./bin/moe -m [s|d|e|t] [-H] <data_dir>    (-H: EP through host memory, for GHC)
//
// EP buffer pipeline (GPU buffers in CudaMoE; MPI calls here):
//
//   dX --route + orderTokensByExpert--> dTokensByExpert   my tokens, [E][cap]
//      --MPI_Alltoallv (tokens)-------> dRecvTokens       tokens for my experts, [P][LE][cap]
//      --expertCompute----------------> dExpertOut        same layout as dRecvTokens
//      --MPI_Alltoallv (results)------> dRecvResults      results for my tokens, [E][cap]
//      --combine----------------------> dY                [N, d_model], token order
//
// Single GPU and DP skip both exchanges: expertCompute reads dTokensByExpert
// and combine reads dExpertOut. With -H, each exchange copies through the host
// vectors send_tokens/recv_tokens and send_results/recv_results.

#include<algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include <unistd.h>
#include <iostream>
#include <cstdlib>
#include <mpi.h>

#include "dataio.h"
#include "moe.h"

struct Results {
    std::vector<int32_t> indices;
    std::vector<float> weights;
    std::vector<float> y;
    double forward_time;
};

static bool results_checker_helper(const Results& moe_results, const MoEData& data) {
    const MoEConfig& c = data.cfg;

    // 1. Routing. Check this first: if a token goes to the wrong expert, its
    //    output row cannot match.
    int routeMismatch = 0;
    double maxWeightErr = 0;
    for (int t = 0; t < c.N; t++) {
        if (moe_results.indices[t] != data.indices[t]) routeMismatch++;
        else maxWeightErr = std::fmax(maxWeightErr, std::fabs(moe_results.weights[t] - data.weights[t]));
    }
    printf("routing: %d/%d tokens routed differently, max gate weight err %.2e\n", routeMismatch,
           c.N, maxWeightErr);

    // 2. Output. Tolerance is loose because the expert GEMMs run in fp16 with
    //    fp32 accumulation and the reference is fp32.
    int bad = 0;
    double maxErr = 0;
    for (size_t i = 0; i < moe_results.y.size(); i++) {
        double ref = data.y[i], err = std::fabs(moe_results.y[i] - ref);
        maxErr = std::fmax(maxErr, err);
        if (err > 1e-2 + 1e-2 * std::fabs(ref)) bad++;
    }
    printf("output: max abs err %.2e, %d/%zu entries outside tolerance\n", maxErr, bad, moe_results.y.size());

    bool ok = routeMismatch == 0 && bad == 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Gathers a stage time (seconds over iters) to rank 0, prints ms per forward per rank.
static void print_per_rank(const char* name, double t, int iters, int rank, int size) {
    const double ms = t * 1e3 / iters;
    std::vector<double> all(size);
    MPI_Gather(&ms, 1, MPI_DOUBLE, all.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("%-9s (ms):", name);
        for (int r = 0; r < size; r++) printf(" r%d=%.3f", r, all[r]);
        printf("\n");
    }
}

static Results tensor_execution_mode_helper(const MoEData& data, int rank, int size, bool usingGHC) {
    const MoEConfig& c = data.cfg;
    const int N = c.N, D = c.d_model, F = c.d_ff;

    // Step 1: get the node-local rank
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &node_comm);
    int local_rank;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);

    // Step 2: slice up the W1 and W2 matrices for each expert into n parts,
    // where n is the number of GPUs. Note that W1 has dim [d_model, d_ff] and
    // W2 has dim [d_ff, d_model]. We split W1 by cols and W2 by rows.
    if (F < size) {
        if (rank == 0) fprintf(stderr, "The hidden dimesion is smaller than the number of GPUs!\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int ff_base = F / size;
    int ff_rem = F % size;
    int ff_count = ff_base + ((rank < ff_rem) ? 1 : 0);
    int ff_first = rank * ff_base + std::min(rank, ff_rem);

    // Step 3: setting up on this rank's GPU
    CudaMoE moe;
    moe.setup(data, 0, N, local_rank, 0, 0, 0, ff_first, ff_count);
    if (rank == 0) {
        printf("TP: %d ranks, d_ff=%d split into %d-%d rows/cols per rank\n", 
                size, F, ff_base, ff_base + ((ff_rem > 0) ? 1 : 0));
    }

    std::vector<int> receive_counts(size), y_displs(size);
    std::vector<int> route_counts(size), route_displs(size);
    int token_base = N / size;
    int token_rem = N % size;
    int token_offset = 0;
    for (int r = 0; r < size; r++) {
        int tokens = token_base + ((r < token_rem) ? 1 : 0);
        route_counts[r] = tokens;
        route_displs[r] = token_offset;
        receive_counts[r] = tokens * D;
        y_displs[r] = token_offset * D;
        token_offset += tokens;
    }
    int my_y_count = receive_counts[rank];

    // -H: for GHC multi-node runs, reduce-scatter through host memory
    // otherwise MPI computes dY sum on the GPU
    int y_count = N * D;
    std::vector<float> y_host;
    if (usingGHC) y_host.resize((size_t)y_count);

    std::vector<int32_t> idx_host;
    std::vector<float> w_host;
    if (usingGHC) {
        idx_host.resize(N);
        w_host.resize(N);
    }

    // timing variables
    double t_compute = 0.0, t_reduce_scatter = 0, t_route = 0.0, t_allgather = 0.0;

    auto forward_tp = [&]() {
        double t0 = MPI_Wtime();
        moe.route(route_displs[rank], route_counts[rank]);
        moe.sync();
        t_route += MPI_Wtime() - t0;

        // share the routing info so all ranks have it instead of recomputing
        t0 = MPI_Wtime();
        if (usingGHC) {
            moe.getRouting(idx_host.data(), w_host.data());
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, idx_host.data(),
                           route_counts.data(), route_displs.data(), MPI_INT32_T, MPI_COMM_WORLD);
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, w_host.data(),
                           route_counts.data(), route_displs.data(), MPI_FLOAT, MPI_COMM_WORLD);
            moe.setRouting(idx_host.data(), w_host.data());
        }
        else {
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, moe.indicesBuf(),
                           route_counts.data(), route_displs.data(), MPI_INT32_T, MPI_COMM_WORLD);
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, moe.weightsBuf(),
                           route_counts.data(), route_displs.data(), MPI_FLOAT, MPI_COMM_WORLD);
        }
        t_allgather += MPI_Wtime() - t0;

        // everything that's done after routing, on all N tokens
        t0 = MPI_Wtime();
        moe.orderTokensByExpert();
        moe.expertCompute();
        moe.combine();
        moe.sync();
        t_compute += MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        if (usingGHC) {
            moe.getOutput(y_host.data());
            MPI_Reduce_scatter(MPI_IN_PLACE, y_host.data(), receive_counts.data(), MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        }
        else {
            MPI_Reduce_scatter(MPI_IN_PLACE, moe.outputBuf(), receive_counts.data(), MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        }
        t_reduce_scatter += MPI_Wtime() - t0;
    };
    
    forward_tp();
    t_compute = 0;
    t_reduce_scatter = 0;
    t_allgather = 0;
    t_route = 0;

    // Step 4: Timing across multiple iterations
    const int iters = 10;
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) forward_tp();
    double my_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    my_ms = my_ms / iters;

    double max_ms = 0;
    double min_ms = 0;
    MPI_Reduce(&my_ms, &max_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_ms, &min_ms, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("forward pass: %.3f ms slowest rank, %.3f ms fastest rank\n", max_ms, min_ms);

    print_per_rank("compute", t_compute, iters, rank, size);
    print_per_rank("reduce_scatter", t_reduce_scatter, iters, rank, size);
    print_per_rank("route", t_route, iters, rank, size);
    print_per_rank("allgather", t_allgather, iters, rank, size);

    std::vector<float> local_buf;
    float* my_slice = y_host.data();
    if (!usingGHC) {
        local_buf.resize((size_t)y_count);
        moe.getOutput(local_buf.data());
        my_slice = local_buf.data();
    }

    Results moe_results;
    if (rank == 0) {
        moe_results.indices.resize(N);
        moe_results.weights.resize(N);
        moe_results.y.resize((size_t)y_count);
        moe.getRouting(moe_results.indices.data(), moe_results.weights.data());
    }
    MPI_Gatherv(my_slice, my_y_count, MPI_FLOAT, moe_results.y.data(),
                receive_counts.data(), y_displs.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);

    moe_results.forward_time = max_ms;
    return moe_results;
}

static Results expert_execution_mode_helper(const MoEData& data, int rank, int size, bool usingGHC) {
    const MoEConfig& c = data.cfg;
    const int N = c.N, D = c.d_model, E = c.E;
    
    // Step 1: get the node-local rank
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &node_comm);
    int local_rank;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);

    // Step 2: split up the tokens in order, first chunk goes to first gpu, etc.
    if (N < size) {
        if (rank == 0) fprintf(stderr, "There are fewer input tokens than GPUs!\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (E < size) {
        if (rank == 0) fprintf(stderr, "There are fewer experts than GPUs!\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    std::vector<int> counts(size), displs(size), y_counts(size), y_displs(size);
    const int base = N / size;
    const int rem = N % size;
    // Split experts evenly among GPUs
    std::vector<int> expertCounts(size), expertDispls(size);
    const int expertsPerRank = E / size;
    const int remExperts = E % size;
    int offset = 0;
    int expertOffset = 0;
    for (int r = 0; r < size; r++) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = offset;
        y_counts[r] = counts[r] * D;
        y_displs[r] = displs[r] * D;
        expertCounts[r] = expertsPerRank + (r < remExperts ? 1 : 0);
        expertDispls[r] = expertOffset;
        offset += counts[r];
        expertOffset += expertCounts[r];
    }
    const int my_first = displs[rank];
    const int my_count = counts[rank];
    const int first_expert = expertDispls[rank];
    const int count_expert = expertCounts[rank];

    // Step 3: setting up on this rank's GPU, slice of inputs, and slice of experts
    CudaMoE moe;
    moe.setup(data, my_first, my_count, local_rank, first_expert, count_expert, size);
    const int cap = moe.cap();
    if (rank == 0) printf("EP: %d ranks, cap=%d per expert per sending rank, %s\n", size, cap,
                          usingGHC ? "host staging" : "GPU buffers");

    std::vector<int> send_counts(size), send_displs(size), recv_counts(size), recv_displs(size);
    for (int r = 0; r < size; r++) {
        send_counts[r] = expertCounts[r] * cap * D; // how many elements (tokens * D) we are sending to rank r
        send_displs[r] = expertDispls[r] * cap * D;
        recv_counts[r] = count_expert * cap * D;
        recv_displs[r] = r * count_expert * cap * D;
    }

    // -H: stage through host memory, for MPI that isn't CUDA-aware (GHC).
    // Otherwise MPI reads and writes the GPU buffers directly.
    std::vector<uint16_t> send_tokens, recv_tokens;
    std::vector<float> send_results, recv_results;
    if (usingGHC) {
        send_tokens.resize(moe.sendSlots() * D);
        recv_tokens.resize(moe.recvSlots() * D);
        send_results.resize(moe.recvSlots() * D);
        recv_results.resize(moe.sendSlots() * D);
    }
    void* tokens_send = usingGHC ? (void*)send_tokens.data()  : moe.sendTokensBuf();
    void* tokens_recv = usingGHC ? (void*)recv_tokens.data()  : moe.recvTokensBuf();
    void* results_send = usingGHC ? (void*)send_results.data() : moe.sendResultsBuf();
    void* results_recv = usingGHC ? (void*)recv_results.data() : moe.recvResultsBuf();

    // Per-stage seconds, summed over timed iterations. Each stage ends with a
    // sync or blocking call, so CPU timers cover the GPU work.
    double t_dispatch = 0, t_comm_out = 0, t_experts = 0, t_comm_back = 0, t_combine = 0;

    auto forward_ep = [&]() {
        double t0 = MPI_Wtime();
        moe.route();
        moe.orderTokensByExpert();
        moe.sync();
        t_dispatch += MPI_Wtime() - t0;

        // tokens out to the ranks that own their experts
        t0 = MPI_Wtime();
        if (usingGHC) moe.getSendTokens(send_tokens.data());
        MPI_Alltoallv(tokens_send, send_counts.data(), send_displs.data(), MPI_UINT16_T,
                      tokens_recv, recv_counts.data(), recv_displs.data(), MPI_UINT16_T,
                      MPI_COMM_WORLD);
        if (usingGHC) moe.setRecvTokens(recv_tokens.data());
        t_comm_out += MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        moe.expertCompute();
        moe.sync();
        t_experts += MPI_Wtime() - t0;

        // results back to the ranks that own the tokens, landing in the original slots
        t0 = MPI_Wtime();
        if (usingGHC) moe.getSendResults(send_results.data());
        MPI_Alltoallv(results_send, recv_counts.data(), recv_displs.data(), MPI_FLOAT,
                      results_recv, send_counts.data(), send_displs.data(), MPI_FLOAT,
                      MPI_COMM_WORLD);
        if (usingGHC) moe.setRecvResults(recv_results.data());
        t_comm_back += MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        moe.combine();
        moe.sync();
        t_combine += MPI_Wtime() - t0;
    };
    forward_ep();  // warmup
    t_dispatch = t_comm_out = t_experts = t_comm_back = t_combine = 0;  // drop warmup

    // Step 4: Timing across multiple iterations
    const int iters = 10;
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) forward_ep();
    double my_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    my_ms = my_ms / iters;

    double max_ms = 0;
    double min_ms = 0;
    MPI_Reduce(&my_ms, &max_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_ms, &min_ms, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("forward pass: %.3f ms slowest rank, %.3f ms fastest rank\n", max_ms, min_ms);

    // Per rank, ms per forward. comm includes waiting for the slowest rank.
    print_per_rank("dispatch",  t_dispatch,  iters, rank, size);
    print_per_rank("comm_out",  t_comm_out,  iters, rank, size);
    print_per_rank("experts",   t_experts,   iters, rank, size);
    print_per_rank("comm_back", t_comm_back, iters, rank, size);
    print_per_rank("combine",   t_combine,   iters, rank, size);

    // Step 5: Results for this rank
    std::vector<int32_t> local_indices(my_count);
    std::vector<float> local_weights(my_count);
    std::vector<float> local_y((size_t)my_count * D);
    moe.getRouting(local_indices.data(), local_weights.data());
    moe.getOutput(local_y.data());

    // Step 6: Perform the gather and accumulate results from each rank into rank 0
    Results moe_results;
    if (rank == 0) {
        moe_results.indices.resize(N);
        moe_results.weights.resize(N);
        moe_results.y.resize((size_t)N * D);
    }
    MPI_Gatherv(local_indices.data(), my_count, MPI_INT32_T,
                moe_results.indices.data(), counts.data(), displs.data(), 
                MPI_INT32_T, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_weights.data(), my_count, MPI_FLOAT,
                moe_results.weights.data(), counts.data(), displs.data(),
                MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_y.data(), my_count * D, MPI_FLOAT,
                moe_results.y.data(), y_counts.data(), y_displs.data(),
                MPI_FLOAT, 0, MPI_COMM_WORLD);
    
    moe_results.forward_time = max_ms;
    return moe_results;
}

static Results data_execution_mode_helper(const MoEData& data, int rank, int size) {
    const MoEConfig& c = data.cfg;
    const int N = c.N, D = c.d_model;
    
    // Step 1: get the node-local rank
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &node_comm);
    int local_rank;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);

    // Step 2: split up the tokens in order, first chunk goes to first gpu, etc.
    if (N < size) {
        if (rank == 0) fprintf(stderr, "There are fewer input tokens than GPUs!\n");
        MPI_Abort(MPI_COMM_WORLD, 1);   
    }
    std::vector<int> counts(size), displs(size), y_counts(size), y_displs(size);
    const int base = N / size;
    const int rem = N % size;
    int offset = 0;
    for (int r = 0; r < size; r++) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = offset;
        y_counts[r] = counts[r] * D;
        y_displs[r] = displs[r] * D;
        offset += counts[r];
    }
    const int my_first = displs[rank];
    const int my_count = counts[rank];

    // Step 3: setting up on this rank's GPU and slice of inputs
    CudaMoE moe;
    moe.setup(data, my_first, my_count, local_rank);
    moe.forward();

    // Step 4: Timing across multiple iterations
    const int iters = 10;
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) moe.forward();
    double my_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    my_ms = my_ms / iters;

    double max_ms = 0;
    double min_ms = 0;
    MPI_Reduce(&my_ms, &max_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_ms, &min_ms, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("forward pass: %.3f ms slowest rank, %.3f ms fastest rank\n", max_ms, min_ms);

    // Step 5: Results for this rank
    std::vector<int32_t> local_indices(my_count);
    std::vector<float> local_weights(my_count);
    std::vector<float> local_y((size_t)my_count * D);
    moe.getRouting(local_indices.data(), local_weights.data());
    moe.getOutput(local_y.data());

    // Step 6: Perform the gather and accumulate results from each rank into rank 0
    Results moe_results;
    if (rank == 0) {
        moe_results.indices.resize(N);
        moe_results.weights.resize(N);
        moe_results.y.resize((size_t)N * D);
    }
    MPI_Gatherv(local_indices.data(), my_count, MPI_INT32_T,
                moe_results.indices.data(), counts.data(), displs.data(), 
                MPI_INT32_T, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_weights.data(), my_count, MPI_FLOAT,
                moe_results.weights.data(), counts.data(), displs.data(),
                MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_y.data(), my_count * D, MPI_FLOAT,
                moe_results.y.data(), y_counts.data(), y_displs.data(),
                MPI_FLOAT, 0, MPI_COMM_WORLD);
    
    moe_results.forward_time = max_ms;
    return moe_results;
}

static Results single_execution_mode_helper(const MoEData& data) {
    const MoEConfig& c = data.cfg;
    printf("N=%d d_model=%d d_ff=%d E=%d C=%.2f cap=%d\n", c.N, c.d_model, c.d_ff, c.E, c.C, c.cap);

    CudaMoE moe;
    moe.setup(data, 0, c.N, 0);
    moe.forward();  // warmup

    const int iters = 10;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) moe.forward();  // forward() waits for the GPU
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    printf("forward: %.3f ms (avg of %d)\n", ms / iters, iters);

    Results moe_results;
    moe_results.indices.resize(c.N);
    moe_results.weights.resize(c.N);
    moe_results.y.resize((size_t)(c.N) * c.d_model);

    moe.getRouting(moe_results.indices.data(), moe_results.weights.data());
    moe.getOutput(moe_results.y.data()); 
    moe_results.forward_time = (ms / iters);
    return moe_results;
}

int main(int argc, char** argv) {
    
    // initializing the MPI environment
    MPI_Init(&argc, &argv);

    // getting the total number of processes and the current process's rank
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    char execution_mode = 's'; // can be either s, d, e, or t for single, data, expert, tensor parallelism
    bool usingGHC = false; // -H: EP copies through host memory (MPI not CUDA-aware)
    int opt;
    while ((opt = getopt(argc, argv, "m:H")) != -1) {
        switch(opt) {
        case 'm':
            if (optarg[0] == '\0' || optarg[1] != '\0') {
                if (rank == 0) {
                    std::cerr<< "The mode setting should be a single character\n";
                }
                MPI_Finalize();
                return 1;
            }
            if (optarg[0] == 's' || optarg[0] == 'd' || optarg[0] == 'e' || optarg[0] == 't')
                execution_mode = optarg[0];
            else {
                if (rank == 0) {
                    std::cerr<< "invalid mode setting passed on command line\n";
                }
                MPI_Finalize();
                return 1;
            }
            break;
        case 'H':
            usingGHC = true;
            break;
        default:
            if (rank == 0) {
                std::cerr<< "Incorrect Command Line Usage\n";
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (size > 1 && execution_mode == 's') {
        if (rank == 0) {
            std::cerr<< "Too many concurrent processes for a single execution mode run\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (optind != argc - 1) {
        if (rank == 0) {
            std::cerr<< "No data file was passed\n";
        }
        MPI_Finalize();
        return 1;
    }
    
    MoEData data = loadMoEData(argv[optind]);

    // split off by cases (single, data, expert, tensor)
    if (execution_mode == 's') {
        Results moe_results = single_execution_mode_helper(data);
        bool checker_result = results_checker_helper(moe_results, data);
        MPI_Finalize();
        return checker_result ? 0 : 1;
    }

    if (execution_mode == 'd') {
        Results moe_results = data_execution_mode_helper(data, rank, size);
        bool checker_result;
        int checker_int;
        if (rank == 0) {
            checker_result = results_checker_helper(moe_results, data);
            checker_int = (checker_result) ? 1 : 0;
        }
        MPI_Bcast(&checker_int, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return (checker_int == 1) ? 0 : 1;
    }   

    if (execution_mode == 'e') {
        Results moe_results = expert_execution_mode_helper(data, rank, size, usingGHC);
        bool checker_result;
        int checker_int;
        if (rank == 0) {
            checker_result = results_checker_helper(moe_results, data);
            checker_int = (checker_result) ? 1 : 0;
        }
        MPI_Bcast(&checker_int, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return (checker_int == 1) ? 0 : 1;
    }

    if (execution_mode == 't') {
        // to be implemented
        Results moe_results = tensor_execution_mode_helper(data, rank, size, usingGHC);
        bool checker_result;
        int checker_int;
        if (rank == 0) {
            checker_result = results_checker_helper(moe_results, data);
            checker_int = checker_result ? 1 : 0;
        }
        MPI_Bcast(&checker_int, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return (checker_int == 1) ? 0 : 1;
    }

    MPI_Finalize();
    return 1;
}