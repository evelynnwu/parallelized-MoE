// Loads a data directory written by sequential_moe.py, runs the GPU forward
// pass, and checks routing and output against the reference.
//
//   ./bin/moe -m [s|d|e|t] <data_dir>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include <unistd.h>
#include <iostream>
#include <cstdlib>

#include "dataio.h"
#include "moe.h"

int main(int argc, char** argv) {
    char execution_mode = 's'; // can be either s, d, e, or t for single, data, expert, tensor parallelism
    int opt;
    while ((opt = getopt(argc, argv, "m:")) != -1) {
        switch(opt) {
        case 'm':
            if (optarg[0] == '\0' || optarg[1] != '\0') {
                std::cerr<< "The mode setting should be a single character\n";
                exit(EXIT_FAILURE);
            }
            if (optarg[0] == 's' || optarg[0] == 'd' || optarg[0] == 'e' || optarg[0] == 't')
                execution_mode = optarg[0];
            else {
                std::cerr<< "invalid mode setting passed on command line\n";
                exit(EXIT_FAILURE);
            }
            break;
        default:
            std::cerr<< "Incorrect Command Line Usage\n";
            exit(EXIT_FAILURE);
        }
    }
    // temporary, until expert and tensor parallelism are implemented
    if (execution_mode == 'e' || execution_mode == 't') {
        std::cerr<< "Expert and Tensor parallelism not implemented yet\n";
        exit(EXIT_FAILURE);
    } 

    if (optind != argc - 1) {
        std::cerr<< "No data file was passed\n";
        exit(EXIT_FAILURE);
    }

    MoEData data = loadMoEData(argv[optind]);
    const MoEConfig& c = data.cfg;
    printf("N=%d d_model=%d d_ff=%d E=%d C=%.2f cap=%d\n", c.N, c.d_model, c.d_ff, c.E, c.C, c.cap);

    CudaMoE moe;
    moe.setup(data);
    moe.forward();  // warmup

    const int iters = 10;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) moe.forward();  // forward() waits for the GPU
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    printf("forward: %.3f ms (avg of %d)\n", ms / iters, iters);

    // 1. Routing. Check this first: if a token goes to the wrong expert, its
    //    output row cannot match.
    std::vector<int32_t> indices(c.N);
    std::vector<float> weights(c.N);
    moe.getRouting(indices.data(), weights.data());
    int routeMismatch = 0;
    double maxWeightErr = 0;
    for (int t = 0; t < c.N; t++) {
        if (indices[t] != data.indices[t]) routeMismatch++;
        else maxWeightErr = std::fmax(maxWeightErr, std::fabs(weights[t] - data.weights[t]));
    }
    printf("routing: %d/%d tokens routed differently, max gate weight err %.2e\n", routeMismatch,
           c.N, maxWeightErr);

    // 2. Output. Tolerance is loose because the expert GEMMs run in fp16 with
    //    fp32 accumulation and the reference is fp32.
    std::vector<float> y((size_t)c.N * c.d_model);
    moe.getOutput(y.data());
    int bad = 0;
    double maxErr = 0;
    for (size_t i = 0; i < y.size(); i++) {
        double ref = data.y[i], err = std::fabs(y[i] - ref);
        maxErr = std::fmax(maxErr, err);
        if (err > 1e-2 + 1e-2 * std::fabs(ref)) bad++;
    }
    printf("output: max abs err %.2e, %d/%zu entries outside tolerance\n", maxErr, bad, y.size());

    bool ok = routeMismatch == 0 && bad == 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
