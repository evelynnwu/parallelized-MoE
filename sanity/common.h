#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Wrap every CUDA runtime call: errors are otherwise silent until something
// downstream reads garbage. A missing GPU arch in the Makefile shows up here as
// "no kernel image is available for execution on the device".
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n  in %s\n", __FILE__,   \
                    __LINE__, cudaGetErrorString(err_), #call);               \
            exit(1);                                                          \
        }                                                                     \
    } while (0)
