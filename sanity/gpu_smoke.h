#pragma once

// Plain C++ interface to the CUDA side of mpi_hello. This header never
// includes CUDA headers, so mpi_hello.cpp builds with mpicxx alone (the same
// split asst2 used between main.cpp and cudaRenderer.h).

// Selects GPU (localRank % deviceCount) for this rank. Writes the device count
// to *deviceCount and a description to name. Returns the chosen device id.
int gpuSelectDevice(int localRank, int* deviceCount, char* name, int len);

// Fills n ints on the GPU with rank * 1000 + j (one value per destination
// rank j) and copies them into the host buffer out.
void gpuFillSendBuffer(int rank, int n, int* out);

// Copies n ints from the host buffer in to the GPU and checks there that
// in[j] == j * 1000 + rank. Returns the number of mismatches.
int gpuCheckRecvBuffer(int rank, int n, const int* in);
