// Every rank picks a GPU, reports where it landed, then all ranks do one
// all-to-all staged through host memory:
//
//   GPU --D2H--> host --MPI_Alltoall--> host --H2D--> GPU
//
// That is the expert-parallel dispatch pattern in miniature. PSC's MPI is not
// CUDA-aware, so every exchange in the real code will go through host buffers too.

#include <mpi.h>

#include <cstdio>
#include <vector>

#include "gpu_smoke.h"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Ranks on the same node share that node's GPUs, so the GPU is chosen by
    // the rank within the node, not the global rank.
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localSize;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localSize);

    char host[MPI_MAX_PROCESSOR_NAME];
    int hostLen;
    MPI_Get_processor_name(host, &hostLen);

    int deviceCount;
    char gpuName[128];
    int dev = gpuSelectDevice(localRank, &deviceCount, gpuName, sizeof gpuName);

    // Gather one line per rank to rank 0 so the output prints in rank order.
    char line[256];
    snprintf(line, sizeof line, "rank %3d/%d  %-16s local %d -> GPU %d/%d  %s%s", rank, size,
             host, localRank, dev, deviceCount, gpuName,
             localSize > deviceCount ? "  [GPU shared: fine for correctness, not timing]" : "");
    std::vector<char> lines(rank == 0 ? (size_t)size * sizeof line : 0);
    MPI_Gather(line, sizeof line, MPI_CHAR, lines.data(), sizeof line, MPI_CHAR, 0,
               MPI_COMM_WORLD);
    if (rank == 0)
        for (int r = 0; r < size; r++) printf("%s\n", &lines[(size_t)r * sizeof line]);

    // send[j] goes to rank j, so rank r receives recv[i] = i * 1000 + r from rank i.
    std::vector<int> send(size), recv(size);
    gpuFillSendBuffer(rank, size, send.data());
    MPI_Alltoall(send.data(), 1, MPI_INT, recv.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int bad = gpuCheckRecvBuffer(rank, size, recv.data());

    int totalBad = 0;
    MPI_Reduce(&bad, &totalBad, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("host-staged all-to-all across %d ranks: %s\n", size, totalBad ? "FAIL" : "PASS");

    MPI_Comm_free(&node);
    MPI_Finalize();
    return totalBad ? 1 : 0;
}
