# parallelized-MoE
## Getting started: toolchain sanity checks

Run these before any MoE code to confirm CUDA, cuBLAS, and MPI + CUDA all build and run.

```
make info                 # shows nvcc, mpicxx, and your GPU's compute capability
make                      # builds bin/hello_cuda, bin/cublas_test, bin/mpi_hello
make run                  # runs all three (mpi_hello with 2 ranks)
```

- `hello_cuda`: lists GPUs and runs a saxpy kernel.
- `cublas_test`: FP16 `cublasGemmEx` on row-major matrices vs. a CPU reference, then times expert-sized GEMMs.
- `mpi_hello`: each rank picks a GPU, then a GPU -> host -> `MPI_Alltoall` -> host -> GPU round trip.

On PSC Bridges-2: `module load cuda openmpi`, `make GPU_ARCHS=70`, then `sbatch scripts/psc_sanity.sbatch`.
