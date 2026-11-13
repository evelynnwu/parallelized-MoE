#!/bin/bash
# Runs the sanity checks on one Bridges-2 node with 2 V100s and 2 MPI ranks.
# Build first on a login node (make GPU_ARCHS=70), then from the repo root:
#   sbatch scripts/psc_sanity.sbatch
#SBATCH -J moe-sanity
#SBATCH -p GPU-shared
#SBATCH -N 1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus=v100-32:2
#SBATCH -t 00:10:00
#SBATCH -o %x-%j.out
##SBATCH -A <your-allocation>   # uncomment if you have more than one allocation

# Module names/versions change; check `module avail cuda openmpi` and load the
# same ones you built with.
module load cuda openmpi

./bin/hello_cuda
./bin/cublas_test
mpirun -np 2 ./bin/mpi_hello
