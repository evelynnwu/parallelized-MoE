# Parallelized Mixture of Experts

This project is an exploration of parallelizing Mixture-of-Experts. We split one MoE layer across several GPUs with MPI, testing three types of parallelism (data, expert, and tensor parallelism).

## Backgoround of Mixture of Experts
<img width="1233" height="639" alt="image" src="https://github.com/user-attachments/assets/3fc2661f-11a0-4653-92b0-bd339aae9274" />
Large language models are made of layers, and many recent models (Mixtral, DeepSeek, Switch Transformer) use a **Mixture-of-Experts (MoE)** layer. An ordinary layer sends every word, or _token_, through one large neural network. An MoE layer has many smaller networks instead, called **experts**, plus a small **router** that picks one expert for each token.

The model can then have a huge number of parameters, while each token only uses a small part of them. The catch is that the work is uneven and hard to schedule: you don't know which expert a token goes to until the router decides, some experts get many more tokens than others, and the experts' weights are too big to keep close to every processor.

Each expert can also take only a fixed number of tokens (its capacity). Tokens beyond that are dropped.
<img width="1171" height="739" alt="Expert Parallelism" src="https://github.com/user-attachments/assets/72aafd2b-8829-48b7-803f-3c8fc8cc44ca" />
<img width="720" height="432" alt="Data and Tensor Parallelism" src="https://github.com/user-attachments/assets/85686bc8-6dd7-4e98-a594-891fd7b14925" />


## Results

- **Single GPU: 15x faster than our first version** on an NVIDIA A100, and 11x faster on a GHC RTX 2080 (74.1 → 6.5 ms). The biggest gains came from grouping tokens with atomic operations instead of one thread per expert, and from running the router as one cuBLAS matrix multiply.
- **Expert parallelism's compute scales well:** the expert stage runs 5.7x faster on 8 GPUs than on 1. Running one matrix multiply per expert instead of one per (expert, sending GPU) made the biggest difference.
- **Limited by internode communication** Because we had 4 GPUs in one A100 machine, EP sending straight from GPU memory nearly caught up with DP (4.51 vs. 4.29 ms). However, aross 8 separate GHC machines on an ordinary network, sending data took 95–99% of EP's and TP's time.

Detailed results are in [`results/README.md`](results/README.md).

## Running it

Running our full speec requires an NVIDIA GPU, the CUDA toolkit with cuBLAS, an MPI library, and PyTorch (for the reference version).

```
make                          # builds bin/moe and the sanity-check programs
make check                    # makes a small test case and checks bin/moe against it
make check-all                # also tests token dropping, no dropping and odd sizes
```

To run the full-size layer on several GPUs:

```
python3 sequential_moe.py --out data/big --N 4096 --d_model 1024 --E 128
mpirun -np 4 ./bin/moe -m e data/big      # -m s, d, e or t
```

Add `-H` if your MPI can't read GPU memory directly (it isn't "CUDA-aware", as on GHC). Data then goes through CPU memory on the way to the network.

The program prints the time per stage for each GPU, then `PASS` or `FAIL`. Expect `FAIL` on `data/big`. When too many tokens pick the same expert, the GPU version keeps a different set of tokens than the reference does, although every token is routed to the same expert. `data/nodrop` has no dropped tokens and passes in every mode.

### Useful options

- `make GPU_ARCHS=75` builds for one GPU type only: 75 for GHC's RTX 2080, 70 for a V100, 80 for an A100.
- `make info` shows which compilers and GPU the build will use.
- `make run` runs the toolchain sanity checks (a CUDA kernel, a cuBLAS multiply and an MPI exchange between GPUs). Try this first on a new machine.
- `sequential_moe.py --help` lists the layer settings: number of tokens, model size, number of experts, capacity, and how lopsided the routing is.
