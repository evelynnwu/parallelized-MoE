# Results

We made the MoE layer faster one change at a time and timed it after each step. This page shows what each change did. See the [main README](../README.md) for what the project is.

Every run uses the same full-size layer: 4096 tokens, 1024-number token vectors, 128 experts, each with a 4096-wide hidden layer, and capacity factor 1.25. Times are for one forward pass through the layer, averaged over 10 passes after a warm-up. With several GPUs, the time is the slowest GPU's, since the pass isn't done until every GPU is.

We tested on two systems:

- **NCSA Delta:** up to 4 NVIDIA A100 GPUs in one machine, with a fast connection between them.
- **CMU GHC machines:** one RTX 2080 per machine, up to 8 machines on an ordinary campus network. These GPUs are shared with other students, so the numbers are noisier.

## Single GPU: 15x faster

On Delta's A100:

| Step | What changed | Time |
|---|---|---|
| 1 | First working version | 70.7 ms |
| 2 | Tokens grouped by expert with atomic operations, one thread per token | 31.3 ms |
| 3 | Router done as one cuBLAS matrix multiply | **4.60 ms** |

The best we could hope for is about 1.5–2 ms, which is how long it takes just to read the 2 GB of expert weights from GPU memory. The first version was 35–50x slower than that, and the final one is within 2.5x.

On GHC's RTX 2080, the same steps plus a few later ones took the time from 74.1 ms to 6.5 ms (11x):

| Version | Change | Time | Speedup |
|---|---|---|---|
| v01 | First working version | 74.1 ms | |
| v02 | Atomic dispatch | 35.9 ms | 2.07x |
| v04 | cuBLAS router | 10.8 ms | 3.3x |
| v08 | Batched matrix multiplies (2 cuBLAS calls instead of 256) | 7.15 ms | 1.52x |
| v10 | Faster token grouping with coalesced memory access | 6.54 ms | 1.09x |
| v13 | Fewer GPU synchronizations | 6.52 ms | 1.00x |

## Several GPUs in one machine (Delta)

| Step | What changed | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|---|
| 3 | Data parallel (DP) | 4.60 ms | 4.36 ms | 4.28 ms |
| 4 | First expert parallel (EP), sending data through CPU memory | 10.67 ms | 8.76 ms | 7.71 ms |
| 6 | EP sending straight from GPU memory | 4.66 ms | 4.59 ms | **4.51 ms** |

- **DP barely speeds up at this size.** Every GPU still reads all 2 GB of weights, however few tokens it has. DP only starts to pay off with more tokens:

  | Tokens | 1 GPU | 4 GPUs (DP) | Speedup |
  |---|---|---|---|
  | 4,096 | 4.60 ms | 4.29 ms | 1.07x |
  | 8,192 | 5.17 ms | 4.39 ms | 1.18x |
  | 16,384 | 6.16 ms | 4.62 ms | 1.33x |
  | 32,768 | 9.42 ms | 5.18 ms | 1.82x |

- **The first EP was slower than one GPU,** because copying through CPU memory cost about 5.9 ms.
- **Sending straight from GPU memory cut communication from 3.3 ms to 0.25 ms** on 4 GPUs. EP then caught up with DP.

## Many machines on a regular network (GHC)

Full analysis: [`ghc-sweep-analysis.md`](ghc-sweep-analysis.md) and [`ghc-multinode-communication.md`](ghc-multinode-communication.md).

Fastest time per mode with the latest code (v14):

| Mode | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|---|
| Single GPU | 6.52 ms | | | |
| Data parallel | 6.52 ms | 6.01 ms | 5.70 ms | **5.56 ms** |
| Expert parallel | 16.0 ms | 81.9 ms | 107 ms | 147 ms |
| Tensor parallel | 8.31 ms | 135 ms | 127 ms | 150 ms |

- **The network is the bottleneck.** Sending data between machines takes 95–99% of EP's and TP's time, so both end up far slower than one GPU. DP sends nothing during a pass, so it's the only mode that gets faster with more machines.
- **The computation itself does scale.** EP's expert stage went from 6.3 ms on 1 GPU to 1.1 ms on 8, after we switched to one matrix multiply per expert. Before that it went from 9.8 to 8.0 ms.
- **For TP, `MPI_Reduce_scatter` made TP 3.5–3.7x faster than `MPI_Allreduce`.** Each machine then only receives the part of the output it owns, instead of the whole output.
- **How fast would the network need to be?** To match DP on 8 machines, EP needs about 0.8 GB/s per machine and TP about 3.4 GB/s. GHC gave us about 0.02 GB/s for EP and 0.1 GB/s for TP.

## Correctness

- **On data with no dropped tokens, every mode passes** with every number of GPUs.
- **On the full-size data, every token goes to the same expert as in the reference.** The run still reports `FAIL` because some experts get more tokens than they can take. Our GPU version then drops a different set of tokens than the reference, which is expected and not a bug.
- **Repeat runs agree within about 1–2% on Delta.** GHC varies much more, because the GPUs and network are shared.

## Files

| File | What it is |
|---|---|
| `baseline-per-expert-dispatch-a100-24431000.txt` | Delta step 1: first version |
| `dp-atomic-dispatch-a100-24499050.txt` | Delta step 2: atomic dispatch and DP |
| `dp-cublas-router-a100-24541849.txt` | Delta step 3: cuBLAS router |
| `ep-host-staging-a100-24612892.txt` | Delta step 4: first EP |
| `nsweep-dp-ep-a100-24612962.txt` | Delta: DP and EP with 4K–32K tokens |
| `ep-gpu-buffers-a100-24751556.txt` | Delta step 6: EP from GPU memory |
| `ep-host-staging-ghc.txt` | First EP stage timings on GHC (shared GPU, so not reliable) |
| `ghc-sweep/` | Raw output of every version, mode and GPU count on GHC |
| `ghc-multinode-v14-stages.txt` | Per-stage GHC timings for the latest code |
