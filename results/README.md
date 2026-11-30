# Results over time

All runs are on NCSA Delta (A100-SXM4-40GB, 1 node, up to 4 GPUs) on `data/big` (N=4096, d_model=1024, d_ff=4096, E=128, C=1.25), unless noted. Times are one forward pass, averaged over 10 runs after a warm-up. With several GPUs, they're the slowest rank. Full analysis is in [`docs/testing-results.md`](../docs/testing-results.md).

| # | Date | Change | 1 GPU | 2 GPUs | 4 GPUs | File |
|---|---|---|---|---|---|---|
| 1 | Nov 23 | Baseline: one-thread-per-expert dispatch, hand-written router | 70.7 ms | — | — | `baseline-per-expert-dispatch-a100-24431000.txt` |
| 2 | Nov 25 | Atomic dispatch (one thread per token) + DP | 31.3 | DP 31.0 | DP 31.0 | `dp-atomic-dispatch-a100-24499050.txt` |
| 3 | Nov 25 | Router as a cuBLAS GEMM + DP | **4.60** | DP 4.36 | DP 4.28 | `dp-cublas-router-a100-24541849.txt` |
| 4 | Nov 26 | EP, host staging (GPU → CPU → MPI → CPU → GPU) | 10.67 | EP 8.76 | EP 7.71 | `ep-host-staging-a100-24612892.txt` |
| 5 | Nov 27 | N sweep, 4K–32K tokens, DP and EP (same code as 4) | see below | | | `nsweep-dp-ep-a100-24612962.txt` |
| 6 | Nov 29 | EP, GPU buffers straight to CUDA-aware MPI | 4.66 | EP 4.59 | EP **4.51** | `ep-gpu-buffers-a100-24751556.txt` |
| 7 | Nov 29 | EP, expert-outer GEMM loops (weights reused from L2) | | | | job 24781325, running |

Also: `ep-host-staging-ghc.txt` is the first EP stage timing, on GHC. The GHC GPU was shared with other users, so these times aren't reliable.

## What each step showed

1. **The baseline is ~35–50x above the hardware floor** (~1.5–2 ms, set by reading 2.15 GB of expert weights).
2. **Atomic dispatch made it 2.3x faster.** DP gave no speedup, because the hand-written router took the same time however few tokens each GPU had.
3. **The cuBLAS router made it 6.8x faster** (15x total). DP still barely helps, because every GPU reads all 2.15 GB of weights whatever its token count.
4. **First EP was slower than 1 GPU.** Copying through CPU memory cost ~5.9 ms, and `experts` didn't shrink with more GPUs (3.75 → 3.52 ms).
5. **DP helps once there are more tokens.** About 4 ms of each pass is fixed, so DP's speedup grows with N:

   | N | 1 GPU | DP 4 GPUs | Speedup |
   |---|---|---|---|
   | 4096 | 4.60 ms | 4.29 ms | 1.07x |
   | 8192 | 5.17 | 4.39 | 1.18x |
   | 16384 | 6.16 | 4.62 | 1.33x |
   | 32768 | 9.42 | 5.18 | 1.82x |

6. **GPU buffers removed nearly all the communication cost.** Communication at 4 GPUs fell from 3.3 ms to 0.25 ms, and EP is now about level with DP (4.51 vs 4.29 ms). `experts` (3.45 ms) is now 77% of the time, because each GPU re-reads each expert's weights once per sender.

## Correctness

- **`data/nodrop`** (nothing is over capacity) **PASSes in every mode**: single, DP and EP, on 1, 2 and 4 GPUs.
- **`data/big` FAILs are expected.** When an expert is over capacity, the atomic dispatch keeps a different set of tokens than the reference. Routing matches exactly every time.
- **Runs repeat within ~1–2%.** Two identical EP jobs on Nov 26 gave the same times to within that.
