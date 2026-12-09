# GHC sweep: what the optimizations did on a slow network

Dec 9, 2026. GeForce RTX 2080 (read on ghc46), one GPU per machine, `big` data (N=4096, d_model=1024, d_ff=4096, E=128, C=1.25), host staging. One run per setup, except three for v11 and v12 TP; each averages 10 passes. Raw files: [`ghc-sweep/results/`](ghc-sweep/results/) (the rerun, used here). [`ghc-sweep/big/`](ghc-sweep/big/) is the first sweep. Network details: [`ghc-multinode-communication.md`](ghc-multinode-communication.md).

**Validity:** all 134 `big` runs route 0/4096 tokens differently from the reference, and all 13 `nodrop` runs (v14) PASS. `FAIL` on `big` is expected because of token dropping.

## Findings

1. **The kernel optimizations made one GPU 11.4x faster** (74.1 → 6.5 ms).
2. **EP's compute got 6.6x faster at P=8** (8.9 → 1.35 ms from v07 to v10). Total times hide this, because the network takes about 99% of the pass.
3. **One GEMM per expert is what made EP's compute scale.** From 1 to 8 GPUs, `experts` gets 5.7x faster with it (v09), versus 1.4x with batching alone (v08) and 1.2x before that (v07).
4. **`Reduce_scatter` made TP 3.5–3.7x faster,** the largest multi-machine gain in total time.
5. **TP's shared routing costs more than it saves here.**
6. **DP is the only mode that gains from more machines:** 1.18x at P=8.

## Single GPU

| Version | Change | Time | Speedup |
|---|---|---|---|
| v01 | Baseline | 74.1 ms | |
| v02 | Atomic dispatch | 35.9 ms | 2.07x |
| v04 | cuBLAS router | 10.8 ms | 3.3x |
| v08 | Batched GEMMs | 7.15 ms | 1.52x |
| v10 | Coalesced dispatch | 6.54 ms | 1.09x |
| v13 | Fewer syncs | 6.52 ms | 1.00x |

## EP: compare stages, not totals

`experts` stage, rank 0, ms:

| Version | Change | P=1 | P=2 | P=4 | P=8 |
|---|---|---|---|---|---|
| v05 | First EP | 9.82 | 8.67 | 8.10 | 7.98 |
| v07 | Expert-outer loop | 9.81 | 8.68 | 8.09 | 7.98 |
| v08 | Batched GEMMs | 6.14 | 4.65 | 4.50 | 4.44 |
| v09 | One GEMM per expert | 6.31 | 3.22 | 1.69 | **1.11** |
| v13 | Latest EP code | 6.30 | 3.22 | 1.69 | 1.12 |

Speedup of the stage each change targets:

| Change | Stage | P=1 | P=2 | P=4 | P=8 |
|---|---|---|---|---|---|
| Expert-outer loop | `experts` | 1.00x | 1.00x | 1.00x | 1.00x |
| Batched GEMMs | `experts` | 1.60x | 1.87x | 1.80x | 1.80x |
| One GEMM per expert | `experts` | 0.97x | 1.45x | 2.66x | **3.99x** |
| Coalesced dispatch | `dispatch` | 2.86x | 3.65x | 5.17x | **6.75x** |

- **Expert-outer loop: no measurable effect** on this GPU.
- **One GEMM per expert helps more as P grows,** because it merges P small GEMMs into one. At P=8, that's one 40-row GEMM instead of eight 5-row ones.
- **Totals would be misleading.** At P=8 this change looks like a slowdown (122 → 198 ms), but only because communication went from 117 to 195 ms in that run.
- **Copying through CPU memory costs about 9 ms at P=1** (2.95 out + 6.13 back), which is nearly all of EP's gap to the plain single GPU (16.0 vs. 6.5 ms).

## TP

| P | `Allreduce` (v11) | `Reduce_scatter` (v12) | Total speedup |
|---|---|---|---|
| 2 | 306.7 ms | 82.2 ms | 3.73x |
| 4 | 422.5 ms | 121.5 ms | 3.48x |
| 8 | 512.8 ms | 146.9 ms | 3.49x |

Medians of three runs. One `Allreduce` run at P=2 took only 151.5 ms (the others took 307 and 312), which would make that gain 1.8x.

Sending half the data should give about 2x. The rest is unexplained; the algorithm MPI picks for `Allreduce` is one candidate.

**Shared routing (v13 → v14), rank 0:**

| P | Compute saved | `Allgatherv` added |
|---|---|---|
| 2 | 0.05 ms | 7.06 ms |
| 4 | 0.11 ms | 2.93 ms |
| 8 | 0.13 ms | 3.83 ms |

Saved = v13 `compute` minus v14 `compute` + `route`. It may still pay off on a fast interconnect.

## DP (v14)

| P=1 | P=2 | P=4 | P=8 |
|---|---|---|---|
| 6.52 | 6.00 | 5.70 | 5.53 ms |

With the hand-written router (v03), DP barely scaled: 35.8 → 34.0 ms at P=8.

## How fast would the network need to be?

Estimate for P=8, assuming the same compute time and no latency:

| Mode | Compute | Data sent per rank | Speed needed to match DP (5.53 ms) |
|---|---|---|---|
| EP | ≈1.4 ms | 3.44 MB | ≈0.8 GB/s (7 Gbps) |
| TP | ≈1.3 ms | 14.68 MB | ≈3.4 GB/s (28 Gbps) |

Measured here: about 0.02 GB/s for EP and 0.1 GB/s for TP.

## Cautions

- **EP communication at P=8 ranges from 67 to 195 ms across versions,** although v06–v14 all send the same amount of data. The cause is unknown, so don't rank EP versions by total time.
- **The same v14 EP code took 82 ms in the first sweep and 177 ms in the rerun** at P=2.
- **Two DP outliers from the first sweep are fixed.** Each had one slow rank. v04 at P=2 went from 21.0 to 9.5 ms, and v07 at P=4 from 22.5 to 8.9 ms.
