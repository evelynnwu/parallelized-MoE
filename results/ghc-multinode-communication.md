# Communication cost across machines (GHC, v14)

**Main finding:** with one GPU per machine, communication is 95–99% of EP and TP time, so both are far slower than a single GPU. Compute still scales: about 2.9x faster from 2 to 8 GPUs. DP has no communication in its forward pass and is the fastest mode here.

## Setup

| | |
|---|---|
| Date | Dec 9, 2026 |
| Code | v14, commit `c982049` (all optimizations so far) |
| Machines | GHC, 1 GPU and 1 MPI rank per machine, launched from ghc46 |
| GPU | GeForce RTX 2080 on ghc46; the others were meant to match (check the `nvidia-smi` output) |
| Other hosts | Not recorded here. The final list is in `/tmp/evelynwu/moe/hosts` on ghc46. |
| Data | `big`: N=4096, d_model=1024, d_ff=4096, E=128, C=1.25 |
| MPI path | Host staging (`-H`): GPU → CPU → network → CPU → GPU |
| Runs | **One run per setup**, each averaging 10 passes after a warm-up |

Raw per-rank times: [`ghc-multinode-v14-stages.txt`](ghc-multinode-v14-stages.txt).

## Total forward time (ms, slowest rank)

| Mode | P=1 | P=2 | P=4 | P=8 | P=8 speedup vs. single GPU |
|---|---|---|---|---|---|
| Single | 6.519 | | | | |
| DP | 6.518 | 6.006 | 5.702 | 5.564 | 1.17x |
| EP | 16.005 | 81.861 | 106.962 | 146.913 | 0.04x |
| TP | 8.308 | 135.243 | 126.837 | 150.270 | 0.04x |

## Where the time goes (rank 0, ms)

| EP stage | P=2 | P=4 | P=8 |
|---|---|---|---|
| dispatch (includes route) | 0.237 | 0.162 | 0.119 |
| **comm_out** | 26.690 | 27.835 | 83.089 |
| experts | 3.223 | 1.693 | 1.113 |
| **comm_back** | 51.493 | 76.820 | 61.808 |
| combine | 0.182 | 0.138 | 0.121 |
| **Communication share** | **95.5%** | **98.1%** | **99.1%** |

| TP stage | P=2 | P=4 | P=8 |
|---|---|---|---|
| route | 0.208 | 0.156 | 0.129 |
| **allgather** | 8.459 | 1.750 | 1.785 |
| compute | 3.374 | 1.917 | 1.150 |
| **reduce_scatter** | 123.202 | 123.013 | 147.204 |
| **Communication share** | **97.4%** | **98.4%** | **99.1%** |

Communication times include the CPU/GPU copies and any waiting for slower ranks. `comm_out` and `comm_back` vary a lot between ranks, so compare their sum rather than either one alone.

## Effective network speed (estimated)

Data volumes are calculated from the code's buffer sizes, not measured. They count only what one rank sends to other machines. Speed = data / rank 0's communication time.

| | P=2 | P=4 | P=8 |
|---|---|---|---|
| EP data sent per rank, out + back | 7.86 MB | 5.90 MB | 3.44 MB |
| EP speed | 101 MB/s | 56 MB/s | **24 MB/s** |
| TP reduce-scatter data per rank (minimum) | 8.39 MB | 12.58 MB | 14.68 MB |
| TP speed | 68 MB/s | 102 MB/s | 100 MB/s |

- EP data per rank = (P−1) × (128/P) × cap × 1024 × (2 bytes out + 4 bytes back), with cap = 20, 10, 5.
- TP data per rank = (P−1)/P × 4096 × 1024 × 4 bytes.

## What this suggests

1. **The network behaves like 1 Gbps** (125 MB/s at most). EP at P=2 and TP at P=4 and 8 all reach about 100 MB/s. We have not checked the actual link speed.
2. **EP gets slower as P grows even though each rank sends less.** Likely cause, **not proven**: `MPI_Alltoallv` has every machine sending to every other at once, which congests the network.
3. **Overlapping communication with compute would barely help here.** At P=8 it could hide at most the ~1.5 ms of compute, out of 147 ms.
4. **Sending less data would help more.** Results return as fp32, so the return trip is two thirds of EP's traffic. Sending them as fp16 would cut EP's total by a third.
5. **The best mode depends on the interconnect.** On Delta (4 A100s in one node, v08), EP beat DP: 1.69 vs. 2.41 ms. Here DP wins easily. The GPUs and code versions differ, so compare which mode wins, not the times.

## Cautions

- **The 2nd machine (rank 1) was busy during some runs.** It was 2–10x slower than the other ranks in EP at P=2 and TP at P=4. The totals barely change, but don't use rank 1's compute times from those runs.
- **An earlier set of runs is excluded.** ghc57 was busy then (93.5 ms alone vs. about 6.5 ms for the others), which pushed DP at P=8 to 77 ms.
- **`FAIL` on `big` is expected,** because tokens are dropped in a different order than in the reference. v14 passed on `nodrop` on these machines, before the last host swaps.

## To do

- [ ] Rerun with 3 repeats after replacing the 2nd machine
- [ ] Record the host list and actual link speed: `cat /sys/class/net/*/speed`
- [ ] Compare with Delta: P=1, 2, 4 in one node, and P=8 across two nodes
- [ ] Test the congestion idea, for example by replacing `MPI_Alltoallv` with pairwise exchanges
