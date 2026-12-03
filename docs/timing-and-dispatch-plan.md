# Plan: per-stage timing, then histogram + scan dispatch

Do these in order. Timing goes in first so the current dispatch gets measured
before it is replaced; the before/after numbers go in the milestone report.

---

## Part 1: Per-stage timing and CSV output

### Goal
Proposal deliverable (75%): *"Per-stage timing breakdown separating compute from
communication, and the drop rate at each skew."* Single-GPU now, the same
instrumentation carries over to DP and EP later.

### Stages to time
Inside `CudaMoE::forward()`, one measurement per stage:

| Stage | Covers |
|---|---|
| router | `kernelRouter` |
| dispatch | the two `cudaMemset`s on the slot buffers + `kernelDispatch` |
| ffn | both GEMM loops + `kernelGelu` |
| combine | the `cudaMemset` of `dY` + `kernelCombine` |
| total | first event to last event |

Later, for DP/EP, add: `comm_counts` (all-to-all of counts), `comm_dispatch` and
`comm_combine` (the two token all-to-alls), and any host<->device staging copies
if MPI is not CUDA-aware.

### How to time
- Use CUDA events, not CPU timers, for GPU stages. Record an event before and
  after each stage on the same stream; after the forward pass, synchronize once
  and read the elapsed time between each pair.
- Do not synchronize between stages just to time them: that adds gaps that
  would not exist in the real pipeline.
- Create the events once in `setup()` and reuse them; destroy them in the
  destructor.
- Expose the times through a small struct (one float per stage) that `main.cpp`
  can read after each `forward()`.
- For MPI stages later: CPU timer (`MPI_Wtime`) around the call, with a
  device sync before it so the GPU work feeding it is finished. For "time of the
  whole step" across ranks, report the max over ranks (the slowest GPU sets the
  speed).

### Measurement hygiene
- Keep the existing warmup run (also the run that gets checked), then average
  over the timed iterations. Consider 20+ iterations at small sizes, where each
  run is well under a millisecond.
- Report the average per stage; optionally also min, which is less noisy.
- Only trust timing at realistic sizes (the `check-big` shape or larger). At
  `data/small` sizes everything is launch overhead.
- Note the GPU (`nvidia-smi` name) with each result set. GHC RTX 2080 and Delta
  A100 numbers are not comparable.

### Drop rate
Computed on the host from the routing already copied back for checking: count
tokens per expert, `dropped = sum over experts of max(0, count - cap)`. Also
record the imbalance `rho = max count / (N / E)`.

### CSV output
Add a `--csv <file>` option to `bin/moe`. Each run appends one row (writing the
header only if the file is new):

```
impl,gpu,P,N,d_model,d_ff,E,C,cap,k_hot,s,rho,dropped,router_ms,dispatch_ms,ffn_ms,combine_ms,total_ms,pass
```

- `impl`: `single`, later `single-scan`, `dp`, `ep`, `tp`, `ep-overlap`
- `P`: number of GPUs (1 for now)
- `pass`: whether the correctness check passed, so a broken run can't sneak
  into a graph

### Sweep script
A script (e.g. `scripts/sweep_single.sh`) that, at the proposal size
(N=4096, d_model=1024, E=128), loops over:
- `s` in {0, 0.25, 0.5, 0.75, 1, 1.5}
- `C` in {1.0, 1.25, 2.0, E (no drops)}

For each: generate data with `sequential_moe.py` into `/tmp/$USER/...`, run
`bin/moe --csv results/single.csv`. Then `rsync` only the CSV back and plot
locally. Data generation dominates the runtime, so keep the grid small at first.

### Deliverables from Part 1
1. CSV of the current (serial) dispatch across the sweep: the baseline.
2. One plot: stacked bar of stage times per `s`, showing dispatch's share.

---

## Part 2: Histogram + scan dispatch

### Why replace the current kernel
`kernelDispatch` uses one thread per expert. Each thread scans all N tokens and
copies matching rows one element at a time. Problems:
- Only E threads of parallelism.
- The hot expert's thread does most of the work while the others idle (load
  imbalance inside the kernel itself).
- Row copies by a single thread are uncoalesced and slow.

### Algorithm overview
Input: `indices[N]` (expert chosen per token), `cap`.
Output: each kept token's row copied into its expert's region of the expert
input buffer, plus `slotToken` (which token sits in each slot) for combine.

Running example: N=8, E=3, cap=2

```
token:    0  1  2  3  4  5  6  7
indices:  2  0  2  1  0  2  2  0
```

#### Step 1: Histogram (tokens per expert)
One thread per token increments its expert's counter.

```
counts = [3, 1, 4]
```

These counts are also the routing statistics: `rho`, drop count, and later
the per-destination send counts for EP.

#### Step 2: Exclusive prefix scan (where each expert's region starts)
Each entry is the sum of all earlier counts.

```
offsets = [0, 3, 4]    expert 0 -> rows 0-2, expert 1 -> row 3, expert 2 -> rows 4-7
```

E is at most 128, so this scan is tiny: a single block or even one thread is
fine. (The proposal's "prefix scan" requirement is satisfied here and in step 3.)

#### Step 3: Position of each token within its expert
Each token's rank among tokens choosing the same expert, in token-index order:

```
token:    0  1  2  3  4  5  6  7
expert:   2  0  2  1  0  2  2  0
position: 0  0  1  0  1  2  3  2
```

A token is kept if `position < cap` (tokens 5, 6, 7 are dropped above).

**Order matters.** The reference keeps the *first* `cap` tokens by index.
Positions must therefore follow token order, or a different set of tokens gets
dropped and `check` fails for a non-bug reason. Options:

1. **Atomic counter per expert (CHOSEN).** Each thread takes the next free
   position for its expert. Fast and simple, but the order is arbitrary. Output
   matches `y.bin` exactly only when nothing is dropped (`data/nodrop`).
2. **Two-level counting (fallback if we later want determinism).**
   - Split tokens into chunks, one per thread block.
   - Each block counts its chunk per expert (a small per-block histogram, in
     shared memory).
   - Exclusive scan over blocks, per expert: tells each block how many tokens
     in earlier chunks chose each expert.
   - Inside the block, rank tokens in order (e.g. a block-wide scan over a
     per-expert flag, or a simple ordered pass per warp).
   - Global position = earlier-chunks count + rank within block.
   Deterministic and matches the reference exactly.
3. **Stable sort by expert.** Sort token ids by expert with a stable radix sort
   (CUB `DeviceRadixSort::SortPairs`). Tokens end up grouped by expert in index
   order; position = index in sorted order - `offsets[e]`. Least code, but the
   core algorithm is a library call. Fine as a correctness cross-check.

**Decision: atomics (option 1).** Which tokens fill an over-full expert's
`cap` slots is a capacity *policy*, not a correctness property: any policy that
keeps at most `cap` tokens per expert is valid, and the number dropped (and so
the timing) is the same. Consequences we accept:

- **Checker must change for dropping cases.** `bin/moe` compares every row to
  `y.bin`, which assumes the reference's "first `cap` by index" policy, so
  `small`, `drop`, and `odd` would fail on a correct kernel. Replace the output
  check with a policy-agnostic one:
  - every *kept* token's row matches the reference computation for that token
    (`y.bin` row if the reference also kept it; otherwise recompute that
    token's expert output on the host, or dump an undropped reference with
    C = E and use its row),
  - every *dropped* token's row is all zero,
  - each expert keeps exactly `min(count_e, cap)` tokens (read back counts),
  - routing (`indices`, gate weights) is still checked exactly as now.
  `data/nodrop` keeps the exact `y.bin` comparison.
- **Nondeterministic output.** Atomic order changes run to run, so with drops
  the set of dropped tokens (and `y`) can differ between runs on the same input.
  Don't debug by diffing two runs' `y` when drops occur.
- **Comparing DP / EP / TP to single-GPU.** Exact `y` equality only holds with
  no drops. With drops, use the policy-agnostic checker on each strategy's
  output instead of diffing outputs against each other.
- **EP global cap.** Ranks still have to agree on how many slots each expert
  has left; with atomics this can be first-come-first-served at the expert's
  owner rank (after the token all-to-all) rather than an `MPI_Exscan` over
  ranks.
- **Report.** State the policy: "tokens beyond an expert's capacity are
  dropped in arbitrary (atomic) order, unlike Switch Transformer's
  first-by-position policy; drop counts are unaffected."

If debugging EP without determinism becomes painful, switch to option 2; only
the position step changes.

#### Step 4: Scatter (copy rows)
For each kept token: destination row = expert region start + position.
Copy its D values with many threads (e.g. one block per token, threads striding
across the row) so reads and writes are coalesced. Record which token sits in
each destination row for combine.

### Layout choice
- **Fixed layout (current):** expert e's region is rows `e*cap .. e*cap+cap-1`,
  empty rows are zero. Simple; combine and GEMM code stay as they are. Wastes
  GEMM work on padding: with C=E (no drops) the GEMMs process E*cap rows for
  only N real tokens (8x waste in `data/nodrop`).
- **Compact layout:** expert e's region starts at `offsets[e]` (capped counts),
  no padding. Each expert GEMM uses exactly its kept count as M (skip experts
  with zero tokens). Saves the padding work and is the layout EP needs.

Suggested path: get the new dispatch passing with the fixed layout first (only
dispatch changes), then switch to compact (dispatch + GEMM loop + combine
change together).

### How this feeds EP
- Per-expert counts, summed over the experts each rank owns = send counts for
  the counts all-to-all, then `MPI_Alltoallv`.
- With experts on a rank stored contiguously, the compact layout makes each
  destination rank's tokens one contiguous send buffer, and the offsets are the
  send displacements.
- For global capacity in EP: a rank needs, per expert, how many tokens lower
  ranks sent first (an exclusive scan across ranks, `MPI_Exscan`): the same
  two-level idea as step 3, one level up.

### Testing checklist
1. `data/nodrop` passes the exact `y.bin` check; `small`, `drop`, `odd` pass the
   policy-agnostic check (atomics drop arbitrary tokens, see Step 3). Run each
   dropping case a few times: it should pass every time even though `y` varies.
2. `make check-big` passes.
3. Edge cases to have covered: an expert with zero tokens (`drop` case has
   several), every token on one expert (s large), N not a multiple of the block
   size (`odd` case), cap smaller than any count.
4. `compute-sanitizer ./bin/moe data/odd` reports no errors.
5. Re-run the Part 1 sweep with `impl=single-scan`; compare dispatch_ms and
   total_ms against the baseline CSV. That comparison is a milestone-report
   figure.
