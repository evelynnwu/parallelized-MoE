import argparse
import math
import os

import torch
import torch.nn.functional as F

# Global Constants (defaults reproduce data/small; override on the command line)

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="data/small", help="directory for config.txt and .bin files")
parser.add_argument("--N", type=int, default=512, help="tokens in the batch")
parser.add_argument("--d_model", type=int, default=64, help="token embedding size")
parser.add_argument("--d_ff", type=int, default=None, help="hidden size of each expert (default 4 * d_model)")
parser.add_argument("--E", type=int, default=8, help="number of experts")
parser.add_argument("--C", type=float, default=1.25, help="capacity factor")
parser.add_argument("--k_hot", type=int, default=1, help="we bias the first k_hot experts to take on more tokens")
parser.add_argument("--s", type=float, default=1, help="skew knob, added to the router bias of the hot experts")
parser.add_argument("--seed", type=int, default=15418)
args = parser.parse_args()

seed = args.seed
torch.manual_seed(seed)

N = args.N
d_model = args.d_model
d_ff = args.d_ff or 4 * d_model
E = args.E
C = args.C
k_hot = args.k_hot
s = args.s

# Plain tensors (no nn.Linear) so these exact weights can be dumped for the C++ side.
# Dividing by sqrt(fan_in) keeps activations around size 1 (matters for FP16).
# x, W1, W2 are rounded to FP16 (then kept as FP32 here) so the reference sees exactly
# the values the GPU will load; the router (Wg, b) stays FP32 on both sides.
x = torch.randn(N, d_model).half().float()
Wg = torch.randn(d_model, E) / math.sqrt(d_model)
b = torch.zeros(E)
b[:k_hot] += s

W1 = (torch.randn(E, d_model, d_ff) / math.sqrt(d_model)).half().float()
W2 = (torch.randn(E, d_ff, d_model) / math.sqrt(d_ff)).half().float()


def moe_forward(x, Wg, b, W1, W2, C):
    # x: (N, d_model), one row per token
    N, E = x.shape[0], W1.shape[0]
    router_probs = F.softmax(x @ Wg + b, dim=-1)  # (N, E), for each token a probability distribution over experts
    weights, indices = router_probs.max(dim=-1)   # (N,), (N,): the weight (i.e. confidence) of our top expert, and the index of the chosen expert
    cap = math.ceil(C * N / E)                    # max tokens per expert

    output = torch.zeros_like(x)              # dropped tokens stay 0
    for expert_id in range(E):
        relevant_token_ids = torch.where(indices == expert_id)[0]  # if mask is (True, True, False, True) --> tensor([0, 1, 3])
        relevant_token_ids = relevant_token_ids[:cap]              # keep the first `cap` tokens by index, drop the rest
        relevant_tokens = x[relevant_token_ids]                    # (n_kept, d_model)
        expert_output = F.gelu(relevant_tokens @ W1[expert_id]) @ W2[expert_id]
        output[relevant_token_ids] = expert_output * weights[relevant_token_ids, None]

    return output, indices, weights


def moe_forward_slow(x, Wg, b, W1, W2, C):
    # Same layer, written as literally as possible: one token at a time, in index
    # order, so "first cap tokens per expert are kept" is just a counter.
    N, E = x.shape[0], W1.shape[0]
    cap = math.ceil(C * N / E)
    used = [0] * E                       # slots each expert has filled so far
    output = torch.zeros_like(x)
    for t in range(N):
        probs = F.softmax(x[t] @ Wg + b, dim=-1)
        e = int(probs.argmax())
        if used[e] < cap:
            used[e] += 1
            output[t] = probs[e] * (F.gelu(x[t] @ W1[e]) @ W2[e])
        # else: dropped, stays 0
    return output


def check(x, Wg, b, W1, W2, C):
    N, E = x.shape[0], W1.shape[0]

    # 1. Batched and token-by-token versions agree.
    y_fast, _, _ = moe_forward(x, Wg, b, W1, W2, C)
    y_slow = moe_forward_slow(x, Wg, b, W1, W2, C)
    max_diff = (y_fast - y_slow).abs().max().item()
    assert torch.allclose(y_fast, y_slow, rtol=1e-4, atol=1e-5), f"fast and slow disagree (max diff {max_diff:.2e})"

    # 2. With C = E, cap = N, so no token can be dropped: every output row is non-zero.
    y_big, _, _ = moe_forward(x, Wg, b, W1, W2, C=E)
    assert (y_big.abs().sum(dim=1) > 0).all(), "tokens dropped with unlimited capacity"

    # 3. With a tight capacity, the number of all-zero rows equals the predicted drop count.
    C_small = 0.5
    y_small, idx, _ = moe_forward(x, Wg, b, W1, W2, C_small)
    cap = math.ceil(C_small * N / E)
    expected = (torch.bincount(idx, minlength=E) - cap).clamp(min=0).sum().item()
    actual = (y_small.abs().sum(dim=1) == 0).sum().item()
    assert actual == expected, f"dropped {actual} tokens, expected {expected}"

    print(f"reference self-checks: PASS (fast vs slow max diff {max_diff:.2e}, {expected} drops at C={C_small})")


def dump(out_dir, y, indices, weights):
    # Raw row-major binaries with no header, read by src/dataio.cpp. FP16 files hold
    # IEEE half bits, the same layout as CUDA's __half.
    os.makedirs(out_dir, exist_ok=True)
    cap = math.ceil(C * N / E)

    def save(name, t):
        t.contiguous().numpy().tofile(os.path.join(out_dir, name))

    save("x.bin", x.half())             # [N, d_model]        fp16
    save("Wg.bin", Wg)                  # [d_model, E]        fp32
    save("b.bin", b)                    # [E]                 fp32
    save("W1.bin", W1.half())           # [E, d_model, d_ff]  fp16
    save("W2.bin", W2.half())           # [E, d_ff, d_model]  fp16
    save("indices.bin", indices.int())  # [N]                 int32, expected expert per token
    save("weights.bin", weights)        # [N]                 fp32,  expected gate weight
    save("y.bin", y)                    # [N, d_model]        fp32,  expected output

    # config.txt goes last: make uses it as the "data is complete" marker, so a
    # failed run must not leave it behind.
    with open(os.path.join(out_dir, "config.txt"), "w") as f:
        f.write(f"N {N}\nd_model {d_model}\nd_ff {d_ff}\nE {E}\nC {C}\ncap {cap}\n")
        f.write(f"seed {seed}\nk_hot {k_hot}\ns {s}\n")  # informational only
    print(f"wrote reference data to {out_dir}/")


if __name__ == "__main__":
    check(x, Wg, b, W1, W2, C)

    y, indices, weights = moe_forward(x, Wg, b, W1, W2, C)

    cap = math.ceil(C * N / E)
    counts = torch.bincount(indices, minlength=E)  # where the router sent tokens, before capacity
    kept = counts.clamp(max=cap)                   # what each expert actually processed
    dropped = (counts - cap).clamp(min=0).sum().item()
    print(f"N={N} d_model={d_model} d_ff={d_ff} E={E} C={C} cap={cap} k_hot={k_hot} s={s}")
    print(f"routed per expert:    {counts.tolist()}")
    print(f"processed per expert: {kept.tolist()}")
    print(f"imbalance rho = {counts.max().item() / (N / E):.2f}, dropped {dropped}/{N} ({dropped / N:.1%})")

    dump(args.out, y, indices, weights)
