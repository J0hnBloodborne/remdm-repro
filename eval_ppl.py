"""Gate 1: NELBO perplexity of mdlm-owt on OpenWebText validation blocks.

Published value: <= 23.21 (MDLM paper, OWT). Each block gets one antithetic
time sample per pass, as in the official validation loop.

  python eval_ppl.py --blocks 2048 --passes 2
"""
import argparse
import math

import numpy as np
import torch

from diffusion import EPS, q_xt, sample_t
from model import MASK_ID, load_mdlm_owt
from sample import out_dir


@torch.no_grad()
def nelbo_sum(model, x0, gen):
    """Sum of the continuous-time NELBO over all tokens in x0 (B, L)."""
    t = sample_t(x0.shape[0], x0.device, gen)
    sigma = -torch.log1p(-(1 - EPS) * t)
    weight = (1 - EPS) / (1 - (1 - EPS) * t) / torch.expm1(sigma)  # dsigma / expm1(sigma)
    xt = q_xt(x0, (1 - torch.exp(-sigma))[:, None], MASK_ID, gen)
    h = model.hidden(xt)
    bi, li = (xt == MASK_ID).nonzero(as_tuple=True)
    total = 0.0
    for s in range(0, len(bi), 4096):  # chunk the vocab projection
        b, l = bi[s: s + 4096], li[s: s + 4096]
        logits = model.logits(h[b, l])
        logits[:, MASK_ID] = -float("inf")
        logp = torch.log_softmax(logits, -1).gather(-1, x0[b, l][:, None]).squeeze(-1)
        total += (-logp * weight[b]).sum().item()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=2048)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    data = np.load(out_dir() / "data" / "owt_valid_1024.npy")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(data), args.blocks, replace=False))
    model = load_mdlm_owt()
    gen = torch.Generator("cuda").manual_seed(0)
    per_pass = []
    for p in range(args.passes):
        tot, ntok = 0.0, 0
        for s in range(0, len(idx), args.batch_size):
            x0 = torch.from_numpy(data[idx[s: s + args.batch_size]].astype(np.int64)).cuda()
            tot += nelbo_sum(model, x0, gen)
            ntok += x0.numel()
        per_pass.append(tot / ntok)
        print(f"pass {p}: ppl {math.exp(per_pass[-1]):.2f}", flush=True)
    print(f"NELBO ppl over {args.blocks} blocks x {args.passes} passes: "
          f"{math.exp(sum(per_pass) / len(per_pass)):.2f} (published <= 23.21)")


if __name__ == "__main__":
    main()
