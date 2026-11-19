"""Corruption diagnostic: which signal finds wrong tokens in real text?

Replace a fraction of tokens in OWT validation blocks with tokens drawn from
the validation unigram distribution, then score every position with three
signals from mdlm-owt (higher = more suspicious) and report ROC AUC for
detecting the replaced positions:

  placed   -p(token) when the token is masked together with a random fraction
           t ~ U(0, 1) of the sequence (simulates the confidence ReMDM-conf
           stores when a token is placed with partial context)
  raw      -p(token) from the raw output at that position with nothing masked
           (untrained: the loss never touches unmasked positions)
  repredict -p(token) when a sparse random 2% of positions, including this
           one, are masked (almost full context)

  python diagnose.py --blocks 500
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from model import GPT2_VOCAB, MASK_ID, load_mdlm_owt
from sample import out_dir


@torch.no_grad()
def token_prob(model, xin, target, positions):
    """p(target at positions | xin) with SUBS (no mass on [MASK])."""
    h = model.hidden(xin)
    bi, li = positions
    logits = model.logits(h[bi, li])
    logits[:, MASK_ID] = -float("inf")
    return torch.softmax(logits, -1).gather(-1, target[bi, li][:, None]).squeeze(-1)


@torch.no_grad()
def score_by_masking(model, x, gen, frac_fn, passes):
    """Each position gets -p(token) from the first pass in which it was masked."""
    B, L = x.shape
    score = torch.full((B, L), float("nan"), device=x.device)
    for _ in range(passes):
        if not score.isnan().any():
            break
        frac = frac_fn(B)[:, None]
        m = torch.rand((B, L), device=x.device, generator=gen) < frac
        m &= score.isnan()
        if not m.any():  # this pass hit no unscored position
            continue
        p = token_prob(model, torch.where(m, MASK_ID, x), x, m.nonzero(as_tuple=True))
        score[m] = -p
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=500)
    ap.add_argument("--corrupt", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    data = np.load(out_dir() / "data" / "owt_valid_1024.npy", mmap_mode="r")
    rng = np.random.default_rng(7)
    idx = np.sort(rng.choice(len(data), args.blocks, replace=False))
    unigram = np.bincount(np.asarray(data[:2000]).ravel(), minlength=GPT2_VOCAB).astype(np.float64)
    unigram /= unigram.sum()
    model = load_mdlm_owt()
    gen = torch.Generator("cuda").manual_seed(7)

    labels, sig = [], {"placed": [], "raw": [], "repredict": []}
    for s in range(0, len(idx), args.batch_size):
        x0 = data[idx[s: s + args.batch_size]].astype(np.int64)
        corrupt = rng.random(x0.shape) < args.corrupt
        corrupt[:, [0, -1]] = False  # keep BOS/EOS
        repl = rng.choice(GPT2_VOCAB, size=x0.shape, p=unigram)
        corrupt &= repl != x0
        x = torch.from_numpy(np.where(corrupt, repl, x0)).cuda()
        B, L = x.shape

        everywhere = torch.ones((B, L), dtype=torch.bool, device=x.device).nonzero(as_tuple=True)
        raw = -token_prob(model, x, x, everywhere).view(B, L)
        placed = score_by_masking(
            model, x, gen, lambda b: torch.rand(b, device="cuda", generator=gen), passes=12)
        repredict = score_by_masking(
            model, x, gen, lambda b: torch.full((b,), 0.02, device="cuda"), passes=300)

        keep = torch.ones((B, L), dtype=torch.bool)
        keep[:, [0, -1]] = False
        for name, v in (("placed", placed), ("raw", raw), ("repredict", repredict)):
            sig[name].append(v.cpu()[keep])
        labels.append(torch.from_numpy(corrupt)[keep])
        print(f"{s + B}/{len(idx)} blocks", flush=True)

    y = torch.cat(labels).numpy()
    result = {"blocks": args.blocks, "corrupt_frac": args.corrupt, "n_tokens": int(len(y))}
    for name, chunks in sig.items():
        v = torch.cat(chunks).numpy()
        ok = ~np.isnan(v)  # positions never masked in the pass budget are dropped
        result[name] = {"auroc": float(roc_auc_score(y[ok], v[ok])), "coverage": float(ok.mean())}
    print(json.dumps(result, indent=2))
    dst = out_dir() / "scores" / "diagnostic.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
