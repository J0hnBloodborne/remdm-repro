"""Corruption diagnostic: which signal finds wrong tokens in real text?

Replace a fraction of tokens in validation blocks with tokens drawn from the
validation unigram distribution, then score every position with three
signals from a checkpoint (higher = more suspicious) and report ROC AUC for
detecting the replaced positions:

  placed   -p(token) when the token is masked together with a random fraction
           t ~ U(0, 1) of the sequence (simulates the confidence ReMDM-conf
           stores when a token is placed with partial context)
  raw      -p(token) from the raw output at that position with nothing masked
           (untrained: the loss never touches unmasked positions)
  repredict -p(token) when a sparse random 2% of positions, including this
           one, are masked (almost full context)

  python diagnose.py --blocks 500
  python diagnose.py --checkpoint runs/train/ts_cont --data runs/data/tinystories_valid_256.npy
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from model import GPT2_VOCAB, MASK_ID, load_checkpoint
from sample import out_dir


@torch.no_grad()
def token_prob(model, xin, target, positions, mask_id=MASK_ID, vocab_size=None):
    """p(target at positions | xin) with SUBS (no mass on [MASK])."""
    h = model.hidden(xin)
    bi, li = positions
    logits = model.logits(h[bi, li])
    logits[:, mask_id] = -float("inf")
    return torch.softmax(logits, -1).gather(-1, target[bi, li][:, None]).squeeze(-1)


@torch.no_grad()
def score_by_masking(model, x, gen, frac_fn, passes, mask_id=MASK_ID, vocab_size=None):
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
        p = token_prob(model, torch.where(m, mask_id, x), x,
                       m.nonzero(as_tuple=True), mask_id=mask_id)
        score[m] = -p
    return score


@torch.no_grad()
def score_raw(model, x, mask_id=MASK_ID, vocab_size=None):
    """-p(token) at every position with nothing masked."""
    B, L = x.shape
    positions = torch.ones((B, L), dtype=torch.bool, device=x.device).nonzero(as_tuple=True)
    return -token_prob(model, x, x, positions, mask_id=mask_id).view(B, L)


@torch.no_grad()
def score_placed(model, x, gen, mask_id=MASK_ID, vocab_size=None, passes=12):
    """-p(token) when the token is masked with a random fraction of the sequence."""
    return score_by_masking(
        model, x, gen,
        lambda b: torch.rand(b, device=x.device, generator=gen),
        passes=passes, mask_id=mask_id, vocab_size=vocab_size)


@torch.no_grad()
def score_repredict(model, x, gen, mask_id=MASK_ID, vocab_size=None,
                    frac=0.02, passes=300):
    """-p(token) when a sparse random fraction of positions is masked."""
    return score_by_masking(
        model, x, gen,
        lambda b: torch.full((b,), frac, device=x.device),
        passes=passes, mask_id=mask_id, vocab_size=vocab_size)


def unigram_distribution(data, vocab_size=GPT2_VOCAB, mask_id=MASK_ID, n_blocks=2000):
    """Unigram probabilities over valid non-mask tokens present in the data."""
    flat = np.asarray(data[:n_blocks]).ravel().astype(np.int64)
    flat = flat[(flat >= 0) & (flat < vocab_size) & (flat != mask_id)]
    counts = np.bincount(flat, minlength=vocab_size).astype(np.float64)
    if 0 <= mask_id < len(counts):
        counts[mask_id] = 0.0
    total = counts.sum()
    if total <= 0:
        counts[:] = 1.0
        if 0 <= mask_id < len(counts):
            counts[mask_id] = 0.0
        total = counts.sum()
    return counts / total


def corrupt(x0, rng, unigram, frac, vocab_size=GPT2_VOCAB, mask_id=MASK_ID):
    """Corrupt interior tokens with draws from the valid-token unigram.

    Returns (corrupted_tokens, corrupt_mask).
    """
    x0 = np.asarray(x0)
    corrupt_mask = rng.random(x0.shape) < frac
    corrupt_mask[:, [0, -1]] = False  # keep BOS/EOS
    repl = rng.choice(vocab_size, size=x0.shape, p=np.asarray(unigram, dtype=np.float64))
    corrupt_mask &= repl != x0
    corrupt_mask &= repl != mask_id
    return np.where(corrupt_mask, repl, x0), corrupt_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=500)
    ap.add_argument("--corrupt", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--checkpoint", default="mdlm-owt")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--data", default="runs/data/owt_valid_1024.npy")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_path = Path(args.data)
    if args.data == "runs/data/owt_valid_1024.npy":
        data_path = out_dir() / "data" / "owt_valid_1024.npy"
    data = np.load(data_path, mmap_mode="r")
    rng = np.random.default_rng(7)
    idx = np.sort(rng.choice(len(data), args.blocks, replace=False))

    model, meta = load_checkpoint(args.checkpoint, device=device, use_ema=not args.no_ema)
    mask_id = int(meta["mask_id"])
    vocab_size = int(meta["vocab_size"])
    unigram = unigram_distribution(data, vocab_size=vocab_size, mask_id=mask_id)
    gen = torch.Generator(device).manual_seed(7)

    labels, sig = [], {"placed": [], "raw": [], "repredict": []}
    for s in range(0, len(idx), args.batch_size):
        x0 = np.asarray(data[idx[s: s + args.batch_size]], dtype=np.int64)
        x_np, corrupt_mask = corrupt(
            x0, rng, unigram, args.corrupt, vocab_size=vocab_size, mask_id=mask_id)
        x = torch.from_numpy(x_np).to(device)
        B, L = x.shape

        raw = score_raw(model, x, mask_id=mask_id, vocab_size=vocab_size)
        placed = score_placed(model, x, gen, mask_id=mask_id, vocab_size=vocab_size)
        repredict = score_repredict(model, x, gen, mask_id=mask_id, vocab_size=vocab_size)

        keep = torch.ones((B, L), dtype=torch.bool)
        keep[:, [0, -1]] = False
        for name, v in (("placed", placed), ("raw", raw), ("repredict", repredict)):
            sig[name].append(v.cpu()[keep])
        labels.append(torch.from_numpy(corrupt_mask)[keep])
        print(f"{s + B}/{len(idx)} blocks", flush=True)

    y = torch.cat(labels).numpy()
    result = {"blocks": args.blocks, "corrupt_frac": args.corrupt, "n_tokens": int(len(y))}
    for name, chunks in sig.items():
        v = torch.cat(chunks).numpy()
        ok = ~np.isnan(v)  # positions never masked in the pass budget are dropped
        result[name] = {"auroc": float(roc_auc_score(y[ok], v[ok])), "coverage": float(ok.mean())}
    print(json.dumps(result, indent=2))
    dst = Path(args.out) if args.out else out_dir() / "scores" / "diagnostic.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
