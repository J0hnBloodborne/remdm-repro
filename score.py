"""Score finished sampling jobs: generative perplexity, entropy, MAUVE.

Follows the official remdm main.py / diffusion.py evaluation:
* text = GPT-2 decode of all 1,024 tokens (including <|endoftext|>)
* entropy = unigram entropy (nats) of each sample's token ids, averaged
* Gen PPL = corpus-level perplexity under GPT-2 Large, texts re-tokenized and
  truncated to 1,024; counts non-EOS tokens plus the first EOS
* MAUVE = mauve.compute_mauve with default settings (GPT-2 Large features,
  max_text_length 1024) against the same number of random OWT validation
  blocks. We repeat the k-means step with several seeds and report mean/std.

GPT-2 Large features are cached per job, so rescoring is cheap.

  python score.py                 # every job with at least --min shards
  python score.py --jobs mdlm_T1024 remdm-loop_T1024_eta0.02
  python score.py --max-shards 25   # screening: first 1,000 samples of each job
"""
import argparse
import gc
import csv
import json

import numpy as np
import torch

import jobs
from sample import out_dir, shard_path

N_HUMAN = 5000
MAUVE_SEEDS = (25, 26, 27)  # 25 is the mauve default


def load_job(job, max_shards=None):
    toks, nfe = [], []
    for s in range(min(jobs.n_shards(job), max_shards or jobs.n_shards(job))):
        p = shard_path(job, s)
        if p.exists():
            d = torch.load(p, weights_only=False)
            toks.append(d["tokens"])
            nfe.append(d["nfe"])
    if not toks:
        return None, None
    return torch.cat(toks), torch.cat(nfe)


def entropies(tokens):
    out = []
    for row in tokens:
        counts = torch.unique(row, return_counts=True)[1].float()
        out.append(torch.special.entr(counts / counts.sum()).sum().item())
    return out


@torch.no_grad()
def gen_ppl(texts, model, tok, batch_size=1):
    # Batch size 1: at 2, GPT-2 Large spills out of an 8 GB card shared with the
    # desktop and runs about 5 times slower. Batching does not change the value.
    eos = tok.eos_token_id
    enc = [tok(t, truncation=True, max_length=1024)["input_ids"] for t in texts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    nll_sum, count = 0.0, 0
    for s in range(0, len(order), batch_size):
        group = [enc[i] for i in order[s: s + batch_size]]
        for L in sorted(set(map(len, group))):  # equal lengths only: no padding
            x = torch.tensor([g for g in group if len(g) == L], device="cuda")
            logits = model(x).logits.float()
            nll = torch.nn.functional.cross_entropy(
                logits[:, :-1].transpose(1, 2), x[:, 1:], reduction="none")
            first_eos = (x == eos).cumsum(-1) == 1
            mask = (first_eos | (x != eos))[:, 1:]
            nll_sum += (nll * mask).sum().item()
            count += mask.sum().item()
    return float(np.exp(nll_sum / count))


def features(texts, name):
    """GPT-2 Large MAUVE features, cached on disk."""
    from mauve.compute_mauve import get_features_from_input
    path = out_dir() / "scores" / "features" / f"{name}.npy"
    if path.exists():
        cached = np.load(path)
        if len(cached) >= len(texts):
            return cached[: len(texts)]
    path.parent.mkdir(parents=True, exist_ok=True)
    feats = get_features_from_input(None, None, texts, "gpt2-large", 1024, 0, name, batch_size=2)
    np.save(path, feats)
    return feats


def human_texts(tok, n):
    data = np.load(out_dir() / "data" / "owt_valid_1024.npy", mmap_mode="r")
    idx = np.random.default_rng(1).choice(len(data), N_HUMAN, replace=False)[:n]
    return tok.batch_decode(data[np.sort(idx)].astype(np.int64))


def main():
    import mauve
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="*")
    ap.add_argument("--min", type=int, default=25, help="minimum shards (25 = 1,000 samples)")
    ap.add_argument("--human", type=int, default=N_HUMAN, help="reference texts (pipeline tests only)")
    ap.add_argument("--max-shards", type=int, help="use only the first N shards of each job")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("gpt2")

    # Two phases, so only one GPT-2 Large is on the GPU at a time. With both the
    # perplexity model and MAUVE's featurizer loaded, an 8 GB card spills into
    # system memory and runs several times slower.
    eval_model = None  # loaded only if some job has no cached perplexity
    rows, texts_by_job = [], {}
    for job in args.jobs or jobs.JOBS:
        tokens, nfe = load_job(job, args.max_shards)
        if tokens is None or len(tokens) < args.min * jobs.SHARD:
            continue
        texts = tok.batch_decode(tokens.long())
        cache = out_dir() / "scores" / "ppl" / f"{job}_n{len(tokens)}.json"  # a stopped run resumes here
        if cache.exists():
            row = json.loads(cache.read_text())
        else:
            if eval_model is None:
                eval_model = AutoModelForCausalLM.from_pretrained("gpt2-large").cuda().eval()
            row = {"job": job, "n": len(tokens), "nfe": float(nfe.float().mean()),
                   "entropy": float(np.mean(entropies(tokens))), "gen_ppl": gen_ppl(texts, eval_model, tok)}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(row))
        rows.append(row)
        texts_by_job[job] = texts
        print(json.dumps(row), flush=True)
    del eval_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"GPU memory still allocated before MAUVE: {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    p_feats = features(human_texts(tok, args.human), f"human_owt_valid_n{args.human}")
    for row in rows:
        n = min(row["n"], len(p_feats))
        q_feats = features(texts_by_job[row["job"]][:n], f"{row['job']}_n{n}")
        gc.collect()
        torch.cuda.empty_cache()
        scores = [mauve.compute_mauve(p_features=p_feats[:n], q_features=q_feats, seed=s).mauve
                  for s in MAUVE_SEEDS]
        row.update(n=n, mauve=float(np.mean(scores)), mauve_std=float(np.std(scores)), mauve_seeds=scores)
        print(json.dumps(row), flush=True)

    dst = out_dir() / "scores" / (f"summary_first{args.max_shards}.csv" if args.max_shards else "summary.csv")
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", dst)


if __name__ == "__main__":
    main()
