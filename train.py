"""Train a small MDLM on TinyStories. Resumable: stop and rerun at any time.

  python train.py --name ts_cont                        # continuous time (SUBS)
  python train.py --name ts_disc --T 1000               # discrete time, SUBS
  python train.py --name ts_disc_nocarry --T 1000 --no-carry-over
  python train.py --name ts_cont --sample 16            # samples from the EMA model

State is saved to <out>/train/<name>/last.pt every --save-min minutes and at
the end. The batch at step k depends only on (seed, k), so a resumed run sees
the same data as an uninterrupted one.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from diffusion import mdlm_loss
from model import DiT, autocast_dtype
from sample import out_dir

MASK = 1  # [MASK] id in the TinyStories tokenizer
VOCAB = 8192


def build_model():
    return DiT(vocab=VOCAB, dim=512, n_blocks=8, n_heads=8, cond_dim=128, dropout=0.1)


class EMA:
    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.shadow = [p.detach().clone() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(self.shadow, [p.detach() for p in model.parameters()], 1 - d)

    @torch.no_grad()
    def swap(self, model):
        for p, s in zip(model.parameters(), self.shadow):
            tmp = p.detach().clone()
            p.copy_(s)
            s.copy_(tmp)


def batch_at(data, step, batch, seed):
    rng = np.random.default_rng([seed, step])
    idx = np.sort(rng.integers(0, len(data), batch))
    return torch.from_numpy(data[idx].astype(np.int64)).cuda(non_blocking=True)


@torch.no_grad()
def validate(model, valid, args, n_blocks=1024):
    model.eval()
    gen = torch.Generator("cuda").manual_seed(0)
    tot = 0.0
    for s in range(0, n_blocks, args.batch):
        x0 = torch.from_numpy(valid[s: s + args.batch].astype(np.int64)).cuda()
        tot += mdlm_loss(model, x0, args.T, not args.no_carry_over, MASK, gen).sum().item()
    model.train()
    return tot / (n_blocks * valid.shape[1])


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(args):
    run = out_dir() / "train" / args.name
    run.mkdir(parents=True, exist_ok=True)
    data = np.load(out_dir() / "data" / "tinystories_train_256.npy", mmap_mode="r")
    valid = np.load(out_dir() / "data" / "tinystories_valid_256.npy", mmap_mode="r")
    torch.manual_seed(args.seed)
    model = build_model().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=autocast_dtype() == torch.float16)
    ema = EMA(model, args.ema)
    step, elapsed = 0, 0.0
    ckpt = run / "last.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        ema.shadow, ema.n = st["ema"], st["ema_n"]
        step, elapsed = st["step"], st["elapsed"]
        print(f"resumed at step {step}")
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))
    log = open(run / "log.jsonl", "a")
    gen = torch.Generator("cuda")

    def state():
        return {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "ema": ema.shadow, "ema_n": ema.n, "step": step, "elapsed": elapsed, "args": vars(args)}

    model.train()
    t_last_save = t_log = time.time()
    while step < args.steps:
        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        x0 = batch_at(data, step, args.batch, args.seed)
        gen.manual_seed(args.seed * 1_000_003 + step)
        loss = mdlm_loss(model, x0, args.T, not args.no_carry_over, MASK, gen).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model)
        step += 1

        if step % 100 == 0:
            now = time.time()
            elapsed += now - t_log
            tps = 100 * args.batch * x0.shape[1] / (now - t_log)
            t_log = now
            rec = {"step": step, "loss": loss.item(), "lr": lr, "tok_per_s": round(tps), "hours": elapsed / 3600}
            if step % args.val_every == 0 or step == args.steps:
                ema.swap(model)
                nelbo = validate(model, valid, args)
                ema.swap(model)
                rec.update(val_nelbo=nelbo, val_ppl=math.exp(nelbo))
                t_log = time.time()
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if time.time() - t_last_save > args.save_min * 60 or step == args.steps:
            save(ckpt, state())
            t_last_save = time.time()
    print("done")


@torch.no_grad()
def sample_text(args):
    from tokenizers import Tokenizer
    from samplers import SamplerConfig, sample
    st = torch.load(out_dir() / "train" / args.name / "last.pt", map_location="cuda", weights_only=False)
    model = build_model().cuda()
    model.load_state_dict(st["model"])
    with torch.no_grad():
        for p, s in zip(model.parameters(), st["ema"]):
            p.copy_(s)
    model.eval()
    tok = Tokenizer.from_file(str(out_dir() / "data" / "tinystories_bpe8k.json"))
    cfg = SamplerConfig("mdlm", 256, length=256, nucleus_p=1.0)
    x, _ = sample(model, cfg, args.sample, torch.Generator("cuda").manual_seed(0), mask_id=MASK)
    for row in x.tolist():
        print(tok.decode(row).replace("<|endoftext|>", "\n---\n"), "\n=====")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--T", type=int, default=0)
    ap.add_argument("--no-carry-over", action="store_true")
    ap.add_argument("--steps", type=int, default=45_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=2500)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-min", type=float, default=10)
    ap.add_argument("--sample", type=int, default=0, help="print N samples instead of training")
    args = ap.parse_args()
    sample_text(args) if args.sample else train(args)


if __name__ == "__main__":
    main()
