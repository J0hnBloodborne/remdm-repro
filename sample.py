"""Sampling worker. Run it on any GPU; stop it at any time.

Each shard (SHARD samples of one job) is written atomically to
<out>/samples/<job>/shard_XXXXX.pt. Finished shards are skipped, so a worker
can be killed and restarted. To split work across machines without shared
storage, give each machine a different --worker k/n; later copy all
<out>/samples folders into one place.

  python sample.py                       # all tasks, priority order
  python sample.py --worker 1/3          # every third task, offset 1
  python sample.py --only mdlm_T1024     # one job
  python sample.py --skip ar             # leave a job to another device
  python sample.py --max-minutes 690     # stop before a 12 h session limit
  python sample.py --status              # progress per job
"""
import argparse
import os
import socket
import time
import zlib
from pathlib import Path

import torch

import jobs
from model import load_lightning_ckpt, load_mdlm_owt
from samplers import sample, sample_ar

AR_CKPT_ID = "1VMOpXfIg2bKede2N7Ot06jOcvSZuBBEl"  # ar.ckpt, MDLM authors' Drive


def out_dir():
    return Path(os.environ.get("REMDM_OUT", Path(__file__).parent / "runs"))


def shard_path(job, shard):
    return out_dir() / "samples" / job / f"shard_{shard:05d}.pt"


def ar_ckpt_path():
    path = Path(os.environ.get("REMDM_AR_CKPT", out_dir() / "ckpt" / "ar.ckpt"))
    if not path.exists():
        import gdown
        path.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=AR_CKPT_ID, output=str(path), quiet=False)
    return path


def status():
    for name in jobs.JOBS:
        done = sum(shard_path(name, s).exists() for s in range(jobs.n_shards(name)))
        print(f"{name:32s} {done:4d}/{jobs.n_shards(name)} shards")


def run_shard(models, job, shard, batch_size, device):
    kind, cfg, n_total = jobs.JOBS[job]
    n = min(jobs.SHARD, n_total - shard * jobs.SHARD)
    seed = zlib.crc32(f"{job}/{shard}".encode())
    gen = torch.Generator(device=device).manual_seed(seed)
    toks, nfes = [], []
    t0 = time.time()
    for start in range(0, n, batch_size):
        b = min(batch_size, n - start)
        if kind == "ar":
            if "ar" not in models:
                models["ar"] = load_lightning_ckpt(ar_ckpt_path(), causal=True, device=device)
            x = sample_ar(models["ar"], b, gen, device=device)
            nfe = torch.full((b,), x.shape[1] - 2)
        else:
            if "mdlm" not in models:
                models["mdlm"] = load_mdlm_owt(device)
            x, nfe = sample(models["mdlm"], cfg, b, gen, device=device)
        toks.append(x.to(torch.int32).cpu())
        nfes.append(nfe.cpu())
    path = shard_path(job, shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"tokens": torch.cat(toks), "nfe": torch.cat(nfes), "seed": seed,
                "config": cfg.__dict__ if cfg else "ar", "seconds": time.time() - t0,
                "host": socket.gethostname(), "gpu": torch.cuda.get_device_name()}, tmp)
    os.replace(tmp, path)
    return time.time() - t0


def supervise(argv, max_restarts=50):
    """Rerun the worker in a fresh process if it crashes (a CUDA fault kills
    the context; only the shard in progress is lost)."""
    import subprocess
    import sys
    for attempt in range(max_restarts + 1):
        code = subprocess.call([sys.executable, __file__, "--no-supervise", *argv])
        if code == 0:
            return
        print(f"worker exited with code {code}; restart {attempt + 1}/{max_restarts}", flush=True)
        time.sleep(10)


def main():
    import sys
    if "--no-supervise" not in sys.argv and "--status" not in sys.argv:
        return supervise(sys.argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-supervise", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker", default="0/1", help="k/n: take task i when i %% n == k")
    ap.add_argument("--only", nargs="*", help="restrict to these jobs")
    ap.add_argument("--skip", nargs="*", default=[], help="leave these jobs to another device")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=float("inf"))
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.status:
        return status()

    k, n = map(int, args.worker.split("/"))
    device = "cuda"
    todo = [(j, s) for i, (j, s) in enumerate(jobs.tasks())
            if i % n == k and (not args.only or j in args.only) and j not in args.skip]
    deadline = time.time() + args.max_minutes * 60
    models, last = {}, None
    for job, shard in todo:
        path = shard_path(job, shard)
        if path.exists() or claimed(path):
            continue
        if last is not None and time.time() + 1.2 * last > deadline:
            print("stopping before the time limit")
            break
        claim(path)
        last = run_shard(models, job, shard, args.batch_size, device)
        path.with_suffix(".claim").unlink(missing_ok=True)
        print(f"{job} shard {shard} done in {last / 60:.1f} min", flush=True)
    status()


CLAIM_HOURS = 2  # a claim older than this is treated as abandoned


def claimed(path):
    """True if another worker on shared storage is running this shard."""
    c = path.with_suffix(".claim")
    return c.exists() and time.time() - c.stat().st_mtime < CLAIM_HOURS * 3600


def claim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".claim").write_text(socket.gethostname())


if __name__ == "__main__":
    main()
