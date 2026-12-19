"""Every sampling run in the plan, split into shards of SHARD samples.

A task is one (job, shard) pair. Tasks are ordered by priority so that any
worker that stops early has finished the most important shards first. The
first 1,000 samples of the headline jobs are the screening runs (Gate 2).
"""
from dataclasses import replace

from samplers import SamplerConfig

SHARD = 40  # samples per shard: about 7 min on an RTX 3070 at T=1024


def _cfg(sampler, steps, **kw):
    return SamplerConfig(sampler=sampler, steps=steps, **kw)


# name -> (kind, sampler config or None for AR, total samples)
JOBS = {}


def _add(name, kind, cfg, n):
    JOBS[name] = (kind, cfg, n)


# Headline reproduction rows (paper Table 1), nucleus p = 0.9.
# ReMDM: max-capped eta=0.04 alone for T < L; loop + eta=0.02 for T >= L (paper Sec. 5).
for T in (128, 512, 1024):
    _add(f"mdlm_T{T}", "diffusion", _cfg("mdlm", T), 5000)
    _add(f"fb_T{T}", "diffusion", _cfg("fb", T), 5000)
for T in (128, 512):
    _add(f"remdm-cap_T{T}_eta0.04", "diffusion", _cfg("remdm-cap", T, eta=0.04), 5000)
_add("remdm-loop_T1024_eta0.02", "diffusion", _cfg("remdm-loop", 1024, eta=0.02), 5000)
_add("ar", "ar", None, 5000)

# Screening extras
_add("remdm-conf_T1024", "diffusion", _cfg("remdm-conf", 1024), 1000)
_add("mdlm_T1024_fp32", "diffusion", _cfg("mdlm", 1024, precision="fp32"), 1000)

# Official numerics: the official code computes top-p in bf16, where the cumsum
# stalls below p and top-p is switched off on flat distributions. These rows
# reproduce the paper's numbers; the fp64 rows above are correct top-p.
for name, cfg in (("mdlm_T128", _cfg("mdlm", 128)),
                  ("fb_T128", _cfg("fb", 128)),
                  ("remdm-cap_T128_eta0.04", _cfg("remdm-cap", 128, eta=0.04))):
    _add(name + "_bf16", "diffusion", replace(cfg, precision="bf16-official"), 5000)
for name, cfg in (("mdlm_T1024", _cfg("mdlm", 1024)),
                  ("remdm-loop_T1024_eta0.02", _cfg("remdm-loop", 1024, eta=0.02))):
    _add(name + "_bf16", "diffusion", replace(cfg, precision="bf16-official"), 5000)

# Matched-entropy sweep. Every ReMDM setting has lower entropy than MDLM at
# p = 0.9, so only MDLM with p < 0.9 can match it. T=1024 and T=128 pair MDLM
# with the headline ReMDM rows (entropy gap about 0.07 nats); T=512 pairs it
# with ReMDM-cap at several eta. p = 1.0 is a 400-sample calibration row.
# p < 0.8 was dropped: its entropy is below every ReMDM setting.
for p in (0.8, 0.85):
    _add(f"mdlm_T1024_p{p}", "diffusion", _cfg("mdlm", 1024, nucleus_p=p), 2000)
    _add(f"mdlm_T128_p{p}", "diffusion", _cfg("mdlm", 128, nucleus_p=p), 2000)
    _add(f"mdlm_T512_p{p}", "diffusion", _cfg("mdlm", 512, nucleus_p=p), 2000)
_add("mdlm_T512_p1.0", "diffusion", _cfg("mdlm", 512, nucleus_p=1.0), 400)
for eta in (0.01, 0.02, 0.03):
    _add(f"remdm-cap_T512_eta{eta}", "diffusion", _cfg("remdm-cap", 512, eta=eta), 2000)

# Longer runs
# 1,000 samples: compared with the other rows at n = 1,000 (screening scores)
_add("mdlm_T2048", "diffusion", _cfg("mdlm", 2048), 1000)
_add("remdm-loop_T2048_eta0.02", "diffusion", _cfg("remdm-loop", 2048, eta=0.02), 1000)
# MDLM at T=2048 uses about as many network passes as ReMDM-loop at T=1024;
# p=0.85 brings its entropy near ReMDM-loop's (compute- and entropy-matched).
_add("mdlm_T2048_p0.85", "diffusion", _cfg("mdlm", 2048, nucleus_p=0.85), 1000)
LONG = {"mdlm_T2048", "remdm-loop_T2048_eta0.02", "mdlm_T2048_p0.85"}

# remdm-repredict at n = 5,000 (eta = 0.02, probe every 16 steps, tau = 1).
# At T=128 the entropy-matched baselines are the MDLM p sweep (n = 2,000).
# At T=1024 repredict's entropy (about 5.01) is below remdm-loop at p = 0.9;
# the cooled loop at p = 0.85 is the entropy-matched baseline (n = 2,000).
for T in (128, 1024):
    _add(f"remdm-repredict_T{T}_eta0.02", "diffusion", _cfg("remdm-repredict", T, eta=0.02), 5000)
_add("remdm-loop_T1024_eta0.02_p0.85", "diffusion",
     _cfg("remdm-loop", 1024, eta=0.02, nucleus_p=0.85), 2000)
# At p = 1.0 repredict matches remdm-loop at p = 0.9 in entropy (n = 64 sweep:
# 5.279 against 5.283), so remdm-loop_T1024_eta0.02 is its baseline (n = 2,000).
_add("remdm-repredict_T1024_eta0.02_p1.0", "diffusion",
     _cfg("remdm-repredict", 1024, eta=0.02, nucleus_p=1.0), 2000)

# Second seed of the T=1024 headline rows (lowest priority; cut first)
for name in ("mdlm_T1024", "fb_T1024", "remdm-loop_T1024_eta0.02"):
    kind, cfg, n = JOBS[name]
    _add(name + "_s2", kind, cfg, n)


def n_shards(name):
    return -(-JOBS[name][2] // SHARD)


HEADLINE_T1024 = {"mdlm_T1024", "fb_T1024", "remdm-loop_T1024_eta0.02",
                  "remdm-conf_T1024", "mdlm_T1024_fp32"}
HEADLINE_FAST = {"mdlm_T128", "mdlm_T512", "fb_T128", "fb_T512",
                 "remdm-cap_T128_eta0.04", "remdm-cap_T512_eta0.04"}


def _tier(name, shard):
    """0: screening at T=1024, 1: screening at T<1024, 2: rest of headline + AR,
    3: official-numerics rows and entropy sweep, 4: T=2048, 5: second seed."""
    if name.endswith("_s2"):
        return 5
    if name in LONG:
        return 4
    screen = shard * SHARD < 1000
    if name in HEADLINE_T1024:
        return 0 if screen else 2
    if name in HEADLINE_FAST:
        return 1 if screen else 2
    if name == "ar":
        return 2
    return 3


def tasks():
    """All (job, shard) pairs in priority order."""
    all_tasks = [(name, s) for name in JOBS for s in range(n_shards(name))]
    return sorted(all_tasks, key=lambda js: (_tier(*js), js[1], js[0]))
