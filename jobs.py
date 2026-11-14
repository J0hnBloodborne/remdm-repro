"""Every sampling run in the plan, split into shards of SHARD samples.

A task is one (job, shard) pair. Tasks are ordered by priority so that any
worker that stops early has finished the most important shards first. The
first 1,000 samples of the headline jobs are the screening runs (Gate 2).
"""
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

# Longer runs
_add("mdlm_T2048", "diffusion", _cfg("mdlm", 2048), 2000)
_add("remdm-loop_T2048_eta0.02", "diffusion", _cfg("remdm-loop", 2048, eta=0.02), 2000)

# Matched-entropy sweep at T=512 (p=0.9 MDLM and eta=0.04 ReMDM are headline jobs)
for p in (0.8, 0.85, 0.95, 1.0):
    _add(f"mdlm_T512_p{p}", "diffusion", _cfg("mdlm", 512, nucleus_p=p), 2000)
for eta in (0.01, 0.02, 0.08, 0.16):
    _add(f"remdm-cap_T512_eta{eta}", "diffusion", _cfg("remdm-cap", 512, eta=eta), 2000)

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
    3: long runs and entropy sweep, 4: second seed."""
    if name.endswith("_s2"):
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
