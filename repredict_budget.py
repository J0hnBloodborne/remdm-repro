"""Measure remdm-repredict internals on mdlm-owt at T=128 (python repredict_budget.py).

1. Expected remasks per phase-2 step after clipping vs the uniform budget sigma * N_elig.
2. Draft surprisal vs refreshed (probe) surprisal at the same probed positions.
3. Masked-fraction trajectory of remdm-loop vs remdm-repredict.
"""
import numpy as np
import torch

import samplers
from model import load_mdlm_owt
from samplers import SamplerConfig, sample

torch.backends.cuda.matmul.allow_tf32 = True
model = load_mdlm_owt("cuda").eval()

budget_rows = []
orig_probs = samplers._repredict_remask_probs


def probs(conf, eligible, sigma, temp):
    sig = orig_probs(conf, eligible, sigma, temp)
    n = eligible.sum(-1).double()
    budget_rows.append(((sigma * n).mean().item(), sig.double().sum(-1).mean().item(),
                        (sig >= 1).sum(-1).double().mean().item()))
    return sig


surp_pairs = []
orig_refresh = samplers._repredict_refresh


def refresh(model_, x, conf, eligible, frac, generator, mask_id, nfe=None):
    before = conf.clone()
    out = orig_refresh(model_, x, conf, eligible, frac, generator, mask_id, nfe)
    changed = (conf != before) & eligible & torch.isfinite(before)
    surp_pairs.append((before[changed].cpu().numpy(), conf[changed].cpu().numpy()))
    return out


samplers._repredict_remask_probs = probs
samplers._repredict_refresh = refresh

traces = {}
for name in ("remdm-loop", "remdm-repredict"):
    cfg = SamplerConfig(sampler=name, steps=128, eta=0.02)
    g = torch.Generator("cuda").manual_seed(0)
    tr = []
    for _ in range(2):
        t = []
        sample(model, cfg, 8, g, trace=t)
        tr.append([m for _, m in t])
    traces[name] = np.mean(tr, 0)

b = np.array(budget_rows)
print(f"phase-2 steps logged: {len(b)}")
print(f"uniform budget per step (mean): {b[:, 0].mean():.2f} remasks")
print(f"expected after clipping (mean): {b[:, 1].mean():.2f} remasks "
      f"({b[:, 1].sum() / b[:, 0].sum():.1%} of budget)")
print(f"positions clipped at p=1 per step (mean): {b[:, 2].mean():.2f}")
d = np.concatenate([p[0] for p in surp_pairs]) if surp_pairs else np.array([])
r = np.concatenate([p[1] for p in surp_pairs]) if surp_pairs else np.array([])
if d.size:
    print(f"probed positions: {d.size}; draft surprisal mean {d.mean():.3f}, "
          f"probe surprisal mean {r.mean():.3f}; probe > draft at {np.mean(r > d):.1%}")
for name, m in traces.items():
    idx = [0, 31, 63, 95, 120, 127]
    print(name, "masked fraction at steps", [i + 1 for i in idx], [round(float(m[i]), 3) for i in idx])
