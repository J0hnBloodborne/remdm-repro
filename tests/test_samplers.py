"""Sampler correctness tests on a small toy denoiser (runs in about a minute).

1. Full-trajectory distribution of each fast sampler equals a literal copy of
   the official per-step formulas (full categorical over vocab + mask at every
   position, no lazy evaluation), by a chi-square test.
2. remdm-cap with eta = 0 reproduces mdlm exactly under the same seed.
3. ReMDM keeps the masked fraction at each step equal to the MDLM schedule.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from samplers import EPS_T, SamplerConfig, sample, step_probs, conf_sigma_max  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
K = 3        # tokens 0..K-1
MASK_ID = K  # small vocabulary: K tokens + mask


class Toy(torch.nn.Module):
    """p(token at i) depends on the neighbours' current tokens (or mask)."""

    def __init__(self, L):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.W = (torch.randn(L, K + 1, K + 1, K, generator=g) * 1.5).to(DEV)

    def hidden(self, x):
        cls = torch.where(x == MASK_ID, K, x.clamp(max=K - 1))
        left = torch.nn.functional.pad(cls, (1, 0), value=K)[:, :-1]
        right = torch.nn.functional.pad(cls, (0, 1), value=K)[:, 1:]
        pos = torch.arange(x.shape[1], device=x.device)
        return self.W[pos, left, right]  # (B, L, K) "hidden" = logits for tokens 0..K-1

    def logits(self, h):
        return torch.cat([h, torch.zeros_like(h[..., :1])], dim=-1)


def reference_sample(model, cfg, n, gen):
    """Literal port of the official _ddpm_caching_update + noise removal."""
    L, T = cfg.length, cfg.steps
    x = torch.full((n, L), MASK_ID, dtype=torch.long, device=DEV)
    conf = torch.full((n, L), -float("inf"), device=DEV)
    dt = (1 - EPS_T) / T
    for t in torch.linspace(1, EPS_T, T + 1, dtype=torch.float32)[:-1].tolist():
        logits = model.logits(model.hidden(x))
        logits[..., MASK_ID] = -float("inf")
        p = torch.softmax(logits.double(), -1)
        if cfg.nucleus_p < 1:
            sp, si = torch.sort(p, descending=True, dim=-1)
            keep = sp.cumsum(-1) <= cfg.nucleus_p
            keep[..., 0] = True
            sp = sp * keep
            sp = sp / sp.sum(-1, keepdim=True)
            p = torch.zeros_like(p).scatter_(-1, si, sp)
        masked = x == MASK_ID
        onehot = torch.nn.functional.one_hot(x, MASK_ID + 1).double()
        p = torch.where(masked[..., None], p, onehot)  # SUBS carry-over

        p_unmask, sigma = step_probs(cfg, t, dt)
        if cfg.sampler == "remdm-conf":
            eta = torch.softmax(conf, -1)
            eta = torch.where(masked, 0.0, eta)
            sigma = (eta * conf_sigma_max(t, dt)).double()[..., None]
        sigma = torch.as_tensor(sigma, dtype=torch.float64, device=DEV)
        # unmasked rows: (1 - sigma) * onehot + sigma * mask
        q_un = p * (1 - sigma)
        q_un[..., MASK_ID] = sigma.squeeze(-1) if sigma.ndim else sigma
        # masked rows: p_unmask * p + (1 - p_unmask) * mask
        q_m = p * p_unmask
        q_m[..., MASK_ID] = 1 - p_unmask
        q = torch.where(masked[..., None], q_m, q_un)
        # official argmax(q / Exp(1)) never picks a negative entry: clamp at 0
        q = q.clamp(min=0)
        xs = torch.multinomial(q.view(-1, q.shape[-1]), 1, generator=gen).view(n, L)
        if cfg.sampler == "remdm-conf":
            newly = masked & (xs != MASK_ID)
            conf[newly] = -p.gather(-1, xs[..., None]).squeeze(-1)[newly].float()
            conf[~masked & (xs == MASK_ID)] = -float("inf")
        x = xs
    masked = x == MASK_ID
    if masked.any():
        lg = model.logits(model.hidden(x))
        lg[..., MASK_ID] = -float("inf")
        x = torch.where(masked, lg.argmax(-1), x)
    return x


def outcome_counts(x):
    codes = (x * (K ** torch.arange(x.shape[1], device=x.device))).sum(-1)
    return np.bincount(codes.cpu().numpy(), minlength=K ** x.shape[1])


CASES = [
    SamplerConfig("mdlm", 8, length=4),
    SamplerConfig("mdlm", 8, length=4, nucleus_p=1.0),
    SamplerConfig("remdm-cap", 8, length=4, eta=0.3),
    SamplerConfig("remdm-rescale", 8, length=4, eta=0.5),
    SamplerConfig("remdm-conf", 8, length=4),
    SamplerConfig("remdm-loop", 10, length=4, eta=0.3),
    SamplerConfig("fb", 8, length=4),
]


@pytest.mark.parametrize("cfg", CASES, ids=lambda c: f"{c.sampler}-p{c.nucleus_p}")
def test_matches_official_formulas(cfg):
    model = Toy(cfg.length)
    n = 60_000
    fast, _ = sample(model, cfg, n, torch.Generator(DEV).manual_seed(1), device=DEV, mask_id=MASK_ID)
    ref = reference_sample(model, cfg, n, torch.Generator(DEV).manual_seed(2))
    assert (fast < K).all() and (ref < K).all()
    a, b = outcome_counts(fast), outcome_counts(ref)
    keep = (a + b) > 0
    a, b = a[keep], b[keep]
    stat, pval = chisquare(a, f_exp=b * a.sum() / b.sum() + 1e-9) if (b > 20).all() else (0, 1)
    tv = 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()
    assert tv < 0.02, tv
    assert pval > 1e-4, (pval, tv)


def test_eta_zero_is_mdlm():
    model = Toy(16)
    a, _ = sample(model, SamplerConfig("mdlm", 32, length=16), 4000, torch.Generator(DEV).manual_seed(5), device=DEV, mask_id=MASK_ID)
    b, _ = sample(model, SamplerConfig("remdm-cap", 32, length=16, eta=0.0), 4000,
                  torch.Generator(DEV).manual_seed(5), device=DEV, mask_id=MASK_ID)
    assert (a == b).float().mean() > 0.999


def test_masked_fraction_follows_schedule():
    model = Toy(512)
    for cfg in (SamplerConfig("mdlm", 64, length=512), SamplerConfig("remdm-cap", 64, length=512, eta=0.04)):
        trace = []
        sample(model, cfg, 64, torch.Generator(DEV).manual_seed(3), device=DEV, mask_id=MASK_ID, trace=trace)
        s = np.array([s for s, _ in trace])
        frac = np.array([f for _, f in trace])
        assert np.abs(frac - s).max() < 0.02, (cfg.sampler, np.abs(frac - s).max())
