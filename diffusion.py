"""MDLM forward process and training losses (log-linear schedule).

Matches the official diffusion.py: alpha_t = 1 - (1 - eps) t, antithetic time
sampling, sampling_eps = 1e-3, NEG_INF = -1e6.
"""
import torch

from model import MASK_ID

EPS = 1e-3  # log-linear schedule eps and training sampling_eps
NEG_INF = -1_000_000.0


def sample_t(n, device, generator=None):
    """Antithetic time sampling in [EPS, 1]."""
    u = torch.rand(n, device=device, generator=generator)
    u = (u / n + torch.arange(n, device=device) / n) % 1
    return (1 - EPS) * u + EPS


def q_xt(x, move_chance, mask_id=MASK_ID, generator=None):
    """Mask each token independently with probability move_chance (B, 1)."""
    u = torch.rand(x.shape, device=x.device, generator=generator)
    return torch.where(u < move_chance, mask_id, x)


def subs_log_probs(logits, xt, mask_id=MASK_ID):
    """SUBS parameterization: no mass on [MASK]; carry-over at unmasked positions."""
    logits = logits.clone()
    logits[..., mask_id] += NEG_INF
    logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    unmasked = xt != mask_id
    logp[unmasked] = NEG_INF
    logp[unmasked, xt[unmasked]] = 0.0
    return logp


def d3pm_log_probs(logits, mask_id=MASK_ID):
    """Zero masking only (no carry-over), used in the ablation."""
    logits = logits.clone()
    logits[..., mask_id] += NEG_INF
    return logits - torch.logsumexp(logits, dim=-1, keepdim=True)


def mdlm_loss(model, x0, T=0, carry_over=True, mask_id=MASK_ID, generator=None):
    """Per-token NELBO (B, L).

    T=0: continuous time, sum over masked tokens of -log p weighted by 1/t.
    T>0: discrete-time D3PM bound with T steps (official _d3pm_loss).
    carry_over=False uses the d3pm parameterization (only valid with T>0).
    """
    t = sample_t(x0.shape[0], x0.device, generator)
    if T > 0:
        t = (t * T).to(torch.int) / T + 1 / T
    sigma = -torch.log1p(-(1 - EPS) * t)
    move_chance = 1 - torch.exp(-sigma)
    xt = q_xt(x0, move_chance[:, None], mask_id, generator)
    logits = model(xt)
    logp = subs_log_probs(logits, xt, mask_id) if carry_over else d3pm_log_probs(logits, mask_id)
    logp_x0 = torch.gather(logp, -1, x0[..., None]).squeeze(-1)

    if T == 0:
        assert carry_over, "continuous time requires the SUBS parameterization"
        dsigma = (1 - EPS) / (1 - (1 - EPS) * t)
        return -logp_x0 * (dsigma / torch.expm1(sigma))[:, None]

    dt = 1 / T
    tt = t[:, None].clamp(0.0, 1.0 - 1e-4)
    alpha_t = 1 - tt
    alpha_s = 1 - (tt - dt)
    x_theta_m = logp[..., mask_id].exp()
    term1_nr = torch.log(alpha_t * x_theta_m / tt + 1)
    term2_dr = torch.log(alpha_s * x_theta_m / (tt - dt) + 1)
    l_vb = (dt / tt) * (term1_nr - logp_x0) + (1 - dt / tt) * (term1_nr - term2_dr)
    loss = T * l_vb * (xt == mask_id)
    if not carry_over:
        # d3pm parameterization adds the reconstruction term at t = 0
        recon = torch.gather(d3pm_log_probs(model(x0), mask_id), -1, x0[..., None]).squeeze(-1)
        loss = loss - recon
    return loss
