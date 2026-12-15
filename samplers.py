"""MDLM and ReMDM samplers (unconditional generation).

Distributionally equivalent to the official `_ddpm_caching_update` in
kuleshov-group/remdm, but cheaper:

* Each step first draws which positions change (unmask / remask). These
  probabilities do not depend on the network.
* Words are drawn only at positions that unmask, with nucleus filtering and
  float64 categorical sampling (official `_sample_categorical`).
* A row runs the network only when it has positions to unmask and its tokens
  changed since its last forward pass. In the official code the network
  output matters only at positions that unmask (SUBS makes it one-hot
  elsewhere), so skipping the other passes does not change the distribution.
  `nfe` counts the passes actually run, per sequence.
"""
from dataclasses import dataclass

import torch

from model import MASK_ID


@dataclass(frozen=True)
class SamplerConfig:
    sampler: str            # mdlm | remdm-cap | remdm-rescale | remdm-conf | remdm-loop | fb | remdm-repredict
    steps: int              # T
    nucleus_p: float = 0.9
    eta: float = 0.0
    t_on: float = 0.55
    t_off: float = 0.05
    alpha_on: float = 0.9
    length: int = 1024
    precision: str = "fp64"  # fp64 | fp32 | bf16-official (see nucleus_official_bf16)
    repredict_every: int = 16
    repredict_frac: float = 0.05
    repredict_temp: float = 1.0


SAMPLERS = ("mdlm", "remdm-cap", "remdm-rescale", "remdm-conf", "remdm-loop", "fb",
            "remdm-repredict")
EPS_T = 1e-5  # official sampling time grid: linspace(1, 1e-5, T + 1)


def step_probs(cfg, t, dt):
    """Change probabilities for one step from t to t - dt.

    Returns (p_unmask, sigma): p_unmask applies to masked positions, sigma is
    the remask probability for unmasked positions. sigma is None for
    remdm-conf, which sets it per position from stored confidences; its
    sigma_max is returned in its place as a float with a flag.
    """
    if cfg.sampler in ("remdm-loop", "remdm-repredict"):
        if t > cfg.t_on:      # phase 1: MDLM draft down to alpha_on
            mc_t = 1 - (1 - t) * cfg.alpha_on / (1 - cfg.t_on)
            mc_s = 1 - (1 - t + dt) * cfg.alpha_on / (1 - cfg.t_on)
            return (mc_t - mc_s) / mc_t, 0.0
        if t <= cfg.t_off:    # phase 3: MDLM finish
            mc_t = t * (1 - cfg.alpha_on) / cfg.t_off
            mc_s = (t - dt) * (1 - cfg.alpha_on) / cfg.t_off
            return (mc_t - mc_s) / mc_t, 0.0
        a, sigma = cfg.alpha_on, cfg.eta   # phase 2: constant alpha, remask
        return sigma * a / (1 - a), sigma

    alpha_t, alpha_s = 1 - t, 1 - (t - dt)
    if cfg.sampler == "mdlm":
        mc_t, mc_s = t, t - dt
        return (mc_t - mc_s) / mc_t, 0.0
    if cfg.sampler == "remdm-cap":
        sigma = min(cfg.eta, (1 - alpha_s) / alpha_t) if alpha_t > 0 else cfg.eta
    elif cfg.sampler == "remdm-rescale":
        sigma = cfg.eta * (min(1.0, (1 - alpha_s) / alpha_t) if alpha_t > 0 else 1.0)
    elif cfg.sampler == "fb":
        sigma = (alpha_s - alpha_t) / alpha_t if alpha_t > 0 else 1.0
    elif cfg.sampler == "remdm-conf":
        sigma = 0.0  # masked positions have eta = 0 in the official code
    else:
        raise ValueError(cfg.sampler)
    return (alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t), sigma


def conf_sigma_max(t, dt):
    alpha_t, alpha_s = 1 - t, 1 - (t - dt)
    return min(1.0, (1 - alpha_s) / alpha_t) if alpha_t > 0 else 1.0


def _cumsum_1024_rows(sp):
    """cumsum along the vocabulary in calls of exactly 1,024 rows.

    The official code calls cumsum on a (1, 1024, V) bf16 tensor. The CUDA scan
    accumulates in the input dtype, and its thread layout depends on the row
    count, so padding every call to 1,024 rows reproduces the official
    rounding exactly. Rows do not affect each other."""
    out = []
    for s in range(0, len(sp), 1024):
        chunk = sp[s: s + 1024]
        pad = torch.zeros((1024 - len(chunk), sp.shape[1]), dtype=sp.dtype, device=sp.device)
        out.append(torch.cumsum(torch.cat([chunk, pad])[None], dim=-1)[0, : len(chunk)])
    return torch.cat(out)


def nucleus_official_bf16(logits, p, generator, mask_id=MASK_ID):
    """Nucleus sampling with the official code's numerics.

    The official backbone returns bf16 logits, and SUBS, exp, sort, cumsum and
    the top-p mask all run in bf16. On flat distributions the bf16 cumsum stops
    growing below p, so every token is kept and top-p has no effect. This path
    exists to reproduce the paper's numbers; fp64 is the correct top-p."""
    lg = logits.to(torch.bfloat16)  # exact: model.logits returns bf16 values as fp32
    lg[:, mask_id] += -1000000.0    # official neg_infinity
    lg = lg - torch.logsumexp(lg, dim=-1, keepdim=True)
    probs = lg.exp()
    if p < 1:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        keep = _cumsum_1024_rows(sp) <= p
        keep[:, 0] = True
        sp = sp * keep
        sp = sp / sp.sum(-1, keepdim=True)
        probs = torch.zeros_like(probs).scatter_(-1, si, sp)
    probs = probs.to(torch.float64)  # official _sample_categorical casts to float64
    u = torch.rand(probs.shape, device=probs.device, dtype=torch.float64, generator=generator)
    tok = (probs / (1e-10 - (u + 1e-10).log())).argmax(-1)
    return tok, probs.gather(-1, tok[:, None]).squeeze(-1)


def nucleus_sample(logits, p, precision, generator, mask_id=MASK_ID):
    """Draw one token per row of logits (n, V). Returns (tokens, prob of token).

    SUBS: [MASK] gets no mass. Nucleus filtering as the official code
    (keep sorted tokens while cumulative prob <= p, always keep the top one).
    """
    if precision == "bf16-official":
        return nucleus_official_bf16(logits, p, generator, mask_id)
    dtype = torch.float64 if precision == "fp64" else torch.float32
    logits = logits.clone()
    logits[:, mask_id] = -float("inf")
    probs = torch.softmax(logits.to(dtype), dim=-1)
    if p < 1:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        keep = sp.cumsum(-1) <= p
        keep[:, 0] = True
        sp = sp * keep
        sp = sp / sp.sum(-1, keepdim=True)
        probs = torch.zeros_like(probs).scatter_(-1, si, sp)
    # official _sample_categorical: argmax(probs / Exp(1)) with 1e-10 guards
    u = torch.rand(probs.shape, device=probs.device, dtype=dtype, generator=generator)
    tok = (probs / (1e-10 - (u + 1e-10).log())).argmax(-1)
    return tok, probs.gather(-1, tok[:, None]).squeeze(-1)


_MAX_SURPRISAL = 14.0  # shared ceiling (~ -log(1e-6)) for draft & refreshed surprisal


@torch.no_grad()
def _repredict_refresh(model, x, conf, eligible, frac, generator, mask_id, nfe=None):
    """Re-predict a probe of eligible positions and store surprisal in conf.

    If ``nfe`` is a 1D tensor of length B, increments ``nfe[idx]`` in place;
    always returns the number of probed sequences (for scalar callers).
    """
    probe = eligible & (
        torch.rand(x.shape, device=x.device, dtype=torch.float64, generator=generator) < frac)
    idx = probe.any(-1).nonzero().squeeze(-1)
    if idx.numel() == 0:
        return 0
    x_probe = x[idx].clone()
    probe_sub = probe[idx]
    x_probe[probe_sub] = mask_id
    h_probe = model.hidden(x_probe)
    if nfe is not None:
        nfe[idx] += 1
    bi, li = probe_sub.nonzero(as_tuple=True)
    logits = model.logits(h_probe[bi, li])
    logits[:, mask_id] = -float("inf")
    logp = torch.log_softmax(logits.float(), dim=-1)
    tok = x[idx][bi, li]
    tok_logp = logp.gather(-1, tok[:, None]).squeeze(-1)
    conf[idx[bi], li] = (-tok_logp).clamp(0.0, _MAX_SURPRISAL)
    return int(idx.numel())


def _repredict_remask_probs(conf, eligible, sigma, temp):
    """Per-position remask probabilities over eligible, matched to sigma."""
    elig = eligible.to(dtype=torch.bool)
    neg_inf = torch.full_like(conf, -float("inf"))
    c = torch.where(elig, conf, neg_inf)
    finite = torch.isfinite(c) & elig
    row_has_finite = finite.any(-1, keepdim=True)
    t = max(float(temp), 1e-4)
    w = torch.softmax(c / t, dim=-1)
    w = torch.where(row_has_finite, w, torch.zeros_like(w))
    n_elig = elig.sum(-1, keepdim=True).to(w.dtype)
    fallback = elig & ~row_has_finite
    uniform = elig.to(w.dtype) / n_elig.clamp_min(1.0)
    w = torch.where(fallback, uniform, w)
    sig_in = sigma
    if torch.is_tensor(sig_in) and sig_in.ndim == 1:
        sig_in = sig_in[:, None]
    sig = (sig_in * n_elig * w).clamp(0.0, 1.0)
    return torch.where(elig, sig, torch.zeros_like(sig))


@torch.no_grad()
def sample(model, cfg, batch_size, generator, device="cuda", mask_id=MASK_ID, trace=None):
    """Generate batch_size sequences. Returns (tokens (B, L) int64, nfe (B,)).

    trace: optional list; receives (t - dt, masked fraction) after each step.
    """
    B, L, T = batch_size, cfg.length, cfg.steps
    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    hidden = None                       # cached final hidden states (B, L, dim)
    fresh = torch.zeros(B, dtype=torch.bool, device=device)  # cache valid for row
    nfe = torch.zeros(B, dtype=torch.long, device=device)
    conf = torch.full((B, L), -float("inf"), device=device)  # remdm-conf: -p(token)
    dt = (1 - EPS_T) / T
    rdtype = torch.float64

    def ensure_hidden(rows):
        nonlocal hidden
        need = rows & ~fresh
        if need.any():
            idx = need.nonzero().squeeze(-1)
            h = model.hidden(x[idx])
            if hidden is None:
                hidden = torch.empty((B, L, h.shape[-1]), dtype=h.dtype, device=device)
            hidden[idx] = h
            fresh[idx] = True
            nfe[idx] += 1

    # float32 grid, as the official code, so loop phase boundaries match
    phase2_step = 0
    for step_idx, t in enumerate(
        torch.linspace(1, EPS_T, T + 1, dtype=torch.float32)[:-1].tolist(), start=1
    ):
        p_unmask, sigma = step_probs(cfg, t, dt)
        masked = x == mask_id
        eligible = ~masked
        if cfg.sampler == "remdm-repredict" and sigma > 0:
            if cfg.repredict_every > 0 and phase2_step % cfg.repredict_every == 0:
                _repredict_refresh(model, x, conf, eligible, cfg.repredict_frac,
                                   generator, mask_id, nfe)
            phase2_step += 1
        u = torch.rand((B, L), device=device, dtype=rdtype, generator=generator)
        if cfg.sampler == "remdm-conf":
            eta = torch.nan_to_num(torch.softmax(conf, dim=-1), nan=0.0)  # conf = -inf at masked positions
            eta = torch.where(masked, 0.0, eta)
            sig = eta * conf_sigma_max(t, dt)
            remask = ~masked & (u < sig)
        elif cfg.sampler == "remdm-repredict":
            if sigma > 0:
                sig = _repredict_remask_probs(conf, eligible, sigma, cfg.repredict_temp)
                remask = eligible & (u < sig)
            else:
                remask = torch.zeros_like(eligible)
        else:
            remask = ~masked & (u < sigma)
        unmask = masked & (u < p_unmask)

        rows = unmask.any(-1)
        if rows.any():
            ensure_hidden(rows)
            bi, li = unmask.nonzero(as_tuple=True)
            logits = model.logits(hidden[bi, li])
            tok, ptok = nucleus_sample(logits, cfg.nucleus_p, cfg.precision, generator, mask_id)
            x[bi, li] = tok
            if cfg.sampler == "remdm-repredict":
                conf[bi, li] = (-ptok.clamp_min(1e-6).log().float()).clamp(0.0, _MAX_SURPRISAL)
            else:
                conf[bi, li] = -ptok.float()
        x[remask] = mask_id
        conf[remask] = -float("inf")
        changed = unmask.any(-1) | remask.any(-1)
        fresh &= ~changed
        if trace is not None:
            trace.append((t - dt, (x == mask_id).float().mean().item()))

    # official noise_removal: greedy fill of any positions still masked
    masked = x == mask_id
    rows = masked.any(-1)
    if rows.any():
        ensure_hidden(rows)
        bi, li = masked.nonzero(as_tuple=True)
        logits = model.logits(hidden[bi, li])
        logits[:, mask_id] = -float("inf")
        x[bi, li] = logits.argmax(-1)
    return x, nfe


@torch.no_grad()
def iter_sample(model, cfg, generator, device="cuda", mask_id=MASK_ID, fixed=None):
    """Single-sequence streaming sampler yielding per-step unmask/remask diffs.

    Matches sample(..., batch_size=1) bit-for-bit under the same seed when
    fixed is None. When fixed=(init_ids, fixed_mask) is supplied, fixed
    positions keep their initial tokens throughout sampling and noise removal.
    """
    L, T = cfg.length, cfg.steps
    if fixed is not None:
        init_ids, fixed_mask = fixed
        fixed_mask = fixed_mask.to(device=device, dtype=torch.bool).view(1, L)
        x = init_ids.to(device=device, dtype=torch.long).view(1, L).clone()
        x = torch.where(fixed_mask, x, torch.full_like(x, mask_id))
    else:
        fixed_mask = None
        x = torch.full((1, L), mask_id, dtype=torch.long, device=device)

    hidden = None
    fresh = False
    nfe = 0
    conf = torch.full((1, L), -float("inf"), device=device)
    dt = (1 - EPS_T) / T
    rdtype = torch.float64

    def ensure_hidden():
        nonlocal hidden, fresh, nfe
        if not fresh:
            hidden = model.hidden(x)
            fresh = True
            nfe += 1

    phase2_step = 0
    for step_idx, t in enumerate(
        torch.linspace(1, EPS_T, T + 1, dtype=torch.float32)[:-1].tolist(), start=1
    ):
        p_unmask, sigma = step_probs(cfg, t, dt)
        masked = x == mask_id
        eligible = ~masked
        if fixed_mask is not None:
            eligible = eligible & ~fixed_mask
        if cfg.sampler == "remdm-repredict" and sigma > 0:
            if cfg.repredict_every > 0 and phase2_step % cfg.repredict_every == 0:
                nfe += _repredict_refresh(model, x, conf, eligible, cfg.repredict_frac,
                                          generator, mask_id)
            phase2_step += 1
        u = torch.rand((1, L), device=device, dtype=rdtype, generator=generator)
        if cfg.sampler == "remdm-conf":
            eta = torch.nan_to_num(torch.softmax(conf, dim=-1), nan=0.0)
            eta = torch.where(masked, 0.0, eta)
            sig = eta * conf_sigma_max(t, dt)
            remask = ~masked & (u < sig)
        elif cfg.sampler == "remdm-repredict":
            if sigma > 0:
                sig = _repredict_remask_probs(conf, eligible, sigma, cfg.repredict_temp)
                remask = eligible & (u < sig)
            else:
                remask = torch.zeros_like(eligible)
        else:
            remask = ~masked & (u < sigma)
        unmask = masked & (u < p_unmask)
        if fixed_mask is not None:
            unmask = unmask & ~fixed_mask
            remask = remask & ~fixed_mask

        unmasked_pairs = []
        unmasked_conf = []
        if unmask.any():
            ensure_hidden()
            bi, li = unmask.nonzero(as_tuple=True)
            logits = model.logits(hidden[bi, li])
            tok, ptok = nucleus_sample(logits, cfg.nucleus_p, cfg.precision, generator, mask_id)
            x[bi, li] = tok
            if cfg.sampler == "remdm-repredict":
                conf[bi, li] = (-ptok.clamp_min(1e-6).log().float()).clamp(0.0, _MAX_SURPRISAL)
            else:
                conf[bi, li] = -ptok.float()
            unmasked_pairs = list(zip(li.tolist(), tok.tolist()))
            # Confidence of each chosen token (parallel to unmasked_pairs).
            unmasked_conf = [round(float(v), 4) for v in ptok.tolist()]

        remasked_pos = []
        if remask.any():
            remasked_pos = remask[0].nonzero(as_tuple=True)[0].tolist()
            x[remask] = mask_id
            conf[remask] = -float("inf")

        if unmasked_pairs or remasked_pos:
            fresh = False

        yield {
            "step": step_idx,
            "t": float(t - dt),
            "unmasked": unmasked_pairs,
            "unmasked_conf": unmasked_conf,
            "remasked": remasked_pos,
            "nfe": nfe,
            "masked": int((x == mask_id).sum().item()),
            "x": x[0].clone(),
        }

    masked = x == mask_id
    if fixed_mask is not None:
        masked = masked & ~fixed_mask
    if masked.any():
        ensure_hidden()
        bi, li = masked.nonzero(as_tuple=True)
        logits = model.logits(hidden[bi, li])
        logits[:, mask_id] = -float("inf")
        tok = logits.argmax(-1)
        x[bi, li] = tok
        # Greedy fill: report the softmax probability of each argmax token.
        final_conf = (
            torch.softmax(logits.to(torch.float32), dim=-1)
            .gather(-1, tok[:, None])
            .squeeze(-1)
        )
        yield {
            "step": T + 1,
            "t": 0.0,
            "unmasked": list(zip(li.tolist(), tok.tolist())),
            "unmasked_conf": [round(float(v), 4) for v in final_conf.tolist()],
            "remasked": [],
            "nfe": nfe,
            "masked": int((x == mask_id).sum().item()),
            "x": x[0].clone(),
        }


@torch.no_grad()
def sample_ar(model, batch_size, generator, nucleus_p=0.9, length=1024, device="cuda",
              bos_id=50256, mask_id=MASK_ID):
    """Official _ar_sampler: BOS, 1022 sampled tokens, BOS. No KV cache."""
    x = torch.zeros((batch_size, length), dtype=torch.long, device=device)
    x[:, 0] = bos_id
    for i in range(length - 2):
        logits = model(x[:, : i + 1])[:, -1]
        logits[:, mask_id] = -1000.0
        tok, _ = nucleus_sample(logits, nucleus_p, "fp64", generator, mask_id)
        x[:, i + 1] = tok
    x[:, length - 1] = bos_id
    return x
