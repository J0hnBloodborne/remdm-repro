"""Automated inference-time hyperparameter tuning for the MDLM / ReMDM samplers.

Tunes the sampler hyper-parameters of the pretrained MDLM checkpoint
(kuleshov-group/mdlm-owt) or of any user-supplied checkpoint (.safetensors,
.ckpt, .pt or a Hugging Face repo) and reports the quality / cost trade-off
of every setting.

Two metrics drive the ranking:

* entropy  - mean per-sequence unigram token entropy in nats, computed with
  exactly the same formula as score.py. Higher means more diverse text.
* gen ppl  - autoregressive perplexity of the sampled text under GPT-2.
  Lower means more human-like text.

The two are traded against each other, so the leaderboard also reports the
Pareto frontier (maximise entropy, minimise perplexity; minimise NFE when
perplexity is unavailable).

  python tune.py --checkpoint mdlm-owt --preset owt-compare --steps 128 \
      --n-samples 16 --batch-size 4 --out runs/tuning/owt_t128
  python tune.py --checkpoint mdlm-owt --preset custom \
      --samplers mdlm remdm-repredict --etas 0.02 0.04 \
      --repredict-everys 8 16 --repredict-temps 0.5 1.0

Everything the harness needs is already in the repo requirements (torch,
transformers, numpy); no extra dependency is introduced.
"""
import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT2_VOCAB, MASK_ID
from samplers import SAMPLERS, SamplerConfig, sample

MDLM_OWT = "kuleshov-group/mdlm-owt"
GPT2_VOCAB_WITH_MASK = 50258  # GPT-2 (50257) plus the MDLM [MASK] token


# ---------------------------------------------------------------------------
# knobs
# ---------------------------------------------------------------------------

# Sampler defaults, mirroring samplers.SamplerConfig.
DEFAULTS = {
    "nucleus_p": 0.9,
    "eta": 0.0,
    "t_on": 0.55,
    "t_off": 0.05,
    "alpha_on": 0.9,
    "repredict_every": 16,
    "repredict_frac": 0.05,
    "repredict_temp": 1.0,
}

# The knobs each sampler actually reads. Every other knob is dropped, so two
# configurations that differ only in an ignored knob collapse into one:
# mdlm ignores eta and the repredict_* knobs, remdm-cap ignores t_on and the
# repredict_* knobs, remdm-loop ignores the repredict_* knobs.
ACTIVE = {
    "mdlm": ("nucleus_p",),
    "fb": ("nucleus_p",),
    "remdm-cap": ("nucleus_p", "eta"),
    "remdm-rescale": ("nucleus_p", "eta"),
    "remdm-conf": ("nucleus_p",),
    "remdm-loop": ("nucleus_p", "eta", "t_on", "t_off", "alpha_on"),
    "remdm-repredict": ("nucleus_p", "eta", "t_on", "t_off", "alpha_on",
                        "repredict_every", "repredict_frac", "repredict_temp"),
}

_LABELS = {
    "nucleus_p": "p",
    "eta": "eta",
    "t_on": "ton",
    "t_off": "toff",
    "alpha_on": "aon",
    "repredict_every": "every",
    "repredict_frac": "frac",
    "repredict_temp": "temp",
}


def _fmt(value):
    """Short, filename-safe number: 0.9 -> '0.9', 1.0 -> '1.0', 16 -> '16'."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        text = f"{value:.4f}".rstrip("0")
        return text + "0" if text.endswith(".") else text
    return str(value)


def _known_sampler(name):
    """True when the sampler exists in this checkout of samplers.py."""
    return name in SAMPLERS


def effective(entry):
    """The knobs a grid entry really uses, with the defaults filled in."""
    out = {"sampler": entry["sampler"]}
    for key in ACTIVE.get(entry["sampler"], ("nucleus_p",)):
        out[key] = entry.get(key, DEFAULTS[key])
    return out


def canonical_key(entry):
    """Identity of a grid entry, used to drop duplicates."""
    eff = effective(entry)
    return (eff["sampler"],) + tuple(
        (k, eff[k]) for k in sorted(eff) if k != "sampler")


def config_id(entry):
    """Stable, unique, filename-safe name of a grid entry."""
    eff = effective(entry)
    parts = [eff["sampler"], f"p{_fmt(eff['nucleus_p'])}"]
    for key in ("eta", "t_on", "t_off", "alpha_on",
                "repredict_every", "repredict_frac", "repredict_temp"):
        if key in eff and eff[key] != DEFAULTS[key]:
            parts.append(f"{_LABELS[key]}{_fmt(eff[key])}")
    return "_".join(parts)


# ---------------------------------------------------------------------------
# presets
# ---------------------------------------------------------------------------

def _repredict_grid():
    """2 etas x 3 intervals x 2 fractions x 3 temperatures, plus two baselines."""
    out = []
    for eta in (0.02, 0.04):
        for every in (8, 16, 32):
            for frac in (0.02, 0.05):
                for temp in (0.5, 1.0, 2.0):
                    out.append({"sampler": "remdm-repredict", "eta": eta,
                                "repredict_every": every, "repredict_frac": frac,
                                "repredict_temp": temp})
    out.append({"sampler": "mdlm", "nucleus_p": 0.9})
    out.append({"sampler": "remdm-loop", "eta": 0.02})
    return out


PRESETS = {
    # Six configurations: one per sampler family plus two MDLM nucleus points.
    "quick": [
        {"sampler": "mdlm", "nucleus_p": 0.9},
        {"sampler": "mdlm", "nucleus_p": 0.85},
        {"sampler": "remdm-cap", "eta": 0.02},
        {"sampler": "remdm-loop", "eta": 0.02},
        {"sampler": "remdm-conf"},
        {"sampler": "remdm-repredict", "eta": 0.02, "repredict_every": 16,
         "repredict_frac": 0.05, "repredict_temp": 1.0},
    ],
    # Matched-entropy / matched-NFE benchmark: ten rows.
    "owt-compare": [
        {"sampler": "mdlm", "nucleus_p": 0.9},
        {"sampler": "mdlm", "nucleus_p": 0.85},
        {"sampler": "remdm-cap", "eta": 0.02},
        {"sampler": "remdm-cap", "eta": 0.04},
        {"sampler": "remdm-loop", "eta": 0.02},
        {"sampler": "remdm-loop", "eta": 0.04},
        {"sampler": "remdm-conf"},
        {"sampler": "remdm-repredict", "eta": 0.02, "repredict_every": 16,
         "repredict_frac": 0.05, "repredict_temp": 1.0},
        {"sampler": "remdm-repredict", "eta": 0.02, "repredict_every": 8,
         "repredict_frac": 0.05, "repredict_temp": 0.5},
        {"sampler": "remdm-repredict", "eta": 0.04, "repredict_every": 16,
         "repredict_frac": 0.05, "repredict_temp": 1.0},
    ],
    # Focused sweep of the repredict knobs, with MDLM and remdm-loop baselines.
    "repredict-grid": _repredict_grid(),
    # Built from the command line instead of a fixed list.
    "custom": [],
}


def build_grid(preset="quick", samplers=None, etas=None, nucleus_ps=None, t_ons=None,
               t_offs=None, alpha_ons=None, repredict_everys=None, repredict_fracs=None,
               repredict_temps=None):
    """Return the list of sampler configurations of a preset.

    Each entry is a dict of the knobs that matter for its sampler. For the
    "custom" preset the knobs come from the arguments and are combined as a
    Cartesian product; knobs a sampler ignores are dropped, so the product
    collapses to one configuration per distinct effective setting.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; pick one of {sorted(PRESETS)}")
    if preset != "custom":
        return [dict(c) for c in PRESETS[preset]]

    sampler_list = list(samplers) if samplers else [
        "mdlm", "remdm-cap", "remdm-loop", "remdm-conf", "remdm-repredict"]
    unknown = [s for s in sampler_list if not _known_sampler(s)]
    if unknown:
        raise ValueError(f"unknown samplers {unknown}; known: {sorted(SAMPLERS)}")

    grids = {
        "nucleus_p": list(nucleus_ps) if nucleus_ps else [DEFAULTS["nucleus_p"]],
        "eta": list(etas) if etas else [DEFAULTS["eta"]],
        "t_on": list(t_ons) if t_ons else [DEFAULTS["t_on"]],
        "t_off": list(t_offs) if t_offs else [DEFAULTS["t_off"]],
        "alpha_on": list(alpha_ons) if alpha_ons else [DEFAULTS["alpha_on"]],
        "repredict_every": (list(repredict_everys) if repredict_everys
                            else [DEFAULTS["repredict_every"]]),
        "repredict_frac": (list(repredict_fracs) if repredict_fracs
                           else [DEFAULTS["repredict_frac"]]),
        "repredict_temp": (list(repredict_temps) if repredict_temps
                           else [DEFAULTS["repredict_temp"]]),
    }

    out, seen = [], set()
    for sampler in sampler_list:
        keys = ACTIVE.get(sampler, ("nucleus_p",))
        for combo in itertools.product(*[grids[k] for k in keys]):
            entry = {"sampler": sampler}
            entry.update(dict(zip(keys, combo)))
            key = canonical_key(entry)
            if key in seen:
                continue
            seen.add(key)
            out.append(entry)
    return out


def make_sampler_config(entry, steps, length=None, precision="fp64"):
    """Turn a grid entry into a samplers.SamplerConfig."""
    eff = effective(entry)
    kwargs = {"sampler": eff["sampler"], "steps": int(steps)}
    for key, value in eff.items():
        if key != "sampler":
            kwargs[key] = value
    if length is not None:
        kwargs["length"] = int(length)
    kwargs["precision"] = precision
    return SamplerConfig(**kwargs)


def config_entry(cfg):
    """Reverse of make_sampler_config: a grid entry from a SamplerConfig."""
    entry = {"sampler": cfg.sampler}
    for key in DEFAULTS:
        if hasattr(cfg, key):
            entry[key] = getattr(cfg, key)
    return entry


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def entropies(tokens):
    """Per-sequence unigram token entropy in nats.

    Same formula as score.entropies: the entropy of the token frequencies of
    one sequence, summed over the unique tokens.
    """
    out = []
    for row in tokens:
        counts = torch.unique(row, return_counts=True)[1].float()
        out.append(torch.special.entr(counts / counts.sum()).sum().item())
    return out


def unique_token_ratio(tokens):
    """Mean fraction of distinct tokens per sequence."""
    out = []
    for row in tokens:
        out.append(torch.unique(row).numel() / max(1, row.numel()))
    return float(np.mean(out)) if out else 0.0


def decode_tokens(tokens, tokenizer, mask_id=MASK_ID):
    """Decode token rows to text, replacing the out-of-vocabulary mask id."""
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    limit = len(tokenizer)
    rows = []
    for row in tokens.to(torch.int64).cpu().tolist():
        rows.append([eos if (tok == mask_id or tok >= limit) else tok for tok in row])
    return tokenizer.batch_decode(rows)


def resolve_decoder_tokenizer(vocab, checkpoint_path=None, tokenizer_path=None):
    """Resolve a HuggingFace ``tokenizers.Tokenizer`` for a non-GPT-2 vocab.

    With tokenizer_path, loads that file directly. Otherwise, for the
    8192-vocab TinyStories BPE checkpoints, looks for tinystories_bpe8k.json
    next to the checkpoint's runs/ root (``<runs>/data/tinystories_bpe8k.json``)
    and then under this checkout's ``runs/data/``.

    Returns ``(tokenizer, source, error)``. On success ``error`` is None; on
    failure ``tokenizer`` is None and ``error`` explains why.
    """
    candidates = []
    if tokenizer_path is not None:
        path = Path(tokenizer_path)
        if not path.exists():
            return None, None, f"tokenizer file not found: {path}"
        candidates = [path]
    elif vocab is not None and int(vocab) == 8192:
        if checkpoint_path:
            ckpt = Path(checkpoint_path)
            parents = ckpt.parents
            if len(parents) >= 3:
                candidates.append(parents[2] / "data" / "tinystories_bpe8k.json")
        candidates.append(Path(__file__).resolve().parent / "runs" / "data"
                          / "tinystories_bpe8k.json")
        existing = [c for c in candidates if c.exists()]
        if not existing:
            return None, None, ("no tinystories_bpe8k.json found for vocab "
                                f"{vocab}; pass --tokenizer PATH")
        candidates = existing
    else:
        return None, None, (f"no decoder tokenizer configured for vocabulary "
                            f"{vocab}; pass --tokenizer PATH")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None, None, "the 'tokenizers' package is not installed"
    chosen = candidates[0]
    try:
        return Tokenizer.from_file(str(chosen)), str(chosen), None
    except Exception as exc:
        return None, str(chosen), (f"failed to load tokenizer {chosen}: "
                                   f"{type(exc).__name__}: {exc}")


def _tokenizer_eos_id(tokenizer, default=0):
    """Best-effort EOS token id of a ``tokenizers.Tokenizer``."""
    for name in ("<|endoftext|>", "<eos>", "</s>", "<|eos|>"):
        try:
            tid = tokenizer.token_to_id(name)
        except Exception:
            tid = None
        if tid is not None:
            return int(tid)
    return int(default)


def decode_generated_tokens(tokens, tokenizer, mask_id=None, eos_id=0,
                            vocab_size=None):
    """Decode generated token-ID rows with a HF ``tokenizers.Tokenizer``.

    Mask IDs, out-of-range IDs and EOS padding are dropped (EOS also splits
    chunks so padding/separators do not glue words together); chunks are
    decoded with ``skip_special_tokens=True`` and joined into one string per
    row. Rows that decode to nothing yield an empty string.
    """
    texts_out = []
    for row in tokens.to(torch.int64).cpu().tolist():
        chunks = [[]]
        for tok in row:
            if tok == mask_id or (vocab_size is not None and tok >= int(vocab_size)):
                continue
            if eos_id is not None and tok == int(eos_id):
                chunks.append([])
                continue
            chunks[-1].append(int(tok))
        pieces = []
        for chunk in chunks:
            if not chunk:
                continue
            text = tokenizer.decode(chunk, skip_special_tokens=True)
            if text and text.strip():
                pieces.append(text.strip())
        texts_out.append(" ".join(pieces))
    return texts_out


def _forward_logits(model, x, device, use_autocast):
    if use_autocast and str(device).startswith("cuda"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x).logits.float()
    return model(x).logits.float()


@torch.no_grad()
def gen_ppl_per_text(texts, model, tokenizer, device="cuda", batch_size=1,
                     max_length=1024, use_autocast=True):
    """Per-text autoregressive perplexity under an AR model.

    Re-tokenizes and truncates each text to ``max_length``, counting every
    non-EOS token plus the first EOS token. Unlike ``score.gen_ppl`` (which
    aggregates corpus-level NLL under fp32 ``gpt2-large``), this returns
    per-sequence perplexities (mean/median reported per config) using
    ``--eval-model`` (default ``gpt2``, bf16 autocast on CUDA) for fast
    local ranking. Degenerate texts with <2 tokens return ``nan``.
    """
    eos = tokenizer.eos_token_id
    enc = [tokenizer(t, truncation=True, max_length=max_length)["input_ids"]
           for t in texts]
    nll_sum = [0.0] * len(enc)
    count = [0] * len(enc)
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    for start in range(0, len(order), batch_size):
        group = order[start: start + batch_size]
        for length in sorted({len(enc[i]) for i in group}):
            idxs = [i for i in group if len(enc[i]) == length]
            if length < 2:
                continue
            x = torch.tensor([enc[i] for i in idxs], device=device)
            logits = _forward_logits(model, x, device, use_autocast)
            nll = torch.nn.functional.cross_entropy(
                logits[:, :-1].transpose(1, 2), x[:, 1:], reduction="none")
            first_eos = (x == eos).cumsum(-1) == 1
            keep = (first_eos | (x != eos))[:, 1:]
            nll = nll * keep
            sums = nll.sum(1).tolist()
            counts = keep.sum(1).tolist()
            for i, total, c in zip(idxs, sums, counts):
                nll_sum[i] += total
                count[i] += c
    return [float(np.exp(s / c)) if c else float("nan")
            for s, c in zip(nll_sum, count)]


class GPT2Evaluator:
    """Score generated token rows under an AR model (GPT-2) in text space.

    ``decode_fn`` maps a ``(n, length)`` int tensor of generated token IDs to
    a list of UTF-8 strings. For GPT-2 vocab checkpoints it defaults to
    ``decode_tokens``; for other vocabularies it decodes through the
    checkpoint tokenizer and re-tokenizes with the AR tokenizer.
    """

    def __init__(self, model, tokenizer, device="cuda", batch_size=1,
                 max_length=1024, use_autocast=True, decode_fn=None,
                 mask_id=MASK_ID):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.use_autocast = bool(use_autocast)
        self.decode_fn = decode_fn
        self.mask_id = mask_id

    def decode(self, tokens):
        if self.decode_fn is not None:
            return list(self.decode_fn(tokens))
        return decode_tokens(tokens, self.tokenizer, self.mask_id)

    def score_texts(self, texts, batch_size=None):
        return gen_ppl_per_text(
            list(texts), self.model, self.tokenizer, device=self.device,
            batch_size=int(batch_size or self.batch_size),
            max_length=self.max_length, use_autocast=self.use_autocast)


def load_eval_model(name, device="cuda", cache_dir=None):
    """Load an AR model and its tokenizer, preferring the local cache.

    Checks local cache first (including the ``openai-community/<name>`` alias
    for ``gpt2*`` models) so offline runs never stall on the network.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    candidates = [name]
    if "/" not in name and name.startswith("gpt2"):
        candidates.append(f"openai-community/{name}")
    for cand in candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                cand, local_files_only=True, cache_dir=cache_dir)
            model = AutoModelForCausalLM.from_pretrained(
                cand, local_files_only=True, cache_dir=cache_dir)
            return model.to(device).eval(), tokenizer
        except Exception:
            continue
    tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(name, cache_dir=cache_dir)
    return model.to(device).eval(), tokenizer


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def resolve_device(device):
    """Fall back to the CPU when CUDA was asked for but is unavailable."""
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU", file=sys.stderr)
        return "cpu"
    return device


def evaluate_config(model, cfg, n_samples=16, batch_size=4, device="cuda", seed=0,
                    mask_id=MASK_ID, ppl_model=None, ppl_tokenizer=None, length=None,
                    return_samples=False, evaluator=None):
    """Sample with one configuration and measure it.

    Returns the metric row; with return_samples the row also carries the
    tokens and the per-sequence NFE under the "_samples" key.
    """
    length = int(length or cfg.length)
    gen = torch.Generator(device=device).manual_seed(seed)
    toks, nfes = [], []
    start = time.time()
    for offset in range(0, n_samples, batch_size):
        size = min(batch_size, n_samples - offset)
        x, nfe = sample(model, cfg, size, gen, device=device, mask_id=mask_id)
        toks.append(x.to(torch.int32).cpu())
        nfes.append(nfe.cpu())
    wall = time.time() - start

    tokens = torch.cat(toks) if toks else torch.zeros((0, length), dtype=torch.int32)
    nfe = torch.cat(nfes) if nfes else torch.zeros(0, dtype=torch.long)

    ent = entropies(tokens)
    row = {
        "config_id": config_id(config_entry(cfg)),
        "sampler": cfg.sampler,
        "nucleus_p": float(cfg.nucleus_p),
        "eta": float(cfg.eta),
        "t_on": float(cfg.t_on),
        "t_off": float(cfg.t_off),
        "alpha_on": float(cfg.alpha_on),
        "steps": int(cfg.steps),
        "length": int(length),
        "n_samples": int(n_samples),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "entropy_mean": float(np.mean(ent)) if ent else 0.0,
        "entropy_std": float(np.std(ent)) if ent else 0.0,
        "unique_token_ratio": unique_token_ratio(tokens),
        "nfe_mean": float(nfe.float().mean()) if nfe.numel() else 0.0,
        "nfe_std": float(nfe.float().std(unbiased=False)) if nfe.numel() else 0.0,
        "wall_seconds": float(wall),
        "sec_per_sample": float(wall / max(1, n_samples)),
        "gen_ppl_mean": None,
        "gen_ppl_median": None,
        "gen_ppl_status": "disabled",
    }
    for key in ("repredict_every", "repredict_frac", "repredict_temp"):
        if hasattr(cfg, key):
            row[key] = getattr(cfg, key)

    if evaluator is None and ppl_model is not None and ppl_tokenizer is not None:
        evaluator = GPT2Evaluator(
            ppl_model, ppl_tokenizer, device=device, batch_size=batch_size,
            decode_fn=lambda toks: decode_tokens(toks, ppl_tokenizer, mask_id),
            mask_id=mask_id)
    if evaluator is not None:
        try:
            texts = evaluator.decode(tokens)
            texts = [t for t in texts if isinstance(t, str) and t.strip()]
            ppls = [p for p in evaluator.score_texts(texts)
                    if np.isfinite(p)]
            if ppls:
                row["gen_ppl_mean"] = float(np.mean(ppls))
                row["gen_ppl_median"] = float(np.median(ppls))
                row["gen_ppl_status"] = "ok"
            else:
                row["gen_ppl_status"] = "no-scored-text"
        except Exception as exc:  # never lose a whole run to one scoring error
            row["gen_ppl_status"] = f"error: {type(exc).__name__}: {exc}"

    if return_samples:
        row["_samples"] = {"tokens": tokens, "nfe": nfe}
    return row


# ---------------------------------------------------------------------------
# ranking
# ---------------------------------------------------------------------------

def _has_finite_ppl(row):
    ppl = row.get("gen_ppl_mean")
    return ppl is not None and np.isfinite(ppl)


def _cost(row, use_ppl=None):
    """The value to minimise on a single consistent axis (gen_ppl or NFE)."""
    if use_ppl is None:
        use_ppl = _has_finite_ppl(row)
    if use_ppl:
        return float(row["gen_ppl_mean"]) if _has_finite_ppl(row) else float("inf")
    nfe = row.get("nfe_mean")
    return float(nfe) if nfe is not None and np.isfinite(nfe) else float("inf")


def pareto_frontier(rows):
    """Annotate rows with "pareto": the entropy / cost frontier.

    Entropy is maximised, and the cost axis is consistent across the table:
    generative perplexity whenever any row has a finite perplexity (rows with
    missing/failed perplexity get infinite cost so they cannot dominate scored
    rows), or NFE when perplexity is disabled for the whole sweep.
    """
    rows = list(rows)
    for row in rows:
        row["pareto"] = False
    use_ppl = any(_has_finite_ppl(r) for r in rows)
    costs = [_cost(r, use_ppl=use_ppl) for r in rows]
    for i, row in enumerate(rows):
        dominated = False
        for j, other in enumerate(rows):
            if i == j:
                continue
            better_cost = costs[j] < costs[i]
            equal_cost = costs[j] == costs[i]
            better_ent = other.get("entropy_mean", 0.0) > row.get("entropy_mean", 0.0)
            equal_ent = other.get("entropy_mean", 0.0) == row.get("entropy_mean", 0.0)
            if (equal_cost and better_ent) or (better_cost and (better_ent or equal_ent)):
                dominated = True
                break
        row["pareto"] = not dominated
    return rows


def format_leaderboard(rows, title=None):
    """Aligned text table of the configurations, best cost first."""
    head = ("config_id", "sampler", "entropy", "gen_ppl", "nfe", "s/sample", "pareto")
    widths = (36, 16, 9, 10, 9, 10, 6)

    def line(cells):
        out = []
        for cell, width in zip(cells, widths):
            text = str(cell)
            out.append(text if len(text) >= width else text + " " * (width - len(text)))
        return "  ".join(out).rstrip()

    lines = []
    if title:
        lines.append(title)
    lines.append(line(head))
    lines.append("  ".join("-" * w for w in widths))
    use_ppl = any(_has_finite_ppl(r) for r in rows)
    ordered = sorted(rows, key=lambda r: (_cost(r, use_ppl=use_ppl), -r.get("entropy_mean", 0.0)))
    for row in ordered:
        ppl = row.get("gen_ppl_mean")
        lines.append(line([
            row.get("config_id", ""),
            row.get("sampler", ""),
            f"{row.get('entropy_mean', 0.0):.3f}",
            "n/a" if ppl is None else f"{ppl:.2f}",
            f"{row.get('nfe_mean', 0.0):.1f}",
            f"{row.get('sec_per_sample', 0.0):.3f}",
            "*" if row.get("pareto") else "",
        ]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------

def _checkpoint_api():
    """model.inspect_checkpoint / model.load_checkpoint, imported lazily."""
    try:
        from model import inspect_checkpoint, load_checkpoint
    except ImportError as exc:
        raise RuntimeError(
            "model.py must export inspect_checkpoint() and load_checkpoint()") from exc
    return inspect_checkpoint, load_checkpoint


def resolve_checkpoint(source):
    """'mdlm-owt' is the shorthand for the Hugging Face MDLM checkpoint."""
    if source in ("mdlm-owt", "mdlm_owt", "owt"):
        return MDLM_OWT
    return source


def load_tuning_model(source, device="cuda", use_ema=True, cache_dir=None):
    """Load a checkpoint and its metadata through model.load_checkpoint."""
    _, load_checkpoint = _checkpoint_api()
    source = resolve_checkpoint(source)
    model, loaded_meta = load_checkpoint(source, device=device, causal=None,
                                         use_ema=use_ema, cache_dir=cache_dir)
    return model, dict(loaded_meta)


# ---------------------------------------------------------------------------
# diagnostic
# ---------------------------------------------------------------------------

def _model_vocab(model):
    """The vocabulary size of a loaded DiT, read off its embedding."""
    embed = getattr(model, "vocab_embed", None)
    weight = getattr(embed, "embedding", None)
    if weight is not None and hasattr(weight, "shape"):
        return int(weight.shape[0])
    return None


def run_diagnostic(model, data_path, device="cuda", blocks=64, batch_size=8,
                   corrupt_frac=0.05, seed=7, mask_id=MASK_ID, vocab_size=None,
                   placed_passes=12, repredict_passes=64):
    """Corruption AUROC of the three signals of diagnose.py.

    Calls the scoring functions of diagnose.py on the loaded checkpoint and
    returns {"repredict": {...}, "placed": {...}, "raw": {...}}, each with the
    AUROC of the signal and the fraction of positions it could score.
    """
    import diagnose
    from sklearn.metrics import roc_auc_score

    data = np.load(data_path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(data), min(blocks, len(data)), replace=False))
    vocab = int(vocab_size or _model_vocab(model) or GPT2_VOCAB)
    unigram = diagnose.unigram_distribution(data, vocab_size=vocab, mask_id=mask_id)
    gen = torch.Generator(device=device).manual_seed(seed)

    labels, sig = [], {"placed": [], "raw": [], "repredict": []}
    for start in range(0, len(idx), batch_size):
        x0 = data[idx[start: start + batch_size]].astype(np.int64)
        x_np, corrupt = diagnose.corrupt(x0, rng, unigram, corrupt_frac,
                                          vocab_size=vocab, mask_id=mask_id)
        x = torch.from_numpy(x_np).to(device)
        scores = {
            "raw": diagnose.score_raw(model, x, mask_id=mask_id, vocab_size=vocab),
            "placed": diagnose.score_placed(model, x, gen, mask_id=mask_id,
                                            vocab_size=vocab, passes=placed_passes),
            "repredict": diagnose.score_repredict(model, x, gen, mask_id=mask_id,
                                                  vocab_size=vocab,
                                                  passes=repredict_passes),
        }
        keep = torch.ones(x.shape, dtype=torch.bool)
        keep[:, [0, -1]] = False  # keep BOS/EOS
        for name, values in scores.items():
            sig[name].append(values.cpu()[keep])
        labels.append(torch.from_numpy(corrupt)[keep])

    y = torch.cat(labels).numpy()
    result = {}
    for name, chunks in sig.items():
        values = torch.cat(chunks).numpy()
        ok = ~np.isnan(values)  # positions never masked in the budget are dropped
        result[name] = {
            "auroc": float(roc_auc_score(y[ok], values[ok])),
            "coverage": float(ok.mean()),
        }
    return result


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def run_tuning(configs=None, checkpoint=None, model=None, checkpoint_meta=None,
               preset="quick", grid_kwargs=None, steps=128, n_samples=16, batch_size=4,
               out_dir="runs/tuning", seed=0, device="cuda", length=None,
               eval_model="gpt2", force_eval_model=False, save_samples=False,
               run_diagnostic=False, diag_data=None, diag_blocks=64, precision="fp64",
               mask_id=None, print_table=True, tokenizer=None):
    """Tune a checkpoint over a grid and write the results.

    Writes <out_dir>/tuning_results.csv and <out_dir>/tuning_results.json.
    With save_samples it also writes <out_dir>/samples/<config_id>.pt and
    <out_dir>/samples_preview.txt.
    """
    device = resolve_device(device)
    if model is None:
        if checkpoint is None:
            raise ValueError("pass either a checkpoint or an already loaded model")
        model, meta = load_tuning_model(checkpoint, device=device)
    else:
        meta = dict(checkpoint_meta or {"source": "in-memory"})
    if length is None:
        length = meta.get("max_len") or 1024
    if mask_id is None:
        mask_id = int(meta["mask_id"]) if meta.get("mask_id") is not None else MASK_ID

    if configs is None:
        configs = build_grid(preset, **(grid_kwargs or {}))

    ppl_model = ppl_tokenizer = None
    decoder_tokenizer = None
    decode_fn = None
    eval_mode = "disabled"
    eval_tokenizer_path = None
    eval_status = "none"
    if eval_model and str(eval_model).lower() != "none":
        vocab = meta.get("vocab_size")
        if vocab is not None and int(vocab) != GPT2_VOCAB_WITH_MASK and not force_eval_model:
            ckpt_path = meta.get("resolved_path") or meta.get("source") or checkpoint
            decoder_tokenizer, tok_source, tok_err = resolve_decoder_tokenizer(
                vocab, checkpoint_path=ckpt_path, tokenizer_path=tokenizer)
            if decoder_tokenizer is None:
                eval_status = (f"skipped: checkpoint vocabulary {vocab} != "
                               f"{GPT2_VOCAB_WITH_MASK}; {tok_err}")
            else:
                try:
                    ppl_model, ppl_tokenizer = load_eval_model(eval_model, device=device)
                    eos_id = _tokenizer_eos_id(decoder_tokenizer)
                    decode_fn = lambda toks: decode_generated_tokens(
                        toks, decoder_tokenizer, mask_id=mask_id, eos_id=eos_id,
                        vocab_size=vocab)
                    eval_tokenizer_path = tok_source
                    eval_mode = "decoded_text"
                    eval_status = "ok"
                except Exception as exc:
                    eval_status = f"error: {type(exc).__name__}: {exc}"
        else:
            try:
                ppl_model, ppl_tokenizer = load_eval_model(eval_model, device=device)
                eval_mode = "direct_tokens"
                eval_status = "ok"
            except Exception as exc:
                eval_status = f"error: {type(exc).__name__}: {exc}"

    evaluator = None
    if ppl_model is not None and ppl_tokenizer is not None:
        if decode_fn is None:
            decode_fn = lambda toks: decode_tokens(toks, ppl_tokenizer, mask_id)
        evaluator = GPT2Evaluator(ppl_model, ppl_tokenizer, device=device,
                                  batch_size=batch_size, decode_fn=decode_fn,
                                  mask_id=mask_id)

    rows, samples = [], []
    total = len(configs)
    for idx, entry in enumerate(configs, start=1):
        cfg = make_sampler_config(entry, steps, length=length, precision=precision)
        row = evaluate_config(model, cfg, n_samples=n_samples, batch_size=batch_size,
                              device=device, seed=seed, mask_id=mask_id,
                              ppl_model=ppl_model, ppl_tokenizer=ppl_tokenizer,
                              length=length, return_samples=save_samples,
                              evaluator=evaluator)
        samples.append(row.pop("_samples", None))
        rows.append(row)
        if print_table:
            ppl_s = "n/a" if row["gen_ppl_mean"] is None else f"{row['gen_ppl_mean']:.2f}"
            print(f"[{idx}/{total}] {row['config_id']}: ent={row['entropy_mean']:.3f} "
                  f"ppl={ppl_s} nfe={row['nfe_mean']:.1f} ({row['wall_seconds']:.1f}s)",
                  flush=True)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    pareto_frontier(rows)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if save_samples:
        _save_samples(out, rows, samples, ppl_tokenizer, mask_id, decode_fn=decode_fn)

    payload = {
        "checkpoint_meta": meta,
        "eval_model": eval_model if eval_model else "none",
        "eval_status": eval_status,
        "eval_mode": eval_mode,
        "eval_tokenizer": eval_tokenizer_path,
        "steps": int(steps),
        "n_samples": int(n_samples),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "diagnostic": None,
        "results": rows,
    }
    # Write tuning outputs BEFORE optional diagnostics so a diagnostic error
    # can never discard a completed sweep.
    (out / "tuning_results.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")
    if rows:
        fieldnames = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "tuning_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    diagnostic = None
    if run_diagnostic:
        data_path = Path(diag_data) if diag_data else _default_diag_data()
        if data_path is not None and data_path.exists():
            try:
                diag_fn = globals()["run_diagnostic"]
                diagnostic = diag_fn(model, data_path, device=device,
                                     blocks=diag_blocks, mask_id=mask_id,
                                     vocab_size=meta.get("vocab_size"))
            except Exception as exc:
                diagnostic = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            diagnostic = {"skipped": f"no diagnostic data at {data_path}"}
        payload["diagnostic"] = diagnostic
        (out / "tuning_results.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8")

    if print_table:
        print(format_leaderboard(rows, title=f"checkpoint: {meta.get('source', '?')} "
                                             f"steps: {steps} samples: {n_samples}"))
        print(f"\nwrote {out / 'tuning_results.csv'}")
        print(f"wrote {out / 'tuning_results.json'}")
    return payload


def _default_diag_data():
    """The OWT validation blocks used by diagnose.py, if they are there."""
    try:
        from sample import out_dir
        return out_dir() / "data" / "owt_valid_1024.npy"
    except Exception:
        return None


def _save_samples(out, rows, samples, tokenizer, mask_id, decode_fn=None):
    """Write the sampled tokens of every configuration, plus a text preview."""
    sdir = out / "samples"
    sdir.mkdir(parents=True, exist_ok=True)
    preview = []
    for row, sample_set in zip(rows, samples):
        if not sample_set:
            continue
        cid = row["config_id"]
        torch.save({"tokens": sample_set["tokens"], "nfe": sample_set["nfe"],
                    "config_id": cid, "sampler": row["sampler"]},
                   sdir / f"{cid}.pt")
        if decode_fn is not None:
            text = decode_fn(sample_set["tokens"][:1])[0]
            preview.append(f"===== {cid} =====\n{text}\n")
        elif tokenizer is not None:
            text = decode_tokens(sample_set["tokens"][:1], tokenizer, mask_id)[0]
            preview.append(f"===== {cid} =====\n{text}\n")
    if preview:
        (out / "samples_preview.txt").write_text("\n".join(preview), encoding="utf-8")


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(
        description="Automated inference-time tuning of the ReMDM samplers.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="mdlm-owt",
                    help="mdlm-owt, a local .safetensors/.ckpt/.pt file, or a HF repo")
    ap.add_argument("--preset", default="quick", choices=sorted(PRESETS))
    ap.add_argument("--steps", type=int, default=128, help="sampling steps T")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="runs/tuning", help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--length", type=int, help="sequence length (default: checkpoint max_len)")
    ap.add_argument("--eval-model", default="gpt2",
                    help="AR model for the generative perplexity, or 'none'")
    ap.add_argument("--force-eval-model", action="store_true",
                    help="score even when the checkpoint vocabulary is not GPT-2's")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer JSON (HF tokenizers) for decoded-text evaluation")
    ap.add_argument("--precision", default="fp64", choices=["fp64", "fp32", "bf16-official"])
    ap.add_argument("--save-samples", action="store_true")
    ap.add_argument("--run-diagnostic", action="store_true")
    ap.add_argument("--diag-data", help="token blocks for the corruption diagnostic")
    ap.add_argument("--diag-blocks", type=int, default=64)
    ap.add_argument("--list-presets", action="store_true")
    ap.add_argument("--samplers", nargs="*", help="custom preset: samplers to sweep")
    ap.add_argument("--etas", nargs="*", type=float)
    ap.add_argument("--nucleus-ps", nargs="*", type=float)
    ap.add_argument("--t-ons", nargs="*", type=float)
    ap.add_argument("--t-offs", nargs="*", type=float)
    ap.add_argument("--alpha-ons", nargs="*", type=float)
    ap.add_argument("--repredict-everys", nargs="*", type=int)
    ap.add_argument("--repredict-fracs", nargs="*", type=float)
    ap.add_argument("--repredict-temps", nargs="*", type=float)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.list_presets:
        for name, entries in PRESETS.items():
            print(f"{name:16s} {len(entries):3d} configurations")
        return 0

    grid_kwargs = {
        "samplers": args.samplers,
        "etas": args.etas,
        "nucleus_ps": args.nucleus_ps,
        "t_ons": args.t_ons,
        "t_offs": args.t_offs,
        "alpha_ons": args.alpha_ons,
        "repredict_everys": args.repredict_everys,
        "repredict_fracs": args.repredict_fracs,
        "repredict_temps": args.repredict_temps,
    }
    run_tuning(checkpoint=args.checkpoint, preset=args.preset,
               grid_kwargs=grid_kwargs, steps=args.steps, n_samples=args.n_samples,
               batch_size=args.batch_size, out_dir=args.out, seed=args.seed,
               device=args.device, length=args.length, eval_model=args.eval_model,
               force_eval_model=args.force_eval_model, save_samples=args.save_samples,
               run_diagnostic=args.run_diagnostic, diag_data=args.diag_data,
               diag_blocks=args.diag_blocks, precision=args.precision,
               tokenizer=args.tokenizer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
