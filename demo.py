"""Local FastAPI web demo for the ReMDM reproduction project.

Usage:
  python demo.py                          # live GPU server on http://127.0.0.1:8000
  python demo.py --no-gpu                 # CPU replay + results mode
  python demo.py --export-data            # write demo_ui/results_snapshot.json
  python demo.py --record-replays         # generate 3 GPU replays in demo_ui/replays/
"""
import argparse
import asyncio
import csv
import gc
import itertools
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import model as model_mod
import train as train_mod
from samplers import SAMPLERS, SamplerConfig, iter_sample

ROOT = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = ROOT / "runs"
DEFAULT_UI_DIR = ROOT / "demo_ui"

VALID_PRECISIONS = ("fp64", "fp32", "bf16-official")
EOS_GLYPH = "\u00b6"  # typographic pilcrow rendered for EOS/BOS markers

# Samplers whose schedule is steered by (t_on, t_off, alpha_on).
SCHEDULE_SAMPLERS = ("remdm-loop", "remdm-rescale", "remdm-repredict")

TS_OBJECTIVE_LABELS = {
    "continuous": "Continuous SUBS",
    "discrete": "Discrete SUBS",
    "discrete_nocarry": "Discrete D3PM no-carry",
    "unknown": "Unknown objective",
}

TS_DISCOVERED_LABELS = {
    "continuous": "TinyStories - Continuous SUBS (36.9M)",
    "discrete": "TinyStories - Discrete SUBS (36.9M)",
    "discrete_nocarry": "TinyStories - Discrete D3PM, no carry-over (36.9M)",
}

MODEL_SPECS = {
    "ts_cont": {
        "id": "ts_cont",
        "label": "TinyStories (36.9M)",
        "params": "36.9M",
        "paradigm": "diffusion",
        "lengths": [256],
        "default_length": 256,
        "default_steps": 256,
        "bos_id": 0,
        "eos_id": 0,
        "mask_id": train_mod.MASK,
    },
    "mdlm-owt": {
        "id": "mdlm-owt",
        "label": "MDLM OpenWebText (169.6M)",
        "params": "169.6M",
        "paradigm": "diffusion",
        "lengths": [256, 512, 1024],
        "default_length": 256,
        "default_steps": 256,
        "bos_id": 50256,
        "eos_id": 50256,
        "mask_id": model_mod.MASK_ID,
    },
    "gpt2-ar": {
        "id": "gpt2-ar",
        "label": "GPT-2 Small AR (124.4M)",
        "short_label": "gpt2-ar",
        "params": "124.4M",
        "paradigm": "ar",
        "kind": "hf-ar",
        "repo_id": "openai-community/gpt2",
        "vocab": 50257,
        "mask_id": None,
        "bos_id": 50256,
        "eos_id": 50256,
        "lengths": [256, 512, 1024],
        "default_length": 256,
        "default_steps": 256,
        "tokenizer": "gpt2",
        "objective": "Autoregressive (GPT-2)",
        "available": True,
    },
    "ts-ar": {
        "id": "ts-ar",
        "label": "TinyStories-33M AR (33.4M)",
        "short_label": "ts-ar",
        "params": "33.4M",
        "paradigm": "ar",
        "kind": "hf-ar",
        "repo_id": "roneneldan/TinyStories-33M",
        "vocab": 50257,
        "mask_id": None,
        "bos_id": 50256,
        "eos_id": 50256,
        "lengths": [256, 512],
        "default_length": 256,
        "default_steps": 256,
        "tokenizer": "gpt2",
        "objective": "Autoregressive (TinyStories)",
        "available": True,
    },
}

REPLAY_ORDER = [
    "owt_mdlm_vs_remdm_loop",
    "ts_middle_infill",
    "owt_fp64_vs_bf16",
]

# Published Paper Table 1 reference numbers (Wang et al., NeurIPS 2025, n = 5,000)
PAPER_TABLE1 = [
    ("human_owt", "Data (human OWT)", "human", None, {"mauve": 1.000, "gen_ppl": 14.8, "entropy": 5.44}),
    ("ar", "AR (T=1024)", "ar", 1024, {"mauve": 0.760, "gen_ppl": 12.1, "entropy": 5.22}),
    ("mdlm_T128", "MDLM (T=128)", "mdlm", 128, {"mauve": 0.015, "gen_ppl": 61.5, "entropy": 5.52}),
    ("fb_T128", "FB (T=128)", "fb", 128, {"mauve": 0.064, "gen_ppl": 42.8, "entropy": 5.44}),
    ("remdm-cap_T128_eta0.04", "ReMDM-cap (T=128, eta=0.04)", "remdm", 128, {"mauve": 0.057, "gen_ppl": 42.5, "entropy": 5.43}),
    ("mdlm_T512", "MDLM (T=512)", "mdlm", 512, {"mauve": 0.031, "gen_ppl": 53.0, "entropy": 5.48}),
    ("fb_T512", "FB (T=512)", "fb", 512, {"mauve": 0.100, "gen_ppl": 37.1, "entropy": 5.38}),
    ("remdm-cap_T512_eta0.04", "ReMDM-cap (T=512, eta=0.04)", "remdm", 512, {"mauve": 0.350, "gen_ppl": 21.1, "entropy": 5.21}),
    ("mdlm_T1024", "MDLM (T=1024)", "mdlm", 1024, {"mauve": 0.042, "gen_ppl": 51.3, "entropy": 5.46}),
    ("fb_T1024", "FB (T=1024)", "fb", 1024, {"mauve": 0.133, "gen_ppl": 33.8, "entropy": 5.35}),
    ("remdm-loop_T1024_eta0.02", "ReMDM-loop (T=1024, eta=0.02)", "remdm", 1024, {"mauve": 0.403, "gen_ppl": 28.6, "entropy": 5.38}),
]


def _read_score_csv(path: Path) -> dict:
    if not path.exists():
        return {}
    rows = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for rec in csv.DictReader(f):
            rows[rec["job"]] = {
                "job": rec["job"],
                "n": int(float(rec["n"])),
                "nfe": float(rec["nfe"]),
                "entropy": float(rec["entropy"]),
                "gen_ppl": float(rec["gen_ppl"]),
                "mauve": float(rec["mauve"]),
                "mauve_std": float(rec["mauve_std"]),
            }
    return rows


def _linear_interp(xs, ys, x):
    """Piecewise linear interpolation/extrapolation on sorted x values."""
    if not xs:
        return None
    if len(xs) == 1:
        return float(ys[0])
    if x <= xs[0]:
        i = 0
    elif x >= xs[-1]:
        i = len(xs) - 2
    else:
        i = 0
        while i < len(xs) - 2 and xs[i + 1] < x:
            i += 1
    dx = xs[i + 1] - xs[i]
    if abs(dx) < 1e-12:
        return float(ys[i])
    frac = (x - xs[i]) / dx
    return float(ys[i] + frac * (ys[i + 1] - ys[i]))


def build_results_payload(runs_dir: Path) -> dict | None:
    """Assemble all measured reproduction figures from runs/."""
    scores_dir = runs_dir / "scores"
    train_dir = runs_dir / "train"
    headline_path = scores_dir / "summary_headline_n5000.csv"
    if not headline_path.exists():
        return None

    headline = _read_score_csv(headline_path)
    bf16 = _read_score_csv(scores_dir / "summary_bf16_n5000.csv")
    s2 = _read_score_csv(scores_dir / "summary_s2_n5000.csv")
    sweep = _read_score_csv(scores_dir / "summary_sweep_n2000.csv")
    first25 = _read_score_csv(scores_dir / "summary_first25.csv")
    t2048 = _read_score_csv(scores_dir / "summary_t2048_n1000.csv")
    t2048_p85 = _read_score_csv(scores_dir / "summary_t2048_p085_n1000.csv")

    human_path = scores_dir / "ppl" / "human_owt_valid_n5000.json"
    human = json.loads(human_path.read_text(encoding="utf-8")) if human_path.exists() else None

    table1 = []
    for row_id, label, family, steps_t, paper_vals in PAPER_TABLE1:
        if row_id == "human_owt":
            fp64_entry = (
                {
                    "mauve": float(human.get("mauve", 1.0)),
                    "gen_ppl": float(human["gen_ppl"]),
                    "entropy": float(human["entropy"]),
                    "nfe": None,
                }
                if human
                else None
            )
            bf16_entry = None
            s2_entry = None
        else:
            fp64_raw = headline.get(row_id)
            bf16_raw = bf16.get(f"{row_id}_bf16")
            s2_raw = s2.get(f"{row_id}_s2")
            fp64_entry = (
                {
                    "mauve": fp64_raw["mauve"],
                    "mauve_std": fp64_raw["mauve_std"],
                    "gen_ppl": fp64_raw["gen_ppl"],
                    "entropy": fp64_raw["entropy"],
                    "nfe": fp64_raw["nfe"],
                }
                if fp64_raw
                else None
            )
            bf16_entry = (
                {
                    "mauve": bf16_raw["mauve"],
                    "mauve_std": bf16_raw["mauve_std"],
                    "gen_ppl": bf16_raw["gen_ppl"],
                    "entropy": bf16_raw["entropy"],
                    "nfe": bf16_raw["nfe"],
                }
                if bf16_raw
                else None
            )
            s2_entry = (
                {
                    "mauve": s2_raw["mauve"],
                    "mauve_std": s2_raw["mauve_std"],
                    "gen_ppl": s2_raw["gen_ppl"],
                    "entropy": s2_raw["entropy"],
                    "nfe": s2_raw["nfe"],
                }
                if s2_raw
                else None
            )

        seed_summary = None
        if fp64_entry and s2_entry:
            m1, m2 = fp64_entry["mauve"], s2_entry["mauve"]
            seed_summary = {
                "mauve_mean": 0.5 * (m1 + m2),
                "mauve_half_range": 0.5 * abs(m1 - m2),
                "gen_ppl_mean": 0.5 * (fp64_entry["gen_ppl"] + s2_entry["gen_ppl"]),
                "entropy_mean": 0.5 * (fp64_entry["entropy"] + s2_entry["entropy"]),
            }

        table1.append(
            {
                "id": row_id,
                "label": label,
                "family": family,
                "T": steps_t,
                "paper": paper_vals,
                "bf16": bf16_entry,
                "fp64": fp64_entry,
                "seed2": s2_entry,
                "seed_summary": seed_summary,
            }
        )

    # Matched-entropy sweep (n = 2,000)
    mdlm_curves = {"128": [], "512": [], "1024": []}
    for t_val in (128, 512, 1024):
        pts = []
        for p_val, suffix in ((0.8, "_p0.8"), (0.85, "_p0.85"), (0.9, "")):
            job = f"mdlm_T{t_val}{suffix}"
            row = sweep.get(job)
            if row and row["n"] == 2000:
                pts.append(
                    {
                        "job": job,
                        "T": t_val,
                        "p": p_val,
                        "nfe": row["nfe"],
                        "entropy": row["entropy"],
                        "gen_ppl": row["gen_ppl"],
                        "mauve": row["mauve"],
                        "mauve_std": row["mauve_std"],
                    }
                )
        pts.sort(key=lambda d: d["entropy"])
        mdlm_curves[str(t_val)] = pts

    remdm_specs = [
        ("remdm-cap_T128_eta0.04", 128, "ReMDM-cap T=128 (eta=0.04)"),
        ("remdm-cap_T512_eta0.01", 512, "ReMDM-cap T=512 (eta=0.01)"),
        ("remdm-cap_T512_eta0.02", 512, "ReMDM-cap T=512 (eta=0.02)"),
        ("remdm-cap_T512_eta0.03", 512, "ReMDM-cap T=512 (eta=0.03)"),
        ("remdm-cap_T512_eta0.04", 512, "ReMDM-cap T=512 (eta=0.04)"),
        ("remdm-loop_T1024_eta0.02", 1024, "ReMDM-loop T=1024 (eta=0.02)"),
    ]
    remdm_points = []
    for job, t_val, label in remdm_specs:
        row = sweep.get(job)
        if not row:
            continue
        curve = mdlm_curves[str(t_val)]
        xs = [c["entropy"] for c in curve]
        interp_m = _linear_interp(xs, [c["mauve"] for c in curve], row["entropy"])
        interp_p = _linear_interp(xs, [c["gen_ppl"] for c in curve], row["entropy"])
        ratio = row["mauve"] / interp_m if interp_m and interp_m > 0 else None
        remdm_points.append(
            {
                "job": job,
                "T": t_val,
                "label": label,
                "nfe": row["nfe"],
                "entropy": row["entropy"],
                "gen_ppl": row["gen_ppl"],
                "mauve": row["mauve"],
                "mauve_std": row["mauve_std"],
                "mdlm_interp_mauve": interp_m,
                "mdlm_interp_ppl": interp_p,
                "mauve_ratio": ratio,
            }
        )

    nfe_2000_specs = [
        ("remdm-cap_T512_eta0.02", "ReMDM-cap T=512 (eta=0.02)", "remdm"),
        ("mdlm_T1024_p0.85", "MDLM T=1024 (p=0.85)", "mdlm"),
        ("mdlm_T1024", "MDLM T=1024 (p=0.90)", "mdlm"),
        ("remdm-loop_T1024_eta0.02", "ReMDM-loop T=1024 (eta=0.02)", "remdm"),
    ]
    nfe_2000 = []
    for job, label, family in nfe_2000_specs:
        row = sweep.get(job)
        if row:
            nfe_2000.append(
                {
                    "job": job,
                    "label": label,
                    "family": family,
                    "n": row["n"],
                    "nfe": row["nfe"],
                    "entropy": row["entropy"],
                    "gen_ppl": row["gen_ppl"],
                    "mauve": row["mauve"],
                }
            )

    nfe_1000_pool = {**first25, **t2048, **t2048_p85}
    nfe_1000_specs = [
        ("mdlm_T1024", "MDLM T=1024 (p=0.90)", "mdlm"),
        ("mdlm_T2048", "MDLM T=2048 (p=0.90)", "mdlm"),
        ("mdlm_T2048_p0.85", "MDLM T=2048 (p=0.85)", "mdlm"),
        ("remdm-loop_T1024_eta0.02", "ReMDM-loop T=1024 (eta=0.02)", "remdm"),
        ("remdm-loop_T2048_eta0.02", "ReMDM-loop T=2048 (eta=0.02)", "remdm"),
    ]
    nfe_1000 = []
    for job, label, family in nfe_1000_specs:
        row = nfe_1000_pool.get(job)
        if row:
            nfe_1000.append(
                {
                    "job": job,
                    "label": label,
                    "family": family,
                    "n": row["n"],
                    "nfe": row["nfe"],
                    "entropy": row["entropy"],
                    "gen_ppl": row["gen_ppl"],
                    "mauve": row["mauve"],
                }
            )

    # Corruption diagnostic (500 blocks)
    diag_path = scores_dir / "diagnostic_500.json"
    diag_raw = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}
    diagnostic = {
        "blocks": diag_raw.get("blocks", 500),
        "corrupt_frac": diag_raw.get("corrupt_frac", 0.05),
        "n_tokens": diag_raw.get("n_tokens", 511000),
        "signals": [
            {
                "id": "repredict",
                "label": "Re-predict (2% masked)",
                "auroc": float(diag_raw.get("repredict", {}).get("auroc", 0.0)),
                "coverage": float(diag_raw.get("repredict", {}).get("coverage", 0.0)),
                "note": "Re-masks 2% of tokens and scores -p(token) with nearly full surrounding context.",
            },
            {
                "id": "placed",
                "label": "Placed confidence (ReMDM-conf)",
                "auroc": float(diag_raw.get("placed", {}).get("auroc", 0.0)),
                "coverage": float(diag_raw.get("placed", {}).get("coverage", 0.0)),
                "note": "Stored confidence from the random partial context when the token first unmasked.",
            },
            {
                "id": "raw",
                "label": "Raw logits (0% masked)",
                "auroc": float(diag_raw.get("raw", {}).get("auroc", 0.0)),
                "coverage": float(diag_raw.get("raw", {}).get("coverage", 0.0)),
                "note": "Direct denoiser logits on unmasked tokens. SUBS carry-over never trains these positions.",
            },
        ],
    }

    # TinyStories ablation (45,000 steps)
    eval_path = train_dir / "eval_summary.json"
    eval_raw = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    ts_meta = [
        ("ts_cont", "Continuous SUBS (T=0)", "Continuous-time SUBS"),
        ("ts_disc", "Discrete SUBS (T=1000)", "Discrete-time SUBS"),
        ("ts_disc_nocarry", "Discrete D3PM, no carry-over", "Discrete-time no carry-over"),
    ]
    curves = {}
    eval_table = []
    for name, label, objective in ts_meta:
        log_path = train_dir / name / "log.jsonl"
        val_by_step = {}
        final_hours = None
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                step = int(rec["step"])
                if "hours" in rec:
                    final_hours = float(rec["hours"])
                if "val_ppl" in rec:
                    val_by_step[step] = {
                        "step": step,
                        "val_ppl": float(rec["val_ppl"]),
                        "val_nelbo": float(rec["val_nelbo"]),
                    }
        curves[name] = [val_by_step[s] for s in sorted(val_by_step)]
        ev = eval_raw.get(name, {})
        eval_table.append(
            {
                "id": name,
                "label": label,
                "objective": objective,
                "hours": round(final_hours, 2) if final_hours is not None else None,
                "cont_subs_ppl": float(ev.get("cont_subs_ppl", 0.0)),
                "disc_subs_ppl": float(ev.get("disc_subs_ppl", 0.0)),
                "t0_recon_nll": float(ev.get("t0_recon_nll", 0.0)),
            }
        )

    return {
        "source": "live_runs",
        "table1": table1,
        "matched_entropy": {
            "mdlm_curves": mdlm_curves,
            "remdm_points": remdm_points,
            "nfe_2000": nfe_2000,
            "nfe_1000": nfe_1000,
        },
        "diagnostic": diagnostic,
        "tinystories": {
            "eval_table": eval_table,
            "curves": curves,
        },
    }


GPT2_SPLIT_UTF8 = {
    447: "",
    564: " ",
    246: "\u2018",
    247: "\u2019",
    250: "\u201c",
    251: "\u201d",
}


class TokenizerAdapter:
    """Uniform encode and cached per-token piece decoding for GPT-2 and TinyStories BPE."""

    def __init__(self, kind: str, raw_tok, eos_id: int):
        self.kind = kind
        self._tok = raw_tok
        self.eos_id = eos_id
        self._cache: dict[int, str] = {eos_id: EOS_GLYPH}
        if kind == "mdlm-owt":
            self._cache.update(GPT2_SPLIT_UTF8)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if self.kind == "ts_cont":
            return list(self._tok.encode(text).ids)
        return list(self._tok.encode(text, add_special_tokens=False))

    def piece(self, tok_id: int) -> str:
        cached = self._cache.get(tok_id)
        if cached is not None:
            return cached
        if self.kind == "ts_cont":
            txt = self._tok.decode([tok_id], skip_special_tokens=False)
        else:
            txt = self._tok.decode([tok_id])
        self._cache[tok_id] = txt
        return txt


def build_fixed_tensors(
    tok: TokenizerAdapter,
    model_name: str,
    length: int,
    start_text: str,
    end_text: str,
    spec: dict | None = None,
):
    """Build (init_ids, fixed_mask, fixed_positions, initial_tokens) or None when unprompted."""
    start_clean = (start_text or "").strip()
    end_clean = (end_text or "").strip()
    if not start_clean and not end_clean:
        return None

    spec = spec or MODEL_SPECS[model_name]
    bos_id = int(spec["bos_id"])
    mask_id = spec.get("mask_id")
    mask_id = -1 if mask_id is None else int(mask_id)

    start_ids = ([bos_id] + tok.encode(start_clean)) if start_clean else []
    end_ids = tok.encode(" " + end_clean) if end_clean else []

    if len(start_ids) + len(end_ids) > length - 8:
        raise ValueError(
            f"Prompt is too long ({len(start_ids) + len(end_ids)} tokens); "
            f"at least 8 positions must remain free in length {length}."
        )

    init_ids = torch.full((length,), mask_id, dtype=torch.long)
    fixed_mask = torch.zeros(length, dtype=torch.bool)

    for i, tid in enumerate(start_ids):
        init_ids[i] = tid
        fixed_mask[i] = True

    end_offset = length - len(end_ids)
    for j, tid in enumerate(end_ids):
        init_ids[end_offset + j] = tid
        fixed_mask[end_offset + j] = True

    fixed_positions = fixed_mask.nonzero(as_tuple=True)[0].tolist()
    initial_tokens = [[pos, tok.piece(int(init_ids[pos].item()))] for pos in fixed_positions]
    return init_ids, fixed_mask, fixed_positions, initial_tokens


def sequence_entropy(token_ids) -> float:
    arr = np.asarray(token_ids, dtype=np.int64)
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts.astype(np.float64) / arr.size
    return float(-(probs * np.log(probs)).sum())


def _arg(args, key, default=None):
    """Read a field from an argparse Namespace, a dict, or an omegaconf node."""
    if args is None:
        return default
    if isinstance(args, dict):
        return args.get(key, default)
    try:
        return getattr(args, key, default)
    except Exception:
        return default


def _objective_key(args) -> str:
    """Map training args onto continuous / discrete / discrete no-carry."""
    if args is None:
        return "unknown"
    no_carry = bool(_arg(args, "no_carry_over", False))
    try:
        t_discrete = int(_arg(args, "T", 0) or 0)
    except (TypeError, ValueError):
        t_discrete = 0
    if no_carry:
        return "discrete_nocarry"
    if t_discrete > 0:
        return "discrete"
    return "continuous"


def _format_step(step):
    """45000 -> "45k" for compact UI labels."""
    try:
        value = int(step)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    if value % 1000 == 0:
        return f"{value // 1000}k"
    return str(value)


def _checkpoint_header(path: Path) -> dict:
    """Read step/args from a .pt or .ckpt checkpoint without touching the GPU."""
    info = {"step": None, "args": None, "ok": False}
    state = None
    for kwargs in ({"mmap": True}, {}):
        try:
            state = torch.load(path, map_location="cpu", weights_only=False, **kwargs)
            break
        except Exception:
            state = None
    if state is None:
        return info
    try:
        if isinstance(state, dict):
            info["step"] = state.get("step")
            info["args"] = state.get("args") or state.get("hyper_parameters")
            info["ok"] = True
    finally:
        del state
    return info


def _safetensors_shapes(path: Path) -> dict:
    """Tensor name -> shape for a .safetensors file, without loading the data."""
    shapes = {}
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as handle:
            for key in handle.keys():
                try:
                    shapes[key] = list(handle.get_slice(key).get_shape())
                except Exception:
                    shapes[key] = list(handle.get_tensor(key).shape)
    except Exception:
        return {}
    return shapes


def _infer_arch(shapes: dict) -> dict:
    """Infer DiT hyper-parameters and parameter count from tensor shapes."""
    arch = {
        "vocab": None,
        "dim": None,
        "n_blocks": None,
        "n_heads": None,
        "cond_dim": None,
        "causal": False,
        "params": None,
    }
    if not shapes:
        return arch
    blocks = set()
    inv_freq = None
    total = 0
    for key, shape in shapes.items():
        count = 1
        for dim in shape:
            count *= int(dim)
        total += count
        if key.endswith("vocab_embed.embedding.weight") and len(shape) == 2:
            arch["vocab"], arch["dim"] = int(shape[0]), int(shape[1])
        if ".blocks." in key:
            head = key.split(".blocks.")[1].split(".")[0]
            if head.isdigit():
                blocks.add(int(head))
        if key.endswith("sigma_map.mlp.0.weight") and len(shape) == 2:
            arch["cond_dim"] = int(shape[0])
            arch["causal"] = False
        if key.endswith("rotary_emb.inv_freq"):
            inv_freq = int(shape[0])
    if blocks:
        arch["n_blocks"] = max(blocks) + 1
    if arch["dim"] and inv_freq and inv_freq > 0 and arch["dim"] % inv_freq == 0:
        arch["n_heads"] = arch["dim"] // inv_freq
    arch["params"] = total
    return arch


def _params_label(total) -> str:
    if not total:
        return "-"
    if total >= 1_000_000:
        return f"{total / 1_000_000:.1f}M"
    if total >= 1_000:
        return f"{total / 1_000:.1f}K"
    return str(total)


def _entry_defaults(name: str, entry: dict) -> dict:
    """Normalize a model registry entry so /api/status always exposes the same keys."""
    entry = dict(entry)
    entry.setdefault("id", name)
    entry.setdefault("label", name)
    entry.setdefault("short_label", name)
    entry.setdefault("params", "-")
    entry.setdefault("vocab", None)
    entry.setdefault("mask_id", None)
    entry.setdefault("lengths", [256])
    entry.setdefault("default_length", entry["lengths"][0])
    entry.setdefault("default_steps", 256)
    entry.setdefault("available", False)
    entry.setdefault("unavailable_reason", None)
    entry.setdefault("objective", None)
    entry.setdefault("step", None)
    entry.setdefault("tokenizer", "gpt2")
    entry.setdefault("custom", False)
    entry.setdefault("cached", None)
    entry.setdefault("kind", "custom")
    entry.setdefault("paradigm", "diffusion")
    return entry


def _parse_extra_checkpoints(extra) -> list[tuple[str, str]]:
    """Normalize --checkpoint values ("name=path" or "path") into (name, path)."""
    out: list[tuple[str, str]] = []
    for item in extra or []:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            out.append((str(item[0]), str(item[1])))
            continue
        text = str(item).strip()
        if not text:
            continue
        if "=" in text:
            name, path = text.split("=", 1)
            name, path = name.strip(), path.strip()
        else:
            path = text
            name = Path(path).stem
        if not name:
            name = Path(path).stem
        out.append((name, path))
    return out


class ModelManager:
    """Keeps at most one model loaded on CUDA and caches tokenizers."""

    def __init__(self, runs_dir: Path, gpu_mode: bool, extra_checkpoints=None, extra_ar_models=None):
        self.runs_dir = Path(runs_dir)
        self.cuda_available = torch.cuda.is_available()
        self.gpu_mode = bool(gpu_mode and self.cuda_available)
        self.gpu_name = torch.cuda.get_device_name(0) if self.cuda_available else None
        self.device = "cuda" if self.cuda_available else "cpu"
        self.loaded_model_name: str | None = None
        self._loaded_model = None
        self._tokenizers: dict[str, TokenizerAdapter] = {}
        self._tok_lock = threading.Lock()
        self._reg_lock = threading.Lock()
        self._registry: dict | None = None
        self._registry_sig = None
        self.extra_checkpoints = _parse_extra_checkpoints(extra_checkpoints)
        self.extra_ar_models = _parse_extra_checkpoints(extra_ar_models)
        self.run_lock = threading.Lock()
        self.cancel_event = threading.Event()
        self._active_cancel: threading.Event | None = None

    # ------------------------------------------------------------------
    # Dynamic checkpoint registry
    # ------------------------------------------------------------------
    def registry(self) -> dict:
        """Model id -> metadata; rebuilt only when the checkpoint set changes."""
        sig = self._registry_signature()
        with self._reg_lock:
            if self._registry is None or self._registry_sig != sig:
                self._registry = self._build_registry()
                self._registry_sig = sig
            return {name: dict(entry) for name, entry in self._registry.items()}

    def refresh_registry(self) -> dict:
        with self._reg_lock:
            self._registry = None
            self._registry_sig = None
        return self.registry()

    def model_availability(self) -> dict:
        """Backwards-compatible alias for the dynamic registry."""
        return self.registry()

    def public_models(self) -> dict:
        """Registry payload safe for public HTTP responses (strips local filesystem paths)."""
        return {
            name: {k: v for k, v in entry.items() if k != "path"}
            for name, entry in self.registry().items()
        }

    def _registry_signature(self) -> tuple:
        items = []
        train_dir = self.runs_dir / "train"
        if train_dir.exists():
            for run_dir in sorted(train_dir.iterdir()):
                ckpt = run_dir / "last.pt"
                if run_dir.is_dir() and ckpt.exists():
                    st = ckpt.stat()
                    items.append((str(ckpt), st.st_mtime_ns, st.st_size))
        for name, path in self.extra_checkpoints:
            try:
                st = Path(path).stat()
                items.append((name, str(path), st.st_mtime_ns, st.st_size))
            except OSError:
                items.append((name, str(path), None, None))
        for name, target in self.extra_ar_models:
            try:
                st = Path(target).stat()
                items.append(("ar", name, str(target), st.st_mtime_ns, st.st_size))
            except OSError:
                items.append(("ar", name, str(target), None, None))
        tok_path = self.runs_dir / "data" / "tinystories_bpe8k.json"
        try:
            st = tok_path.stat()
            items.append((str(tok_path), st.st_mtime_ns, st.st_size))
        except OSError:
            items.append((str(tok_path), None, None))
        return tuple(items)

    def _mdlm_cached(self) -> bool:
        local = ROOT / "pretrained" / "mdlm-owt" / "model.safetensors"
        if local.exists():
            return True
        try:
            from huggingface_hub import hf_hub_download

            hf_hub_download("kuleshov-group/mdlm-owt", "model.safetensors", local_files_only=True)
            return True
        except Exception:
            return False

    def _hf_ar_cached(self, repo_id: str) -> bool:
        """True if a causal-LM repo has weights mirrored in the local HF cache."""
        try:
            from huggingface_hub import hf_hub_download
        except Exception:
            return False
        for fname in ("model.safetensors", "pytorch_model.bin"):
            try:
                hf_hub_download(repo_id, fname, local_files_only=True)
                return True
            except Exception:
                continue
        return False

    def _build_registry(self) -> dict:
        reg: dict[str, dict] = {}
        ts_tok = self.runs_dir / "data" / "tinystories_bpe8k.json"
        for name, spec in MODEL_SPECS.items():
            entry = _entry_defaults(name, spec)
            if entry.get("paradigm") == "ar":
                entry["cached"] = self._hf_ar_cached(str(entry.get("repo_id") or ""))
                entry["available"] = True
            elif name == "ts_cont":
                entry["kind"] = "tinystories"
                entry["tokenizer"] = "tinystories"
                entry["vocab"] = train_mod.VOCAB
                entry["short_label"] = "ts_cont"
                entry["objective"] = TS_OBJECTIVE_LABELS["continuous"]
            else:
                entry["kind"] = "mdlm-owt"
                entry["tokenizer"] = "gpt2"
                entry["vocab"] = model_mod.VOCAB
                entry["short_label"] = "mdlm-owt"
                entry["objective"] = "MDLM (OpenWebText)"
                entry["cached"] = self._mdlm_cached()
                entry["available"] = True
            reg[name] = entry

        train_dir = self.runs_dir / "train"
        if train_dir.exists():
            for run_dir in sorted(train_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                ckpt = run_dir / "last.pt"
                if not ckpt.exists():
                    continue
                name = run_dir.name
                header = _checkpoint_header(ckpt)
                obj_key = _objective_key(header["args"])
                if name in reg:
                    entry = reg[name]
                else:
                    entry = _entry_defaults(
                        name,
                        {
                            "id": name,
                            "label": TS_DISCOVERED_LABELS.get(obj_key, f"TinyStories ({name})"),
                            "short_label": name,
                            "params": "36.9M",
                            "vocab": train_mod.VOCAB,
                            "mask_id": train_mod.MASK,
                            "bos_id": 0,
                            "eos_id": 0,
                            "lengths": [256],
                            "default_length": 256,
                            "default_steps": 256,
                        },
                    )
                entry["kind"] = "tinystories"
                entry["tokenizer"] = "tinystories"
                entry["path"] = str(ckpt)
                entry["step"] = header["step"]
                entry["objective"] = TS_OBJECTIVE_LABELS.get(obj_key, TS_OBJECTIVE_LABELS["unknown"])
                entry["available"] = ts_tok.exists()
                entry["unavailable_reason"] = (
                    None if ts_tok.exists() else f"Missing TinyStories tokenizer ({ts_tok.name})"
                )
                reg[name] = entry

        ts_entry = reg.get("ts_cont")
        if ts_entry is not None and "path" not in ts_entry:
            ckpt = self.runs_dir / "train" / "ts_cont" / "last.pt"
            ts_entry["path"] = str(ckpt)
            ts_entry["available"] = False
            ts_entry["unavailable_reason"] = "Missing TinyStories checkpoint for 'ts_cont'"

        for name, path in self.extra_checkpoints:
            reg[name] = self._custom_entry(name, Path(path))
        for name, target in self.extra_ar_models:
            reg[name] = self._extra_ar_entry(name, target)
        return reg

    def _custom_entry(self, name: str, path: Path) -> dict:
        entry = _entry_defaults(
            name,
            {
                "id": name,
                "label": f"{name} (custom checkpoint)",
                "short_label": name,
                "custom": True,
                "kind": "custom",
                "path": str(path),
                "cached": True,
            },
        )
        if not path.exists():
            entry["available"] = False
            entry["unavailable_reason"] = f"Checkpoint file not found for '{name}' ({path.name})"
            return entry

        header = {"step": None, "args": None, "ok": False}
        if path.suffix.lower() == ".safetensors":
            arch = _infer_arch(_safetensors_shapes(path))
        else:
            header = _checkpoint_header(path)
            shapes = {}
            state = None
            try:
                state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            except Exception:
                try:
                    state = torch.load(path, map_location="cpu", weights_only=False)
                except Exception:
                    state = None
            if isinstance(state, dict):
                sd = state.get("model") or state.get("state_dict") or state
                if isinstance(sd, dict):
                    shapes = {k: list(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
                del sd
            del state
            arch = _infer_arch(shapes)

        vocab = arch.get("vocab")
        args = header.get("args")
        entry["arch"] = arch
        entry["vocab"] = vocab
        entry["params"] = _params_label(arch.get("params"))
        entry["step"] = header.get("step")
        entry["objective"] = str(_arg(args, "objective", None) or "custom checkpoint")
        is_ts = vocab == train_mod.VOCAB
        entry["tokenizer"] = "tinystories" if is_ts else "gpt2"
        entry["bos_id"] = 0 if is_ts else 50256
        entry["eos_id"] = entry["bos_id"]
        mask_default = train_mod.MASK if is_ts else (vocab - 1 if vocab else model_mod.MASK_ID)
        try:
            entry["mask_id"] = int(_arg(args, "mask_id", None) or mask_default)
        except (TypeError, ValueError):
            entry["mask_id"] = mask_default
        try:
            max_len = int(_arg(args, "length", 0) or _arg(args, "max_len", 0) or 1024)
        except (TypeError, ValueError):
            max_len = 1024
        lengths = [256] if is_ts else [L for L in (256, 512, 1024) if L <= max_len] or [256]
        entry["lengths"] = lengths
        entry["default_length"] = lengths[0]
        entry["available"] = vocab is not None
        if vocab is None:
            entry["unavailable_reason"] = (
                "Could not infer the model architecture from the checkpoint tensors."
            )
        return entry

    def _extra_ar_entry(self, name: str, target: str) -> dict:
        """Register an extra AR model from a local checkpoint or an HF repo id."""
        path = Path(target)
        if path.exists() and path.is_file():
            entry = _entry_defaults(
                name,
                {
                    "id": name,
                    "label": f"{name} (AR checkpoint)",
                    "short_label": name,
                    "paradigm": "ar",
                    "custom": True,
                    "kind": "ar-ckpt",
                    "path": str(path),
                    "cached": True,
                    "mask_id": None,
                    "bos_id": 50256,
                    "eos_id": 50256,
                    "tokenizer": "gpt2",
                    "lengths": [256, 512, 1024],
                    "default_length": 256,
                    "default_steps": 256,
                    "available": True,
                },
            )
            header = {"step": None, "args": None, "ok": False}
            arch = {"vocab": None, "params": None}
            try:
                if path.suffix.lower() == ".safetensors":
                    arch = _infer_arch(_safetensors_shapes(path))
                else:
                    header = _checkpoint_header(path)
                    state = None
                    try:
                        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
                    except Exception:
                        try:
                            state = torch.load(path, map_location="cpu", weights_only=False)
                        except Exception:
                            state = None
                    if isinstance(state, dict):
                        sd = state.get("model") or state.get("state_dict") or state
                        shapes = {}
                        if isinstance(sd, dict):
                            shapes = {
                                k: list(v.shape) for k, v in sd.items() if hasattr(v, "shape")
                            }
                        del sd
                        arch = _infer_arch(shapes)
                    del state
            except Exception:
                pass
            vocab = arch.get("vocab") or 50257
            args = header.get("args")
            entry["arch"] = arch
            entry["vocab"] = int(vocab)
            entry["params"] = _params_label(arch.get("params"))
            entry["step"] = header.get("step")
            entry["objective"] = str(
                _arg(args, "objective", None) or "Autoregressive (checkpoint)"
            )
            entry["available"] = True
            entry["unavailable_reason"] = None
            return entry

        return _entry_defaults(
            name,
            {
                "id": name,
                "label": f"{name} (AR)",
                "short_label": name,
                "paradigm": "ar",
                "custom": True,
                "kind": "hf-ar",
                "repo_id": target,
                "tokenizer": target,
                "mask_id": None,
                "bos_id": 50256,
                "eos_id": 50256,
                "lengths": [256, 512, 1024],
                "default_length": 256,
                "default_steps": 256,
                "cached": self._hf_ar_cached(target),
                "available": True,
                "objective": f"Autoregressive ({target})",
            },
        )

    def ensure_available(self, model_name: str) -> dict:
        """Raise an actionable HTTP error before any SSE stream is opened."""
        reg = self.registry()
        entry = reg.get(model_name)
        if entry is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model: {model_name}. Known checkpoints: {', '.join(sorted(reg))}",
            )
        if not entry.get("available"):
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Checkpoint '{model_name}' is not available: "
                    f"{entry.get('unavailable_reason') or 'weights or tokenizer are missing'}."
                ),
            )
        return entry

    def get_tokenizer(self, model_name: str) -> TokenizerAdapter:
        with self._tok_lock:
            if model_name in self._tokenizers:
                return self._tokenizers[model_name]
            entry = self.registry().get(model_name)
            if entry is None:
                raise ValueError(f"Unknown model: {model_name}")
            if entry.get("tokenizer") == "tinystories":
                from tokenizers import Tokenizer

                tok_path = self.runs_dir / "data" / "tinystories_bpe8k.json"
                if not tok_path.exists():
                    raise RuntimeError(f"Missing TinyStories tokenizer ({tok_path.name})")
                raw = Tokenizer.from_file(str(tok_path))
                adapter = TokenizerAdapter("ts_cont", raw, eos_id=int(entry.get("eos_id", 0)))
            else:
                from transformers import AutoTokenizer

                if entry.get("tokenizer") == "gpt2":
                    hf_tok_id = "gpt2"
                else:
                    hf_tok_id = str(entry.get("tokenizer") or "gpt2")
                candidates = [hf_tok_id]
                if hf_tok_id == "gpt2":
                    candidates.append("openai-community/gpt2")
                raw = None
                for candidate in candidates:
                    try:
                        raw = AutoTokenizer.from_pretrained(candidate, local_files_only=True)
                        break
                    except Exception:
                        continue
                if raw is None:
                    raw = AutoTokenizer.from_pretrained(hf_tok_id)
                eos_id = getattr(raw, "eos_token_id", None)
                if eos_id is None:
                    eos_id = int(entry.get("eos_id", 50256))
                adapter = TokenizerAdapter("mdlm-owt", raw, eos_id=int(eos_id))
            self._tokenizers[model_name] = adapter
            return adapter

    def unload_model(self):
        if self._loaded_model is not None:
            del self._loaded_model
            self._loaded_model = None
            self.loaded_model_name = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load_model(self, model_name: str, device: str | None = None):
        device = device or self.device
        if self.loaded_model_name == model_name and self._loaded_model is not None:
            return self._loaded_model
        self.unload_model()
        entry = self.registry().get(model_name)
        if entry is None:
            raise ValueError(f"Unknown model: {model_name}")
        kind = entry.get("kind")

        if kind == "tinystories":
            ckpt_path = Path(entry.get("path") or (self.runs_dir / "train" / model_name / "last.pt"))
            if not ckpt_path.exists():
                raise RuntimeError(f"Missing TinyStories checkpoint for '{model_name}'")
            st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            m = train_mod.build_model()
            m.load_state_dict(st["model"])
            with torch.no_grad():
                for p, s in zip(m.parameters(), st["ema"]):
                    p.copy_(s)
            del st
            gc.collect()
            m = m.to(device).eval()
        elif kind == "mdlm-owt":
            try:
                from safetensors.torch import load_file

                local_path = ROOT / "pretrained" / "mdlm-owt" / "model.safetensors"
                if local_path.exists():
                    path = str(local_path)
                else:
                    from huggingface_hub import hf_hub_download

                    path = hf_hub_download(
                        "kuleshov-group/mdlm-owt", "model.safetensors", local_files_only=True
                    )
                sd = {k.removeprefix("backbone."): v for k, v in load_file(path).items()}
                m = model_mod.DiT()
                m.load_state_dict(sd, strict=True)
                m = m.to(device).eval()
            except Exception:
                m = model_mod.load_mdlm_owt(device=device)
        elif kind == "hf-ar":
            os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
            from transformers import AutoModelForCausalLM

            repo_id = str(entry.get("repo_id") or entry.get("tokenizer") or model_name)
            try:
                m = AutoModelForCausalLM.from_pretrained(repo_id, local_files_only=True)
            except Exception:
                m = AutoModelForCausalLM.from_pretrained(repo_id)
            m = m.to(device).eval()
        elif kind == "ar-ckpt":
            ckpt_path = Path(entry["path"])
            m = None
            loader = getattr(model_mod, "load_lightning_ckpt", None)
            if callable(loader):
                try:
                    m = loader(str(ckpt_path), causal=True, device=device)
                except Exception:
                    m = None
            if m is None:
                m = self._load_custom_checkpoint(entry, device, causal=True)
        else:
            m = self._load_custom_checkpoint(entry, device)

        self._loaded_model = m
        self.loaded_model_name = model_name
        return m

    def _load_custom_checkpoint(self, entry: dict, device: str, causal: bool | None = None):
        """Load an arbitrary local .safetensors / .pt / .ckpt MDLM checkpoint."""
        path = Path(entry["path"])
        delegate = getattr(model_mod, "load_checkpoint", None)
        if callable(delegate):
            net = delegate(str(path), device=device)
            if net is not None:
                return net

        arch = entry.get("arch") or {}
        vocab = arch.get("vocab")
        if not vocab:
            raise RuntimeError(f"Could not infer the model architecture for '{entry.get('id', path.name)}'")

        ema = None
        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            sd = {k.removeprefix("backbone."): v for k, v in load_file(str(path)).items()}
        else:
            pickle_module = getattr(model_mod, "_lenient_pickle", None)
            state = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
                pickle_module=pickle_module,
            )
            raw = state
            if isinstance(state, dict):
                raw = state.get("model") or state.get("state_dict") or state
                ema = state.get("ema")
            sd = {k.removeprefix("backbone."): v for k, v in raw.items()}
            del raw, state

        net = model_mod.DiT(
            vocab=int(vocab),
            dim=int(arch.get("dim") or 768),
            n_blocks=int(arch.get("n_blocks") or 12),
            n_heads=int(arch.get("n_heads") or 12),
            cond_dim=int(arch.get("cond_dim") or 128),
            causal=bool(arch.get("causal", False)) if causal is None else bool(causal),
        )
        net.load_state_dict(sd, strict=True)

        shadow = None
        if isinstance(ema, dict):
            shadow = ema.get("shadow_params")
        elif isinstance(ema, (list, tuple)):
            shadow = ema
        if shadow:
            params = [p for p in net.parameters() if p.requires_grad]
            if len(shadow) == len(params):
                with torch.no_grad():
                    for p, s in zip(params, shadow):
                        p.copy_(s)
        del sd
        gc.collect()
        return net.to(device).eval()


def iter_sample_ar(
    net,
    cfg: SamplerConfig,
    gen: torch.Generator,
    *,
    device: str,
    bos_id: int = 50256,
    fixed=None,
    cancel_event=None,
):
    """Autoregressive streaming generator with the same event schema as iter_sample."""
    L = int(cfg.length)
    T = max(1, int(cfg.steps))
    init_ids = None
    P = 0
    if fixed is not None:
        init_ids, fixed_mask = fixed
        mask_bool = fixed_mask.bool()
        while P < L and bool(mask_bool[P].item()):
            P += 1
        P = min(P, L)

    x = torch.full((L,), -1, dtype=torch.long, device=device)
    if P > 0 and init_ids is not None:
        x[:P] = init_ids[:P].to(device=device, dtype=torch.long)
    N = L - P

    def _accepts_kv(model) -> bool:
        import inspect

        fn = getattr(model, "forward", None) or model
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        if "past_key_values" in params and "use_cache" in params:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    use_kv = _accepts_kv(net)
    use_autocast = cfg.precision == "bf16-official" and str(device).startswith("cuda")

    def _run(fn):
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return fn()
            return fn()

    def _sample_token(logits):
        if cfg.precision == "fp64":
            work = logits.to(torch.float64)
        else:
            work = logits.to(torch.float32)
        work = torch.nan_to_num(work, nan=-1e9, posinf=1e4, neginf=-1e9)
        probs = torch.softmax(work, dim=-1)
        if cfg.nucleus_p < 1.0:
            order = torch.argsort(probs, descending=True)
            sorted_probs = probs[order]
            cum = torch.cumsum(sorted_probs, dim=-1)
            keep = torch.ones_like(sorted_probs, dtype=torch.bool)
            if sorted_probs.numel() > 1:
                keep[1:] = cum[:-1] <= float(cfg.nucleus_p)
            filtered_sorted = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
            total = filtered_sorted.sum()
            if float(total.item()) > 0.0:
                filtered_sorted = filtered_sorted / total
            probs = torch.zeros_like(probs)
            probs.scatter_(0, order, filtered_sorted)
        u = torch.rand((), generator=gen, device=probs.device, dtype=probs.dtype)
        cdf = torch.cumsum(probs, dim=-1)
        if float(cdf[-1].item()) > 0.0:
            cdf = cdf / cdf[-1]
        idx = torch.searchsorted(cdf, u.reshape(1), right=True).reshape(-1)[0]
        tok_id = int(idx.clamp(max=probs.numel() - 1).item())
        raw_conf = float(probs[tok_id].clamp(0.0, 1.0).item())
        conf = raw_conf if math.isfinite(raw_conf) else 0.0
        return tok_id, conf

    past = None
    next_logits = None
    kv_ready = False
    nfe = 0
    generated = 0

    def _generate_one():
        nonlocal past, next_logits, kv_ready, nfe
        pos = P + generated
        if use_kv:
            if not kv_ready:
                if P > 0:
                    prefill_ids = x[:P].unsqueeze(0)
                else:
                    prefill_ids = torch.tensor([[int(bos_id)]], dtype=torch.long, device=device)
                out = _run(lambda: net(input_ids=prefill_ids, past_key_values=None, use_cache=True))
                nfe += 1
                past = getattr(out, "past_key_values", None)
                next_logits = out.logits[0, -1, :]
                kv_ready = True
            tok_id, conf = _sample_token(next_logits)
            x[pos] = tok_id
            if pos + 1 < L:
                tok_tensor = torch.tensor([[tok_id]], dtype=torch.long, device=device)
                out = _run(lambda: net(input_ids=tok_tensor, past_key_values=past, use_cache=True))
                nfe += 1
                past = getattr(out, "past_key_values", past)
                next_logits = out.logits[0, -1, :]
        else:
            if P == 0 and pos == 0:
                context = torch.tensor([[int(bos_id)]], dtype=torch.long, device=device)
            elif P == 0:
                bos = torch.tensor([[int(bos_id)]], dtype=torch.long, device=device)
                context = torch.cat([bos, x[:pos].unsqueeze(0)], dim=1)
            else:
                context = x[:pos].unsqueeze(0)

            def _no_cache_forward():
                try:
                    return net(context, torch.zeros(1, device=device))
                except TypeError:
                    return net(context)

            out = _run(_no_cache_forward)
            logits = out.logits if hasattr(out, "logits") else out
            next_logits = logits[0, -1, :]
            nfe += 1
            tok_id, conf = _sample_token(next_logits)
            x[pos] = tok_id
        return pos, tok_id, conf

    for s in range(1, T + 1):
        target = N if s == T else int(round(s * N / T))
        unmasked_list = []
        unmasked_confs = []
        cancelled = False
        while generated < target:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            pos, tok_id, conf = _generate_one()
            generated += 1
            unmasked_list.append((int(pos), int(tok_id)))
            unmasked_confs.append(float(conf))
        yield {
            "step": s,
            "t": max(0.0, 1.0 - s / T),
            "x": x.clone(),
            "unmasked": unmasked_list,
            "unmasked_conf": unmasked_confs,
            "remasked": [],
            "nfe": nfe,
            "masked": N - generated,
        }
        if cancelled:
            break


def _validate_repredict(pane: dict, name: str) -> dict:
    """Validate the optional ReMDM-repredict knobs (only used when the sampler exists)."""
    try:
        every = int(pane.get("repredict_every", 16))
        frac = float(pane.get("repredict_frac", 0.05))
        temp = float(pane.get("repredict_temp", 1.0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid repredict parameter in {name}: {exc}")
    if every < 1:
        raise HTTPException(status_code=400, detail=f"{name}.repredict_every must be >= 1.")
    if not (0.0 < frac <= 1.0):
        raise HTTPException(status_code=400, detail=f"{name}.repredict_frac must be in (0, 1].")
    if not (temp > 0.0):
        raise HTTPException(status_code=400, detail=f"{name}.repredict_temp must be > 0.")
    return {"repredict_every": every, "repredict_frac": frac, "repredict_temp": temp}


def _validate_pane(
    pane: dict, name: str, steps: int, length: int, paradigm: str = "diffusion"
) -> tuple[dict, SamplerConfig]:
    if not isinstance(pane, dict):
        raise HTTPException(status_code=400, detail=f"Invalid {name} sampler config.")
    paradigm = paradigm or "diffusion"
    if paradigm == "ar":
        sampler = pane.get("sampler") or "ar"
        if sampler != "ar" and sampler not in SAMPLERS:
            raise HTTPException(status_code=400, detail=f"Unknown {name} sampler: {sampler}")
        precision = pane.get("precision", "fp64")
        if precision not in VALID_PRECISIONS:
            raise HTTPException(status_code=400, detail=f"Invalid {name} precision: {precision}")
        try:
            nucleus_p = float(pane.get("nucleus_p", 0.9))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid numeric parameter in {name}: {exc}")
        if not (0.0 < nucleus_p <= 1.0):
            raise HTTPException(status_code=400, detail=f"{name}.nucleus_p must be in (0, 1].")
        clean = {
            "sampler": "ar",
            "paradigm": "ar",
            "eta": 0.0,
            "nucleus_p": nucleus_p,
            "precision": precision,
            "t_on": 0.55,
            "t_off": 0.05,
            "alpha_on": 0.9,
        }
        cfg = SamplerConfig(
            sampler="ar",
            steps=steps,
            nucleus_p=nucleus_p,
            eta=0.0,
            t_on=0.55,
            t_off=0.05,
            alpha_on=0.9,
            length=length,
            precision=precision,
        )
        return clean, cfg

    sampler = pane.get("sampler", "mdlm")
    if sampler not in SAMPLERS:
        raise HTTPException(status_code=400, detail=f"Unknown {name} sampler: {sampler}")
    precision = pane.get("precision", "fp64")
    if precision not in VALID_PRECISIONS:
        raise HTTPException(status_code=400, detail=f"Invalid {name} precision: {precision}")
    try:
        eta = float(pane.get("eta", 0.0))
        nucleus_p = float(pane.get("nucleus_p", 0.9))
        t_on = float(pane.get("t_on", 0.55))
        t_off = float(pane.get("t_off", 0.05))
        alpha_on = float(pane.get("alpha_on", 0.9))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid numeric parameter in {name}: {exc}")
    if not (0.0 <= eta <= 1.0):
        raise HTTPException(status_code=400, detail=f"{name}.eta must be in [0, 1].")
    if not (0.0 < nucleus_p <= 1.0):
        raise HTTPException(status_code=400, detail=f"{name}.nucleus_p must be in (0, 1].")
    if not (0.0 < t_off < t_on < 1.0):
        raise HTTPException(status_code=400, detail=f"{name} requires 0 < t_off < t_on < 1.")
    if not (0.1 <= alpha_on < 1.0):
        raise HTTPException(status_code=400, detail=f"{name}.alpha_on must be in [0.1, 1).")

    clean = {
        "sampler": sampler,
        "paradigm": "diffusion",
        "eta": eta,
        "nucleus_p": nucleus_p,
        "precision": precision,
        "t_on": t_on,
        "t_off": t_off,
        "alpha_on": alpha_on,
    }
    cfg_kwargs = dict(
        sampler=sampler,
        steps=steps,
        nucleus_p=nucleus_p,
        eta=eta,
        t_on=t_on,
        t_off=t_off,
        alpha_on=alpha_on,
        length=length,
        precision=precision,
    )
    if sampler == "remdm-repredict":
        repredict = _validate_repredict(pane, name)
        fields = getattr(SamplerConfig, "__dataclass_fields__", {})
        for key, value in repredict.items():
            clean[key] = value
            if key in fields:
                cfg_kwargs[key] = value
    cfg = SamplerConfig(**cfg_kwargs)
    return clean, cfg


class StreamPlan:
    """Validated stream request with per-model tokenizers and pinned prompt tensors."""

    def __init__(self, meta, left_cfg, right_cfg, tokenizers, fixed):
        self.meta = meta
        self.left_cfg = left_cfg
        self.right_cfg = right_cfg
        self.tokenizers = tokenizers
        self.fixed = fixed

    @property
    def left_model(self) -> str:
        return self.meta["left"]["model"]

    @property
    def right_model(self):
        right = self.meta.get("right")
        return right["model"] if right else None

    @property
    def same_model(self) -> bool:
        right = self.right_model
        return right is None or right == self.left_model

    def tok(self, model_name: str) -> TokenizerAdapter:
        return self.tokenizers[model_name]

    def fixed_for(self, model_name: str):
        return self.fixed.get(model_name)

    def __iter__(self):
        """Backwards-compatible 5-tuple: (meta, left_cfg, right_cfg, tok, fixed_info)."""
        primary = self.left_model
        yield self.meta
        yield self.left_cfg
        yield self.right_cfg
        yield self.tokenizers[primary]
        yield self.fixed.get(primary)


def _resolve_pane_model(payload: dict, side: str, default_model: str) -> str:
    """left.model / right.model override the top-level model (full backwards compat)."""
    pane = payload.get(side)
    if isinstance(pane, dict):
        name = pane.get("model")
        if name:
            return str(name)
    return default_model


def _validate_stream_payload(payload: dict, mgr: ModelManager) -> StreamPlan:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    mode = payload.get("mode", "compare")
    if mode not in ("single", "compare"):
        raise HTTPException(status_code=400, detail="mode must be 'single' or 'compare'.")

    top_model = str(payload.get("model", "ts_cont"))
    left_model = _resolve_pane_model(payload, "left", top_model)
    right_model = _resolve_pane_model(payload, "right", top_model) if mode == "compare" else None

    # Availability is validated before any SSE stream is opened.
    left_entry = mgr.ensure_available(left_model)
    right_entry = mgr.ensure_available(right_model) if right_model else None

    try:
        length = int(payload.get("length", left_entry["default_length"]))
        steps = int(payload.get("steps", left_entry["default_steps"]))
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid integer parameter: {exc}")

    for entry, name in ((left_entry, left_model), (right_entry, right_model)):
        if entry is None:
            continue
        if length not in entry["lengths"]:
            raise HTTPException(
                status_code=400,
                detail=f"Length {length} is not valid for {name} (allowed: {entry['lengths']}).",
            )
    if not (32 <= steps <= 1024):
        raise HTTPException(status_code=400, detail="steps must be between 32 and 1024.")

    left_meta, left_cfg = _validate_pane(
        payload.get("left") or {"sampler": "mdlm"},
        "left",
        steps,
        length,
        paradigm=left_entry.get("paradigm", "diffusion"),
    )
    right_meta, right_cfg = (None, None)
    if mode == "compare":
        right_raw = payload.get("right")
        if not right_raw:
            raise HTTPException(status_code=400, detail="right sampler config is required in compare mode.")
        right_meta, right_cfg = _validate_pane(
            right_raw,
            "right",
            steps,
            length,
            paradigm=right_entry.get("paradigm", "diffusion"),
        )

    start_text = str(payload.get("start_text", "") or "")
    end_text = str(payload.get("end_text", "") or "")

    tokenizers = {}
    fixed = {}
    for name, entry in ((left_model, left_entry), (right_model, right_entry)):
        if name is None or name in tokenizers:
            continue
        try:
            tok = mgr.get_tokenizer(name)
            pane_end = "" if entry.get("paradigm") == "ar" else end_text
            fixed_info = build_fixed_tensors(tok, name, length, start_text, pane_end, spec=entry)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except (RuntimeError, ImportError, OSError) as exc:
            raise HTTPException(status_code=503, detail=_sanitize_error_message(str(exc)))
        tokenizers[name] = tok
        fixed[name] = fixed_info

    left_meta["model"] = left_model
    if right_meta is not None:
        right_meta["model"] = right_model

    ar_suffix_ignored = False
    if end_text.strip():
        if left_entry.get("paradigm") == "ar":
            left_meta["ar_suffix_ignored"] = True
            ar_suffix_ignored = True
        if right_entry is not None and right_entry.get("paradigm") == "ar":
            right_meta["ar_suffix_ignored"] = True
            ar_suffix_ignored = True

    meta = {
        "mode": mode,
        "model": left_model,
        "length": length,
        "steps": steps,
        "seed": seed,
        "start_text": start_text.strip(),
        "end_text": end_text.strip(),
        "ar_suffix_ignored": ar_suffix_ignored,
        "left": left_meta,
    }
    if right_meta is not None:
        meta["right"] = right_meta

    return StreamPlan(meta, left_cfg, right_cfg, tokenizers, fixed)


_SSE_KEEPALIVE_S = 2.0
_PATH_REDACT_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s'\",;)]+|/(?:home|Users|root|var|tmp|opt)/[^\s'\",;)]+)"
)


def _sanitize_error_message(msg: str) -> str:
    """Redact local filesystem paths before returning error text to HTTP/SSE clients."""
    return _PATH_REDACT_RE.sub("<path>", str(msg))


class _CombinedCancel:
    """Checks both a per-run cancel event and the manager-level cancel event."""

    def __init__(self, run_ev: threading.Event, mgr_ev: threading.Event):
        self._run_ev = run_ev
        self._mgr_ev = mgr_ev

    def is_set(self) -> bool:
        return self._run_ev.is_set() or self._mgr_ev.is_set()


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _list_replays(ui_dir: Path) -> list[dict]:
    replays_dir = ui_dir / "replays"
    if not replays_dir.exists():
        return []
    found = {}
    for path in replays_dir.glob("*.json"):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = obj.get("id", path.stem)
        meta = obj.get("meta", {})
        found[rid] = {
            "id": rid,
            "title": obj.get("title", rid),
            "subtitle": obj.get("subtitle", ""),
            "model": meta.get("model"),
            "mode": meta.get("mode", "compare"),
            "length": meta.get("length"),
            "steps": meta.get("steps"),
        }
    ordered = [found[rid] for rid in REPLAY_ORDER if rid in found]
    for rid in sorted(found):
        if rid not in REPLAY_ORDER:
            ordered.append(found[rid])
    return ordered


def _load_tuning_payload(runs_dir: Path, ui_dir: Path) -> dict | None:
    """Return sanitizer-friendly tuning sweep results when any are available."""
    candidates = []
    tuning_dir = Path(runs_dir) / "tuning"
    if tuning_dir.exists():
        candidates.extend(sorted(tuning_dir.glob("*/tuning_results.json")))
    candidates.append(Path(ui_dir) / "tuning_snapshot.json")
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        data = dict(data)
        data.pop("eval_tokenizer", None)
        meta = data.get("checkpoint_meta")
        if isinstance(meta, dict):
            redacted_keys = {"resolved_path", "path", "cwd", "checkpoint_path"}
            meta = {k: v for k, v in meta.items() if k not in redacted_keys}
            src = meta.get("source")
            if isinstance(src, str) and (Path(src).is_absolute() or "\\" in src or ":" in src):
                meta["source"] = Path(src).parent.name or Path(src).name
            data["checkpoint_meta"] = meta
        data["source"] = (
            f"runs/tuning/{path.parent.name}/tuning_results.json"
            if path.name == "tuning_results.json"
            else "demo_ui/tuning_snapshot.json"
        )
        return data
    return None


def create_app(
    gpu_mode: bool | None = None,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    ui_dir: Path = DEFAULT_UI_DIR,
    extra_checkpoints=None,
    extra_ar_models=None,
) -> FastAPI:
    runs_dir = Path(runs_dir)
    ui_dir = Path(ui_dir)
    effective_gpu = torch.cuda.is_available() if gpu_mode is None else bool(gpu_mode)
    mgr = ModelManager(
        runs_dir=runs_dir,
        gpu_mode=effective_gpu,
        extra_checkpoints=extra_checkpoints,
        extra_ar_models=extra_ar_models,
    )

    app = FastAPI(title="ReMDM Lab", docs_url=None, redoc_url=None)
    app.state.mgr = mgr
    if ui_dir.exists():
        app.mount("/static", StaticFiles(directory=str(ui_dir)), name="static")

    @app.get("/")
    def index():
        idx = ui_dir / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="demo_ui/index.html not found.")
        return FileResponse(idx)

    @app.get("/favicon.ico")
    def favicon():
        ico = ui_dir / "favicon.ico"
        if not ico.exists():
            raise HTTPException(status_code=404, detail="favicon.ico not found.")
        return FileResponse(ico, media_type="image/x-icon")

    @app.get("/api/status")
    def api_status():
        return {
            "cuda_available": mgr.cuda_available,
            "gpu_mode": mgr.gpu_mode,
            "gpu_name": mgr.gpu_name,
            "loaded_model": mgr.loaded_model_name,
            "busy": mgr.run_lock.locked(),
            "models": mgr.public_models(),
            "replays": _list_replays(ui_dir),
            "samplers": list(SAMPLERS),
            "precisions": list(VALID_PRECISIONS),
            "device": mgr.device,
        }

    @app.get("/api/results")
    def api_results():
        tuning = _load_tuning_payload(runs_dir, ui_dir)
        live = build_results_payload(runs_dir)
        if live is not None:
            if tuning is not None:
                live["tuning"] = tuning
            return JSONResponse(live)
        snap_path = ui_dir / "results_snapshot.json"
        if snap_path.exists():
            data = json.loads(snap_path.read_text(encoding="utf-8"))
            data["source"] = "snapshot"
            if tuning is not None:
                data["tuning"] = tuning
            return JSONResponse(data)
        raise HTTPException(
            status_code=404,
            detail="Neither runs/scores/ nor demo_ui/results_snapshot.json is available.",
        )

    @app.get("/api/replays/{replay_id}")
    def api_replay(replay_id: str):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", replay_id):
            raise HTTPException(status_code=400, detail="Invalid replay id.")
        path = ui_dir / "replays" / f"{replay_id}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Replay '{replay_id}' not found.")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @app.post("/api/stop")
    def api_stop():
        active = mgr._active_cancel
        if active is not None:
            active.set()
        mgr.cancel_event.set()
        return {"ok": True}

    @app.post("/api/tokenize_budget")
    async def api_tokenize_budget(request: Request):
        """Live prompt token budget: how many positions the pinned prompt consumes."""
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON request body.")
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

        model_name = str(payload.get("model", "ts_cont"))
        entry = mgr.registry().get(model_name)
        if entry is None:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")
        try:
            length = int(payload.get("length", entry["default_length"]))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="length must be an integer.")
        if length < 8:
            raise HTTPException(status_code=400, detail="length must be >= 8.")

        try:
            tok = mgr.get_tokenizer(model_name)
        except (RuntimeError, ValueError, ImportError, OSError) as exc:
            raise HTTPException(status_code=503, detail=_sanitize_error_message(str(exc)))

        start_clean = str(payload.get("start_text", "") or "").strip()
        end_clean = str(payload.get("end_text", "") or "").strip()
        start_ids = ([int(entry["bos_id"])] + tok.encode(start_clean)) if start_clean else []
        ar_suffix_ignored = bool(entry.get("paradigm") == "ar" and end_clean)
        if ar_suffix_ignored:
            end_ids = []
        else:
            end_ids = tok.encode(" " + end_clean) if end_clean else []
        used = len(start_ids) + len(end_ids)
        max_allowed = max(0, length - 8)
        ok = used <= max_allowed
        message = (
            f"{used} of {max_allowed} prompt tokens used (length {length} keeps 8 positions free)."
            if ok
            else (
                f"Prompt is too long: {used} tokens exceeds the {max_allowed} allowed "
                f"for length {length}."
            )
        )
        if ar_suffix_ignored:
            message += " AR model ignores ending text."
        return {
            "model": model_name,
            "length": length,
            "start_tokens": len(start_ids),
            "end_tokens": len(end_ids),
            "bos_pinned": bool(start_clean),
            "used": used,
            "limit": max_allowed,
            "max_allowed": max_allowed,
            "ok": ok,
            "ar_suffix_ignored": ar_suffix_ignored,
            "message": message,
        }

    @app.post("/api/stream")
    async def api_stream(request: Request):
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON request body.")

        plan = _validate_stream_payload(payload, mgr)
        meta = plan.meta

        if not mgr.gpu_mode:
            raise HTTPException(
                status_code=503,
                detail="GPU live generation is disabled or CUDA is unavailable. Use Saved Replays instead.",
            )

        if not mgr.run_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Another generation is already running.")

        run_cancel = threading.Event()
        mgr.cancel_event.clear()
        mgr._active_cancel = run_cancel
        cancel_guard = _CombinedCancel(run_cancel, mgr.cancel_event)
        loop = asyncio.get_running_loop()
        async_q: asyncio.Queue = asyncio.Queue()
        stream_end = object()
        disconnected_event = threading.Event()

        def signal_run_cancel() -> None:
            run_cancel.set()
            if mgr._active_cancel is run_cancel:
                mgr.cancel_event.set()

        def emit(chunk: str) -> None:
            if disconnected_event.is_set() or loop.is_closed():
                return
            try:
                loop.call_soon_threadsafe(async_q.put_nowait, chunk)
            except RuntimeError:
                pass

        def producer() -> None:
            t0 = time.perf_counter()
            try:
                device = mgr.device
                registry = mgr.registry()
                left_model = plan.left_model
                right_model = plan.right_model
                same_model = plan.same_model
                tok_left = plan.tok(left_model)
                tok_right = plan.tok(right_model) if right_model else tok_left
                fixed_left = plan.fixed_for(left_model)
                fixed_right = plan.fixed_for(right_model) if right_model else None

                init_payload = {
                    "meta": meta,
                    "fixed_positions": fixed_left[2] if fixed_left is not None else [],
                    "initial_tokens": fixed_left[3] if fixed_left is not None else [],
                }
                if right_model and not same_model:
                    init_payload["right_fixed_positions"] = (
                        fixed_right[2] if fixed_right is not None else []
                    )
                    init_payload["right_initial_tokens"] = (
                        fixed_right[3] if fixed_right is not None else []
                    )
                emit(_sse("init", init_payload))

                def fixed_arg_for(info):
                    return (info[0], info[1]) if info is not None else None

                def load_with_progress(model_name: str, side: str):
                    if mgr.loaded_model_name != model_name:
                        emit(
                            _sse(
                                "progress",
                                {"phase": "loading", "side": side, "model": model_name},
                            )
                        )
                    return mgr.load_model(model_name, device=device)

                def make_pane_iter(net, model_name, cfg, gen, info):
                    entry = registry.get(model_name, {})
                    fixed_arg = fixed_arg_for(info)
                    if entry.get("paradigm") == "ar":
                        return iter_sample_ar(
                            net,
                            cfg,
                            gen,
                            device=device,
                            bos_id=int(entry.get("bos_id", 50256)),
                            fixed=fixed_arg,
                            cancel_event=cancel_guard,
                        )
                    return iter_sample(
                        net,
                        cfg,
                        gen,
                        device=device,
                        mask_id=entry.get("mask_id"),
                        fixed=fixed_arg,
                    )

                def pane_payload(ev, last, tok):
                    if ev is not None:
                        return {
                            "changes": [[p, tok.piece(tid)] for p, tid in ev["unmasked"]],
                            "confs": ev.get("unmasked_conf", []),
                            "remasked": ev["remasked"],
                            "remask_count": len(ev["remasked"]),
                            "nfe": ev["nfe"],
                            "masked": ev["masked"],
                        }
                    if last is not None:
                        return {
                            "changes": [],
                            "confs": [],
                            "remasked": [],
                            "remask_count": 0,
                            "nfe": last["nfe"],
                            "masked": last["masked"],
                        }
                    return None

                track = {"left": None, "right": None, "remasks_left": 0, "remasks_right": 0}

                def build_step(ev_l, ev_r):
                    if ev_l is not None:
                        track["left"] = ev_l
                        track["remasks_left"] += len(ev_l["remasked"])
                    if ev_r is not None:
                        track["right"] = ev_r
                        track["remasks_right"] += len(ev_r["remasked"])
                    step_num = ev_l["step"] if ev_l is not None else ev_r["step"]
                    t_val = ev_l["t"] if ev_l is not None else ev_r["t"]
                    panes = {}
                    p_left = pane_payload(ev_l, track["left"], tok_left)
                    if p_left is not None:
                        panes["left"] = p_left
                    if meta["mode"] == "compare":
                        p_right = pane_payload(ev_r, track["right"], tok_right)
                        if p_right is not None:
                            panes["right"] = p_right
                    return _sse(
                        "step",
                        {"step": step_num, "t": round(float(t_val), 5), "panes": panes},
                    )

                gen_left = torch.Generator(device).manual_seed(meta["seed"])
                cancelled = False
                total_steps = meta["steps"]

                if same_model:
                    net = load_with_progress(left_model, "left")
                    if cancel_guard.is_set():
                        cancelled = True
                    else:
                        it_left = make_pane_iter(net, left_model, plan.left_cfg, gen_left, fixed_left)
                        if meta["mode"] == "compare":
                            gen_right = torch.Generator(device).manual_seed(meta["seed"])
                            it_right = make_pane_iter(
                                net, right_model, plan.right_cfg, gen_right, fixed_right
                            )
                            pair_iter = itertools.zip_longest(it_left, it_right)
                        else:
                            pair_iter = ((ev, None) for ev in it_left)
                        for ev_l, ev_r in pair_iter:
                            if cancel_guard.is_set():
                                cancelled = True
                                break
                            emit(build_step(ev_l, ev_r))
                else:
                    # Two checkpoints: keep peak VRAM at one model by running left
                    # to completion, unloading it, then streaming the right pane.
                    left_events = []
                    net = load_with_progress(left_model, "left")
                    if cancel_guard.is_set():
                        cancelled = True
                    else:
                        it_left = make_pane_iter(net, left_model, plan.left_cfg, gen_left, fixed_left)
                        for ev in it_left:
                            if cancel_guard.is_set():
                                cancelled = True
                                break
                            buffered = dict(ev)
                            if "x" in buffered and hasattr(buffered["x"], "detach"):
                                buffered["x"] = buffered["x"].detach().cpu()
                            left_events.append(buffered)
                            if ev["step"] == 1 or ev["step"] % 8 == 0 or ev["step"] >= total_steps:
                                emit(
                                    _sse(
                                        "progress",
                                        {
                                            "phase": "left",
                                            "model": left_model,
                                            "step": ev["step"],
                                            "steps": total_steps,
                                        },
                                    )
                                )
                    mgr.unload_model()
                    if cancelled or cancel_guard.is_set():
                        cancelled = True
                        if not disconnected_event.is_set():
                            for ev in left_events:
                                emit(build_step(ev, None))
                    else:
                        gen_right = torch.Generator(device).manual_seed(meta["seed"])
                        net = load_with_progress(right_model, "right")
                        if cancel_guard.is_set():
                            cancelled = True
                            if not disconnected_event.is_set():
                                for ev in left_events:
                                    emit(build_step(ev, None))
                        else:
                            it_right = make_pane_iter(
                                net, right_model, plan.right_cfg, gen_right, fixed_right
                            )
                            for ev_l, ev_r in itertools.zip_longest(left_events, it_right):
                                if cancel_guard.is_set():
                                    cancelled = True
                                    break
                                emit(build_step(ev_l, ev_r))
                            emit(
                                _sse(
                                    "progress",
                                    {
                                        "phase": "done",
                                        "model": right_model,
                                        "step": total_steps,
                                        "steps": total_steps,
                                    },
                                )
                            )

                final_info = {}
                last_left = track["left"]
                last_right = track["right"]

                def final_entropy(ev):
                    arr = ev["x"].detach().cpu().numpy()
                    arr = arr[arr >= 0]
                    if arr.size == 0:
                        return 0.0
                    return round(sequence_entropy(arr), 4)

                if last_left is not None:
                    final_info["left"] = {
                        "nfe": last_left["nfe"],
                        "entropy": final_entropy(last_left),
                        "remasks": track["remasks_left"],
                    }
                if meta["mode"] == "compare" and last_right is not None:
                    final_info["right"] = {
                        "nfe": last_right["nfe"],
                        "entropy": final_entropy(last_right),
                        "remasks": track["remasks_right"],
                    }

                emit(
                    _sse(
                        "done",
                        {
                            "cancelled": cancelled,
                            "elapsed_s": round(time.perf_counter() - t0, 2),
                            "final": final_info,
                        },
                    )
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                emit(_sse("error", {"message": _sanitize_error_message(str(exc))}))
            except Exception as exc:
                emit(_sse("error", {"message": f"{type(exc).__name__}: {_sanitize_error_message(str(exc))}"}))
            finally:
                if mgr._active_cancel is run_cancel:
                    mgr._active_cancel = None
                mgr.run_lock.release()
                if not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(async_q.put_nowait, stream_end)
                    except RuntimeError:
                        pass

        worker = threading.Thread(target=producer, name="remdm-stream-worker", daemon=True)
        try:
            worker.start()
        except Exception:
            if mgr._active_cancel is run_cancel:
                mgr._active_cancel = None
            mgr.run_lock.release()
            raise

        async def event_stream():
            finished = False
            last_disc_check = time.monotonic()
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(async_q.get(), timeout=_SSE_KEEPALIVE_S)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            disconnected_event.set()
                            signal_run_cancel()
                            break
                        yield ": keepalive\n\n"
                        last_disc_check = time.monotonic()
                        continue
                    if item is stream_end:
                        finished = True
                        break
                    now = time.monotonic()
                    if now - last_disc_check >= 0.25:
                        last_disc_check = now
                        if await request.is_disconnected():
                            disconnected_event.set()
                            signal_run_cancel()
                            break
                    yield item
            finally:
                if not finished:
                    disconnected_event.set()
                    signal_run_cancel()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def export_results_snapshot(runs_dir: Path = DEFAULT_RUNS_DIR, ui_dir: Path = DEFAULT_UI_DIR) -> Path:
    data = build_results_payload(runs_dir)
    if data is None:
        raise RuntimeError(f"Could not find runs/scores/summary_headline_n5000.csv under {runs_dir}")
    data["source"] = "snapshot"
    ui_dir.mkdir(parents=True, exist_ok=True)
    out = ui_dir / "results_snapshot.json"
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out


def _record_single_replay(mgr: ModelManager, spec: dict, out_dir: Path) -> Path:
    plan = _validate_stream_payload(spec["request"], mgr)
    meta, left_cfg, right_cfg, tok, fixed_info = plan
    model_name = plan.left_model
    device = mgr.device
    mask_id = mgr.registry()[model_name]["mask_id"]
    net = mgr.load_model(model_name, device=device)

    fixed_arg = (fixed_info[0], fixed_info[1]) if fixed_info is not None else None
    fixed_positions = fixed_info[2] if fixed_info is not None else []
    initial_tokens = fixed_info[3] if fixed_info is not None else []

    gen_left = torch.Generator(device).manual_seed(meta["seed"])
    it_left = iter_sample(net, left_cfg, gen_left, device=device, mask_id=mask_id, fixed=fixed_arg)
    gen_right = torch.Generator(device).manual_seed(meta["seed"])
    it_right = iter_sample(net, right_cfg, gen_right, device=device, mask_id=mask_id, fixed=fixed_arg)

    frames = []
    last_left = None
    last_right = None
    remasks_left = 0
    remasks_right = 0

    for ev_l, ev_r in itertools.zip_longest(it_left, it_right):
        if ev_l is not None:
            last_left = ev_l
            remasks_left += len(ev_l["remasked"])
        if ev_r is not None:
            last_right = ev_r
            remasks_right += len(ev_r["remasked"])

        step_num = ev_l["step"] if ev_l is not None else ev_r["step"]
        t_val = ev_l["t"] if ev_l is not None else ev_r["t"]
        l_changes = [[p, tok.piece(tid)] for p, tid in ev_l["unmasked"]] if ev_l is not None else []
        l_confs = ev_l.get("unmasked_conf", []) if ev_l is not None else []
        l_rem = ev_l["remasked"] if ev_l is not None else []
        r_changes = [[p, tok.piece(tid)] for p, tid in ev_r["unmasked"]] if ev_r is not None else []
        r_confs = ev_r.get("unmasked_conf", []) if ev_r is not None else []
        r_rem = ev_r["remasked"] if ev_r is not None else []

        frames.append(
            {
                "step": step_num,
                "t": round(float(t_val), 5),
                "panes": {
                    "left": {
                        "changes": l_changes,
                        "confs": l_confs,
                        "remasked": l_rem,
                        "remask_count": len(l_rem),
                        "nfe": last_left["nfe"],
                        "masked": last_left["masked"],
                    },
                    "right": {
                        "changes": r_changes,
                        "confs": r_confs,
                        "remasked": r_rem,
                        "remask_count": len(r_rem),
                        "nfe": last_right["nfe"],
                        "masked": last_right["masked"],
                    },
                },
            }
        )

    payload = {
        "id": spec["id"],
        "title": spec["title"],
        "subtitle": spec["subtitle"],
        "meta": meta,
        "fixed_positions": fixed_positions,
        "initial_tokens": initial_tokens,
        "frames": frames,
        "final": {
            "left": {
                "nfe": last_left["nfe"],
                "entropy": round(sequence_entropy(last_left["x"].cpu().numpy()), 4),
                "remasks": remasks_left,
            },
            "right": {
                "nfe": last_right["nfe"],
                "entropy": round(sequence_entropy(last_right["x"].cpu().numpy()), 4),
                "remasks": remasks_right,
            },
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{spec['id']}.json"
    out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return out


def record_preset_replays(runs_dir: Path = DEFAULT_RUNS_DIR, ui_dir: Path = DEFAULT_UI_DIR) -> list[Path]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to record preset GPU replays.")
    mgr = ModelManager(runs_dir=runs_dir, gpu_mode=True)
    presets = [
        {
            "id": "owt_mdlm_vs_remdm_loop",
            "title": "OWT: MDLM vs ReMDM-loop",
            "subtitle": "mdlm-owt, L=256, T=512, fp64, same seed",
            "request": {
                "mode": "compare",
                "model": "mdlm-owt",
                "length": 256,
                "steps": 512,
                "seed": 42,
                "start_text": "Researchers studying discrete diffusion models noticed that",
                "end_text": "",
                "left": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
                "right": {"sampler": "remdm-loop", "eta": 0.02, "nucleus_p": 0.9, "precision": "fp64"},
            },
        },
        {
            "id": "owt_fp64_vs_bf16",
            "title": "OWT: fp64 vs bf16-official",
            "subtitle": "mdlm-owt, L=256, T=128, unconditional top-p stall",
            "request": {
                "mode": "compare",
                "model": "mdlm-owt",
                "length": 256,
                "steps": 128,
                "seed": 12,
                "start_text": "",
                "end_text": "",
                "left": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
                "right": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "bf16-official"},
            },
        },
        {
            "id": "ts_middle_infill",
            "title": "TinyStories: Middle Infilling",
            "subtitle": "ts_cont (36.9M), L=256, T=256, pinned opening + ending",
            "request": {
                "mode": "compare",
                "model": "ts_cont",
                "length": 256,
                "steps": 256,
                "seed": 7,
                "start_text": "Once upon a time, a curious little fox found a bright blue key beside the river.",
                "end_text": "From that day on, the fox and the little bird shared every adventure in the woods.",
                "left": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
                "right": {"sampler": "remdm-cap", "eta": 0.04, "nucleus_p": 0.9, "precision": "fp64"},
            },
        },
    ]
    out_paths = []
    replays_dir = ui_dir / "replays"
    for spec in presets:
        t0 = time.perf_counter()
        p = _record_single_replay(mgr, spec, replays_dir)
        kb = p.stat().st_size / 1024
        print(f"Recorded {p.name} ({kb:.1f} KB) in {time.perf_counter() - t0:.1f}s")
        out_paths.append(p)
    mgr.unload_model()
    return out_paths


def _prewarm_ar_backend() -> None:
    """Import transformers modeling modules on the main thread before serving.

    Prevents lazy native-DLL loading (e.g. scipy/OpenBLAS via modeling_utils)
    inside SSE worker threads and disables background safetensors conversion
    HTTP threads for legacy `.bin` checkpoints.
    """
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    try:
        import transformers.modeling_utils  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="ReMDM interactive demo server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-gpu", action="store_true", help="Disable live GPU sampling (replay + results mode)")
    ap.add_argument("--export-data", action="store_true", help="Export runs/ results to demo_ui/results_snapshot.json")
    ap.add_argument("--record-replays", action="store_true", help="Record the 3 preset GPU replays to demo_ui/replays/")
    ap.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="[NAME=]PATH",
        help="Register an extra local MDLM checkpoint (.safetensors/.pt/.ckpt); repeatable",
    )
    ap.add_argument(
        "--ar-model",
        action="append",
        default=[],
        metavar="[NAME=]MODEL_ID_OR_PATH",
        help="Register an extra AR model (HF repo id or local AR checkpoint); repeatable",
    )
    args = ap.parse_args()

    if args.export_data:
        out = export_results_snapshot()
        print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
        if not args.record_replays:
            return

    if args.record_replays:
        record_preset_replays()
        return

    import uvicorn

    if not args.no_gpu:
        _prewarm_ar_backend()

    app = create_app(
        gpu_mode=not args.no_gpu,
        extra_checkpoints=args.checkpoint,
        extra_ar_models=args.ar_model,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
