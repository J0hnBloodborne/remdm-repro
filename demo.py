"""Local FastAPI web demo for the ReMDM reproduction project.

Usage:
  python demo.py                          # live GPU server on http://127.0.0.1:8000
  python demo.py --no-gpu                 # CPU replay + results mode
  python demo.py --export-data            # write demo_ui/results_snapshot.json
  python demo.py --record-replays         # generate 3 GPU replays in demo_ui/replays/
"""
import argparse
import csv
import gc
import itertools
import json
import math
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

MODEL_SPECS = {
    "ts_cont": {
        "id": "ts_cont",
        "label": "TinyStories (36.9M)",
        "params": "36.9M",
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
        "lengths": [256, 512, 1024],
        "default_length": 256,
        "default_steps": 256,
        "bos_id": 50256,
        "eos_id": 50256,
        "mask_id": model_mod.MASK_ID,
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


def build_fixed_tensors(tok: TokenizerAdapter, model_name: str, length: int, start_text: str, end_text: str):
    """Build (init_ids, fixed_mask, fixed_positions, initial_tokens) or None when unprompted."""
    start_clean = (start_text or "").strip()
    end_clean = (end_text or "").strip()
    if not start_clean and not end_clean:
        return None

    spec = MODEL_SPECS[model_name]
    bos_id = spec["bos_id"]
    mask_id = spec["mask_id"]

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


class ModelManager:
    """Keeps at most one model loaded on CUDA and caches tokenizers."""

    def __init__(self, runs_dir: Path, gpu_mode: bool):
        self.runs_dir = runs_dir
        self.cuda_available = torch.cuda.is_available()
        self.gpu_mode = bool(gpu_mode and self.cuda_available)
        self.gpu_name = torch.cuda.get_device_name(0) if self.cuda_available else None
        self.loaded_model_name: str | None = None
        self._loaded_model = None
        self._tokenizers: dict[str, TokenizerAdapter] = {}
        self._tok_lock = threading.Lock()
        self.run_lock = threading.Lock()
        self.cancel_event = threading.Event()

    def model_availability(self) -> dict:
        ts_ckpt = self.runs_dir / "train" / "ts_cont" / "last.pt"
        ts_tok = self.runs_dir / "data" / "tinystories_bpe8k.json"
        out = {}
        for name, spec in MODEL_SPECS.items():
            entry = dict(spec)
            if name == "ts_cont":
                entry["available"] = ts_ckpt.exists() and ts_tok.exists()
            else:
                entry["available"] = True
            out[name] = entry
        return out

    def get_tokenizer(self, model_name: str) -> TokenizerAdapter:
        with self._tok_lock:
            if model_name in self._tokenizers:
                return self._tokenizers[model_name]
            if model_name == "ts_cont":
                from tokenizers import Tokenizer

                tok_path = self.runs_dir / "data" / "tinystories_bpe8k.json"
                if not tok_path.exists():
                    raise RuntimeError(f"Missing TinyStories tokenizer at {tok_path}")
                raw = Tokenizer.from_file(str(tok_path))
                adapter = TokenizerAdapter("ts_cont", raw, eos_id=0)
            elif model_name == "mdlm-owt":
                from transformers import AutoTokenizer

                try:
                    raw = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
                except OSError:
                    raw = AutoTokenizer.from_pretrained("gpt2")
                adapter = TokenizerAdapter("mdlm-owt", raw, eos_id=50256)
            else:
                raise ValueError(f"Unknown model: {model_name}")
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

    def load_model(self, model_name: str, device: str = "cuda"):
        if self.loaded_model_name == model_name and self._loaded_model is not None:
            return self._loaded_model
        self.unload_model()
        if model_name == "ts_cont":
            ckpt_path = self.runs_dir / "train" / "ts_cont" / "last.pt"
            if not ckpt_path.exists():
                raise RuntimeError(f"Missing TinyStories checkpoint at {ckpt_path}")
            st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            m = train_mod.build_model()
            m.load_state_dict(st["model"])
            with torch.no_grad():
                for p, s in zip(m.parameters(), st["ema"]):
                    p.copy_(s)
            del st
            gc.collect()
            m = m.to(device).eval()
        elif model_name == "mdlm-owt":
            try:
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file

                path = hf_hub_download(
                    "kuleshov-group/mdlm-owt", "model.safetensors", local_files_only=True
                )
                sd = {k.removeprefix("backbone."): v for k, v in load_file(path).items()}
                m = model_mod.DiT()
                m.load_state_dict(sd, strict=True)
                m = m.to(device).eval()
            except Exception:
                m = model_mod.load_mdlm_owt(device=device)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        self._loaded_model = m
        self.loaded_model_name = model_name
        return m


def _validate_pane(pane: dict, name: str, steps: int, length: int) -> tuple[dict, SamplerConfig]:
    if not isinstance(pane, dict):
        raise HTTPException(status_code=400, detail=f"Invalid {name} sampler config.")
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
        "eta": eta,
        "nucleus_p": nucleus_p,
        "precision": precision,
        "t_on": t_on,
        "t_off": t_off,
        "alpha_on": alpha_on,
    }
    cfg = SamplerConfig(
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
    return clean, cfg


def _validate_stream_payload(payload: dict, mgr: ModelManager):
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    mode = payload.get("mode", "compare")
    if mode not in ("single", "compare"):
        raise HTTPException(status_code=400, detail="mode must be 'single' or 'compare'.")

    model_name = payload.get("model", "ts_cont")
    if model_name not in MODEL_SPECS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")
    spec = MODEL_SPECS[model_name]

    try:
        length = int(payload.get("length", spec["default_length"]))
        steps = int(payload.get("steps", spec["default_steps"]))
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid integer parameter: {exc}")

    if length not in spec["lengths"]:
        raise HTTPException(
            status_code=400,
            detail=f"Length {length} is not valid for {model_name} (allowed: {spec['lengths']}).",
        )
    if not (32 <= steps <= 1024):
        raise HTTPException(status_code=400, detail="steps must be between 32 and 1024.")

    left_meta, left_cfg = _validate_pane(
        payload.get("left") or {"sampler": "mdlm"}, "left", steps, length
    )
    right_meta, right_cfg = (None, None)
    if mode == "compare":
        right_raw = payload.get("right")
        if not right_raw:
            raise HTTPException(status_code=400, detail="right sampler config is required in compare mode.")
        right_meta, right_cfg = _validate_pane(right_raw, "right", steps, length)

    start_text = str(payload.get("start_text", "") or "")
    end_text = str(payload.get("end_text", "") or "")

    try:
        tok = mgr.get_tokenizer(model_name)
        fixed_info = build_fixed_tensors(tok, model_name, length, start_text, end_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    meta = {
        "mode": mode,
        "model": model_name,
        "length": length,
        "steps": steps,
        "seed": seed,
        "start_text": start_text.strip(),
        "end_text": end_text.strip(),
        "left": left_meta,
    }
    if right_meta is not None:
        meta["right"] = right_meta

    return meta, left_cfg, right_cfg, tok, fixed_info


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


def create_app(
    gpu_mode: bool | None = None,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    ui_dir: Path = DEFAULT_UI_DIR,
) -> FastAPI:
    runs_dir = Path(runs_dir)
    ui_dir = Path(ui_dir)
    effective_gpu = torch.cuda.is_available() if gpu_mode is None else bool(gpu_mode)
    mgr = ModelManager(runs_dir=runs_dir, gpu_mode=effective_gpu)

    app = FastAPI(title="ReMDM Lab", docs_url=None, redoc_url=None)
    if ui_dir.exists():
        app.mount("/static", StaticFiles(directory=str(ui_dir)), name="static")

    @app.get("/")
    def index():
        idx = ui_dir / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="demo_ui/index.html not found.")
        return FileResponse(idx)

    @app.get("/api/status")
    def api_status():
        return {
            "cuda_available": mgr.cuda_available,
            "gpu_mode": mgr.gpu_mode,
            "gpu_name": mgr.gpu_name,
            "loaded_model": mgr.loaded_model_name,
            "busy": mgr.run_lock.locked(),
            "models": mgr.model_availability(),
            "replays": _list_replays(ui_dir),
        }

    @app.get("/api/results")
    def api_results():
        live = build_results_payload(runs_dir)
        if live is not None:
            return JSONResponse(live)
        snap_path = ui_dir / "results_snapshot.json"
        if snap_path.exists():
            data = json.loads(snap_path.read_text(encoding="utf-8"))
            data["source"] = "snapshot"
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
        mgr.cancel_event.set()
        return {"ok": True}

    @app.post("/api/stream")
    async def api_stream(request: Request):
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON request body.")

        meta, left_cfg, right_cfg, tok, fixed_info = _validate_stream_payload(payload, mgr)

        if not mgr.gpu_mode:
            raise HTTPException(
                status_code=503,
                detail="GPU live generation is disabled or CUDA is unavailable. Use Saved Replays instead.",
            )

        if not mgr.run_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Another generation is already running.")

        mgr.cancel_event.clear()

        def event_stream():
            t0 = time.perf_counter()
            try:
                model_name = meta["model"]
                mask_id = MODEL_SPECS[model_name]["mask_id"]
                net = mgr.load_model(model_name, device="cuda")

                fixed_arg = (fixed_info[0], fixed_info[1]) if fixed_info is not None else None
                fixed_positions = fixed_info[2] if fixed_info is not None else []
                initial_tokens = fixed_info[3] if fixed_info is not None else []

                yield _sse(
                    "init",
                    {
                        "meta": meta,
                        "fixed_positions": fixed_positions,
                        "initial_tokens": initial_tokens,
                    },
                )

                gen_left = torch.Generator("cuda").manual_seed(meta["seed"])
                it_left = iter_sample(net, left_cfg, gen_left, device="cuda", mask_id=mask_id, fixed=fixed_arg)

                if meta["mode"] == "compare":
                    gen_right = torch.Generator("cuda").manual_seed(meta["seed"])
                    it_right = iter_sample(net, right_cfg, gen_right, device="cuda", mask_id=mask_id, fixed=fixed_arg)
                    pair_iter = itertools.zip_longest(it_left, it_right)
                else:
                    pair_iter = ((ev, None) for ev in it_left)

                last_left = None
                last_right = None
                remasks_left = 0
                remasks_right = 0
                cancelled = False

                for ev_l, ev_r in pair_iter:
                    if mgr.cancel_event.is_set():
                        cancelled = True
                        break

                    if ev_l is not None:
                        last_left = ev_l
                        remasks_left += len(ev_l["remasked"])
                    if ev_r is not None:
                        last_right = ev_r
                        remasks_right += len(ev_r["remasked"])

                    step_num = ev_l["step"] if ev_l is not None else ev_r["step"]
                    t_val = ev_l["t"] if ev_l is not None else ev_r["t"]

                    panes = {}
                    if ev_l is not None:
                        panes["left"] = {
                            "changes": [[p, tok.piece(tid)] for p, tid in ev_l["unmasked"]],
                            "remasked": ev_l["remasked"],
                            "nfe": ev_l["nfe"],
                            "masked": ev_l["masked"],
                        }
                    elif last_left is not None:
                        panes["left"] = {
                            "changes": [],
                            "remasked": [],
                            "nfe": last_left["nfe"],
                            "masked": last_left["masked"],
                        }

                    if meta["mode"] == "compare":
                        if ev_r is not None:
                            panes["right"] = {
                                "changes": [[p, tok.piece(tid)] for p, tid in ev_r["unmasked"]],
                                "remasked": ev_r["remasked"],
                                "nfe": ev_r["nfe"],
                                "masked": ev_r["masked"],
                            }
                        elif last_right is not None:
                            panes["right"] = {
                                "changes": [],
                                "remasked": [],
                                "nfe": last_right["nfe"],
                                "masked": last_right["masked"],
                            }

                    yield _sse("step", {"step": step_num, "t": round(float(t_val), 5), "panes": panes})

                final_info = {}
                if last_left is not None:
                    final_info["left"] = {
                        "nfe": last_left["nfe"],
                        "entropy": round(sequence_entropy(last_left["x"].cpu().numpy()), 4),
                        "remasks": remasks_left,
                    }
                if meta["mode"] == "compare" and last_right is not None:
                    final_info["right"] = {
                        "nfe": last_right["nfe"],
                        "entropy": round(sequence_entropy(last_right["x"].cpu().numpy()), 4),
                        "remasks": remasks_right,
                    }

                yield _sse(
                    "done",
                    {
                        "cancelled": cancelled,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "final": final_info,
                    },
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                yield _sse("error", {"message": str(exc)})
            finally:
                mgr.run_lock.release()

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
    meta, left_cfg, right_cfg, tok, fixed_info = _validate_stream_payload(spec["request"], mgr)
    model_name = meta["model"]
    mask_id = MODEL_SPECS[model_name]["mask_id"]
    net = mgr.load_model(model_name, device="cuda")

    fixed_arg = (fixed_info[0], fixed_info[1]) if fixed_info is not None else None
    fixed_positions = fixed_info[2] if fixed_info is not None else []
    initial_tokens = fixed_info[3] if fixed_info is not None else []

    gen_left = torch.Generator("cuda").manual_seed(meta["seed"])
    it_left = iter_sample(net, left_cfg, gen_left, device="cuda", mask_id=mask_id, fixed=fixed_arg)
    gen_right = torch.Generator("cuda").manual_seed(meta["seed"])
    it_right = iter_sample(net, right_cfg, gen_right, device="cuda", mask_id=mask_id, fixed=fixed_arg)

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
        l_rem = ev_l["remasked"] if ev_l is not None else []
        r_changes = [[p, tok.piece(tid)] for p, tid in ev_r["unmasked"]] if ev_r is not None else []
        r_rem = ev_r["remasked"] if ev_r is not None else []

        frames.append(
            {
                "step": step_num,
                "t": round(float(t_val), 5),
                "panes": {
                    "left": {
                        "changes": l_changes,
                        "remasked": l_rem,
                        "nfe": last_left["nfe"],
                        "masked": last_left["masked"],
                    },
                    "right": {
                        "changes": r_changes,
                        "remasked": r_rem,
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


def main():
    ap = argparse.ArgumentParser(description="ReMDM interactive demo server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-gpu", action="store_true", help="Disable live GPU sampling (replay + results mode)")
    ap.add_argument("--export-data", action="store_true", help="Export runs/ results to demo_ui/results_snapshot.json")
    ap.add_argument("--record-replays", action="store_true", help="Record the 3 preset GPU replays to demo_ui/replays/")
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

    app = create_app(gpu_mode=not args.no_gpu)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
