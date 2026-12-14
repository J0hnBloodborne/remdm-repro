"""DiT backbone compatible with the kuleshov-group MDLM checkpoints.

Ported from the official modeling_mdlm.py (mdlm-owt on Hugging Face) and
models/autoregressive.py (ar.ckpt). Parameter names match the originals so
the weights load with strict=True. flash-attn is replaced by PyTorch SDPA,
which runs on Windows and on Turing GPUs (T4).
"""
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

GPT2_VOCAB = 50257
MASK_ID = 50257  # GPT-2 has no mask token; MDLM appends one
VOCAB = 50258


def autocast_dtype():
    """bf16 on Ampere and newer, fp16 on older GPUs such as the T4."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


class Rotary(nn.Module):
    def __init__(self, dim, base=10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)  # (L, d/2)
        return freqs.cos(), freqs.sin()


def apply_rotary(x, cos, sin):
    """Non-interleaved (GPT-NeoX) rotary, as flash_attn apply_rotary_emb_qkv_.

    x: (B, L, H, D); cos, sin: (L, D/2).
    """
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d].float(), x[..., d:].float()
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return out.to(x.dtype)


class LayerNorm(nn.Module):
    """LayerNorm without bias, computed in float32 (as the original)."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class Block(nn.Module):
    """DDiTBlock. adaLN is present for the diffusion model, absent for AR."""

    def __init__(self, dim, n_heads, cond_dim, dropout, causal):
        super().__init__()
        self.n_heads = n_heads
        self.causal = causal
        self.dropout = dropout
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim, bias=True))
        if not causal:
            self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)
            nn.init.zeros_(self.adaLN_modulation.weight)
            nn.init.zeros_(self.adaLN_modulation.bias)

    def forward(self, x, cos, sin, c):
        b, l, _ = x.shape
        if self.causal:
            shift_msa = scale_msa = shift_mlp = scale_mlp = 0.0
            gate_msa = gate_mlp = 1.0
        else:
            (shift_msa, scale_msa, gate_msa,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)

        h = modulate(self.norm1(x), shift_msa, scale_msa)
        qkv = self.attn_qkv(h).view(b, l, 3, self.n_heads, -1)
        q = apply_rotary(qkv[:, :, 0], cos, sin)
        k = apply_rotary(qkv[:, :, 1], cos, sin)
        v = qkv[:, :, 2]
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=self.causal)
        a = a.transpose(1, 2).reshape(b, l, -1)
        x = x + gate_msa * F.dropout(self.attn_out(a), self.dropout, self.training)
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        return x + gate_mlp * F.dropout(self.mlp(h), self.dropout, self.training)


class EmbeddingLayer(nn.Module):
    def __init__(self, dim, vocab):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab, dim)))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x):
        return self.embedding[x]


class FinalLayer(nn.Module):
    def __init__(self, dim, vocab, cond_dim, causal):
        super().__init__()
        self.causal = causal
        self.norm_final = LayerNorm(dim)
        self.linear = nn.Linear(dim, vocab)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        if not causal:
            self.adaLN_modulation = nn.Linear(cond_dim, 2 * dim, bias=True)
            nn.init.zeros_(self.adaLN_modulation.weight)
            nn.init.zeros_(self.adaLN_modulation.bias)

    def hidden(self, x, c):
        if self.causal:
            return self.norm_final(x)
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        return modulate(self.norm_final(x), shift, scale)


class DiT(nn.Module):
    """Bidirectional MDLM denoiser (causal=False) or AR baseline (causal=True).

    Time conditioning is always off (the mdlm-owt config sets it off), so the
    conditioning vector is the embedding of t=0 and the output depends only on
    the input tokens.
    """

    def __init__(self, vocab=VOCAB, dim=768, n_blocks=12, n_heads=12, cond_dim=128,
                 dropout=0.1, causal=False):
        super().__init__()
        self.causal = causal
        self.vocab_embed = EmbeddingLayer(dim, vocab)
        if not causal:
            self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        self.blocks = nn.ModuleList(
            Block(dim, n_heads, cond_dim, dropout, causal) for _ in range(n_blocks))
        self.output_layer = FinalLayer(dim, vocab, cond_dim, causal)

    def hidden(self, ids):
        """Final hidden states (B, L, dim), before the output projection."""
        x = self.vocab_embed(ids)
        c = None
        if not self.causal:
            zeros = torch.zeros(ids.shape[0], device=ids.device)
            c = F.silu(self.sigma_map(zeros))
        cos, sin = self.rotary_emb(ids.shape[1], ids.device)
        with torch.autocast("cuda", dtype=autocast_dtype()):
            for blk in self.blocks:
                x = blk(x, cos, sin, c)
            return self.output_layer.hidden(x, c)

    def logits(self, h):
        """Output projection in float32. h: (..., dim)."""
        with torch.autocast("cuda", dtype=autocast_dtype()):
            out = self.output_layer.linear(h)
        return out.float()

    def forward(self, ids):
        return self.logits(self.hidden(ids))


def _hf_download(repo_id, filename, cache_dir=None):
    """Download from Hugging Face, trying the local cache first."""
    from huggingface_hub import hf_hub_download
    kw = {"cache_dir": cache_dir} if cache_dir is not None else {}
    try:
        return hf_hub_download(repo_id, filename, local_files_only=True, **kw)
    except Exception:
        return hf_hub_download(repo_id, filename, **kw)


def load_mdlm_owt(device="cuda", cache_dir=None):
    """The pretrained 169M MDLM (kuleshov-group/mdlm-owt)."""
    from safetensors.torch import load_file
    path = _hf_download("kuleshov-group/mdlm-owt", "model.safetensors", cache_dir)
    sd = _strip_state_dict_prefix(load_file(path))
    model = DiT()
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


class _LenientUnpickler(__import__("pickle").Unpickler):
    """Lightning checkpoints pickle hyperparameters (omegaconf, a transformers
    tokenizer). Classes that no longer import are replaced by a stub; only
    the tensors are used."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            return _Stub


class _lenient_pickle:
    Unpickler = _LenientUnpickler
    load = staticmethod(__import__("pickle").load)
    __name__ = "pickle"


def _lenient_torch_load(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False,
                      pickle_module=_lenient_pickle)


_PREFIXES = ("backbone.", "model.", "module.")


def _strip_state_dict_prefix(sd):
    """Remove leading backbone./model./module. prefixes from state-dict keys."""
    out = {}
    for k, v in sd.items():
        while True:
            for prefix in _PREFIXES:
                if k.startswith(prefix):
                    k = k[len(prefix):]
                    break
            else:
                break
        out[k] = v
    return out


def _shape_of(v):
    if torch.is_tensor(v) or hasattr(v, "shape"):
        return tuple(int(x) for x in v.shape)
    return tuple(int(x) for x in v)


def _shape_map(sd):
    return {k: _shape_of(v) for k, v in sd.items()}


def _numel_of(v):
    if torch.is_tensor(v):
        return int(v.numel())
    if hasattr(v, "shape"):
        return int(math.prod(int(x) for x in v.shape))
    return int(math.prod(int(x) for x in v))


def _sum_params(sd):
    return int(sum(_numel_of(v) for v in sd.values()))


def infer_dit_config(state_dict, args=None):
    """Infer DiT constructor arguments from a state dict (or shape mapping)."""
    sd = _strip_state_dict_prefix(state_dict)
    args = dict(args or {})

    if "vocab_embed.embedding" not in sd:
        raise ValueError("state dict has no vocab_embed.embedding tensor")
    emb_shape = _shape_of(sd["vocab_embed.embedding"])
    if len(emb_shape) != 2:
        raise ValueError(f"unexpected vocab_embed.embedding shape: {emb_shape}")
    vocab_size, dim = int(emb_shape[0]), int(emb_shape[1])

    block_ids = [int(m.group(1)) for k in sd
                 for m in [re.match(r"^blocks\.(\d+)\.", k)] if m]
    n_blocks = (max(block_ids) + 1) if block_ids else 0

    if "sigma_map.mlp.0.bias" in sd:
        cond_dim = int(_shape_of(sd["sigma_map.mlp.0.bias"])[0])
    else:
        cond_dim = 128

    if args.get("n_heads") is not None:
        n_heads = int(args["n_heads"])
    elif "rotary_emb.inv_freq" in sd:
        inv_len = int(_shape_of(sd["rotary_emb.inv_freq"])[0])
        head_dim = 2 * inv_len
        if head_dim <= 0 or dim % head_dim != 0:
            raise ValueError(
                f"cannot infer n_heads: dim={dim} not divisible by 2*len(inv_freq)={head_dim}")
        n_heads = dim // head_dim
    elif dim == 768:
        n_heads = 12
    elif dim == 512:
        n_heads = 8
    else:
        n_heads = max(1, dim // 64)

    if args.get("mask_id") is not None:
        mask_id = int(args["mask_id"])
    elif vocab_size == 8192:
        mask_id = 1
    elif vocab_size == 50258:
        mask_id = 50257
    else:
        mask_id = vocab_size - 1

    raw_len = args.get("seq_len") or args.get("length")
    if raw_len:
        max_len = int(raw_len)
    elif vocab_size == 8192:
        max_len = 256
    else:
        max_len = 1024

    causal = bool(args["causal"]) if "causal" in args else False

    if vocab_size == 8192:
        tokenizer_hint = "tinystories_bpe8k"
    elif vocab_size in (50257, 50258):
        tokenizer_hint = "gpt2"
    else:
        tokenizer_hint = "unknown"

    return {
        "vocab_size": vocab_size,
        "dim": dim,
        "n_blocks": n_blocks,
        "n_heads": n_heads,
        "cond_dim": cond_dim,
        "mask_id": mask_id,
        "max_len": max_len,
        "causal": causal,
        "tokenizer_hint": tokenizer_hint,
    }


_CKPT_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pth")
_HF_ALIASES = {
    "mdlm-owt": ("kuleshov-group/mdlm-owt", "model.safetensors"),
    "kuleshov-group/mdlm-owt": ("kuleshov-group/mdlm-owt", "model.safetensors"),
}


def _is_windows_drive_path(s):
    return len(s) >= 2 and s[1] == ":" and s[0].isalpha()


def _resolve_checkpoint(source, cache_dir=None):
    s = str(source)
    if s in _HF_ALIASES:
        repo, fname = _HF_ALIASES[s]
        return Path(_hf_download(repo, fname, cache_dir))
    p = Path(s)
    if p.is_dir():
        for name in ("model.safetensors", "last.pt", "mdlm.ckpt", "ar.ckpt", "checkpoint.ckpt"):
            cand = p / name
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"No model.safetensors, last.pt, mdlm.ckpt, ar.ckpt, or checkpoint.ckpt in {s}")
    if p.is_file():
        return p
    suffix = p.suffix.lower()
    if suffix in _CKPT_SUFFIXES and (":" not in s or _is_windows_drive_path(s)):
        raise FileNotFoundError(f"Checkpoint not found: {s}")
    if _is_windows_drive_path(s) or s.startswith((".", "/", "\\")):
        raise FileNotFoundError(f"Checkpoint not found: {s}")
    if ":" in s:
        repo, fname = s.split(":", 1)
    else:
        repo, fname = s, "model.safetensors"
    if "/" not in repo:
        raise FileNotFoundError(f"Checkpoint not found: {s}")
    return Path(_hf_download(repo, fname, cache_dir))


def _checkpoint_format(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".safetensors":
        return "safetensors"
    if suffix == ".ckpt":
        return "lightning"
    if suffix in (".pt", ".pth"):
        return "pt"
    raise ValueError(f"Unsupported checkpoint format: {path}")


def _coerce_arg(key, value):
    if key == "causal":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value
    return value


def _args_from_metadata(metadata):
    import json
    args = {}
    for k, v in (metadata or {}).items():
        if k in ("n_heads", "mask_id", "seq_len", "length", "causal", "max_len",
                 "vocab_size", "dim", "n_blocks"):
            args[k] = _coerce_arg(k, v)
        elif k in ("args", "config") and isinstance(v, str):
            try:
                parsed = json.loads(v)
            except Exception:
                continue
            if isinstance(parsed, dict):
                for ak, av in parsed.items():
                    if ak in ("n_heads", "mask_id", "seq_len", "length", "causal",
                              "max_len", "vocab_size", "dim", "n_blocks"):
                        args[ak] = _coerce_arg(ak, av)
    return args


def _int_or_none(v):
    if v is None:
        return None
    if torch.is_tensor(v):
        if v.numel() != 1:
            return None
        v = v.item()
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _extract_objective(args, extra=None):
    if isinstance(extra, dict) and extra.get("objective") is not None:
        if isinstance(extra["objective"], str):
            return extra["objective"]
    if isinstance(args, dict):
        if args.get("objective") is not None:
            return str(args["objective"])
        if args.get("no_carry_over") or args.get("carry_over") is False:
            return "d3pm"
        if "T" in args:
            try:
                return "continuous-time subs" if int(args["T"]) == 0 else "discrete-time subs"
            except (TypeError, ValueError):
                pass
    return "mdlm"


def _looks_causal(keys):
    keys = set(keys)
    has_non_causal = any(
        k.startswith("sigma_map.") or k.endswith("adaLN_modulation.weight")
        or k.endswith("adaLN_modulation.bias")
        for k in keys)
    has_blocks = any(k.startswith("blocks.") for k in keys)
    return has_blocks and not has_non_causal


def _state_has_ema(keys):
    return any(k == "ema" or k.startswith(("ema.", "ema_")) for k in keys)


def _args_from_ckpt(ck):
    args = {}
    if not isinstance(ck, dict):
        return args
    for key in ("args", "config"):
        if isinstance(ck.get(key), dict):
            args.update(ck[key])
    hp = ck.get("hyper_parameters")
    if isinstance(hp, dict):
        for key, value in hp.items():
            if key in ("args", "config") and isinstance(value, dict):
                args.update(value)
            elif key in ("n_heads", "mask_id", "seq_len", "length", "causal",
                         "max_len", "objective", "T", "no_carry_over", "carry_over"):
                args[key] = value if key == "objective" else _coerce_arg(key, value)
    for key in ("n_heads", "mask_id", "seq_len", "length", "causal", "objective"):
        if key in ck and not isinstance(ck[key], (dict, list, tuple)):
            args.setdefault(key, ck[key] if key == "objective" else _coerce_arg(key, ck[key]))
    return args


def _lightning_backbone_state(ck):
    if isinstance(ck, dict):
        sd = ck.get("state_dict")
        if not isinstance(sd, dict):
            sd = ck
    else:
        sd = ck
    backbone = {k: v for k, v in sd.items()
                if isinstance(k, str) and k.startswith("backbone.")}
    if backbone:
        sd = backbone
    return _strip_state_dict_prefix(sd)


def _flat_pt_parts(obj):
    if not isinstance(obj, dict):
        raise ValueError("flat checkpoint must be a dict")
    if isinstance(obj.get("model"), dict):
        base = obj["model"]
    elif isinstance(obj.get("state_dict"), dict):
        base = obj["state_dict"]
    else:
        base = {k: v for k, v in obj.items() if torch.is_tensor(v)}
        if not base:
            raise ValueError("could not find a model state dict in checkpoint")
    base = _strip_state_dict_prefix(base)
    ema = obj.get("ema")
    args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
    return base, ema, args, obj


def _ema_present(ema):
    if ema is None:
        return False
    if isinstance(ema, dict):
        if "shadow_params" in ema:
            sp = ema["shadow_params"]
            return isinstance(sp, (list, tuple, dict)) and len(sp) > 0
        return len(ema) > 0
    if hasattr(ema, "shadow_params"):
        sp = ema.shadow_params
        return sp is not None and len(sp) > 0
    if isinstance(ema, (list, tuple)):
        return len(ema) > 0
    return bool(ema)


def _ema_payload(ema):
    """Extract EMA weights as ('state_dict', dict) or ('shadow', list), or None."""
    if ema is None:
        return None
    if hasattr(ema, "shadow_params"):
        sp = ema.shadow_params
        if isinstance(sp, dict) and sp:
            return ("state_dict", sp)
        if isinstance(sp, (list, tuple)) and len(sp) > 0:
            return ("shadow", list(sp))
        return None
    if isinstance(ema, dict):
        if not ema:
            return None
        if "shadow_params" in ema:
            sp = ema["shadow_params"]
            if isinstance(sp, dict) and sp:
                return ("state_dict", sp)
            if isinstance(sp, (list, tuple)) and len(sp) > 0:
                return ("shadow", list(sp))
            return None
        if any(torch.is_tensor(v) for v in ema.values()):
            return ("state_dict", ema)
        return None
    if isinstance(ema, (list, tuple)) and len(ema) > 0:
        return ("shadow", list(ema))
    return None


def _ema_shadow(ema):
    parts = _ema_payload(ema)
    return parts[1] if parts is not None else None


def _apply_shadow_params(model, shadow):
    if isinstance(shadow, dict):
        sd = _strip_state_dict_prefix(shadow)
        param_names = {k for k, _ in model.named_parameters()}
        expected = set(model.state_dict().keys())
        unexpected = [k for k in sd if k not in expected]
        if unexpected:
            raise ValueError(f"EMA state dict has unexpected keys: {unexpected[:3]}")
        missing = sorted(param_names - set(sd.keys()))
        if missing:
            raise ValueError(f"EMA state dict is missing parameter keys: {missing[:3]}")
        model.load_state_dict(sd, strict=False)
        return True
    if not isinstance(shadow, (list, tuple)) or len(shadow) == 0:
        return False
    params = list(model.parameters())
    if len(shadow) != len(params):
        raise ValueError(f"EMA shadow has {len(shadow)} tensors, model has {len(params)} parameters")
    with torch.no_grad():
        for p, s in zip(params, shadow):
            if not torch.is_tensor(s) or p.shape != s.shape:
                raise ValueError(f"EMA shadow shape mismatch: {p.shape} vs "
                                 f"{getattr(s, 'shape', None)}")
            p.copy_(s)
    return True


def _make_meta(source, path, fmt, state, args, params, step, objective, has_ema):
    stripped = _strip_state_dict_prefix(state)
    cfg_args = dict(args or {})
    if "causal" not in cfg_args and _looks_causal(stripped.keys()):
        cfg_args["causal"] = True
    cfg = infer_dit_config(stripped, cfg_args)
    return {
        "source": str(source),
        "resolved_path": str(path),
        "format": fmt,
        "vocab_size": cfg["vocab_size"],
        "dim": cfg["dim"],
        "n_blocks": cfg["n_blocks"],
        "n_heads": cfg["n_heads"],
        "cond_dim": cfg["cond_dim"],
        "mask_id": cfg["mask_id"],
        "max_len": cfg["max_len"],
        "causal": cfg["causal"],
        "params": int(params),
        "step": step,
        "objective": objective,
        "tokenizer_hint": cfg["tokenizer_hint"],
        "has_ema": bool(has_ema),
    }


def _inspect_resolved(path, source, fmt, want_state=False):
    if fmt == "safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            keys = list(f.keys())
            if want_state:
                state = {k: f.get_tensor(k) for k in keys}
                shapes = {k: _shape_of(v) for k, v in state.items()}
            else:
                state = None
                shapes = {k: tuple(int(x) for x in f.get_slice(k).get_shape())
                          for k in keys}
        args = _args_from_metadata(metadata)
        step = _int_or_none(metadata.get("step", metadata.get("global_step")))
        objective = _extract_objective(args, metadata)
        has_ema = _state_has_ema(keys)
        meta = _make_meta(source, path, fmt, shapes, args, _sum_params(shapes),
                          step, objective, has_ema)
        return meta, state, None

    if fmt == "lightning":
        ck = _lenient_torch_load(path)
        state = _lightning_backbone_state(ck)
        args = _args_from_ckpt(ck)
        step = _int_or_none(ck.get("step", ck.get("global_step"))
                            if isinstance(ck, dict) else None)
        objective = _extract_objective(args, ck if isinstance(ck, dict) else None)
        ema = ck.get("ema") if isinstance(ck, dict) else None
        has_ema = _ema_present(ema)
        meta = _make_meta(source, path, fmt, state, args, _sum_params(state),
                          step, objective, has_ema)
        return meta, state, {"ckpt": ck, "ema": ema}

    obj = _lenient_torch_load(path)
    state, ema, args, extra = _flat_pt_parts(obj)
    step = _int_or_none(extra.get("step"))
    objective = _extract_objective(args, extra)
    has_ema = _ema_present(ema)
    meta = _make_meta(source, path, fmt, state, args, _sum_params(state),
                      step, objective, has_ema)
    return meta, state, {"ckpt": obj, "ema": ema}


def inspect_checkpoint(source, cache_dir=None):
    """Inspect a checkpoint on CPU without loading weights onto the GPU."""
    path = _resolve_checkpoint(source, cache_dir)
    fmt = _checkpoint_format(path)
    meta, _, _ = _inspect_resolved(path, source, fmt, want_state=False)
    return meta


def load_checkpoint(source, device="cuda", causal=None, use_ema=True, cache_dir=None):
    """Load any supported checkpoint into a DiT. Returns (model, meta)."""
    path = _resolve_checkpoint(source, cache_dir)
    fmt = _checkpoint_format(path)
    meta, state, payload = _inspect_resolved(path, source, fmt, want_state=True)
    model_causal = bool(causal) if causal is not None else bool(meta["causal"])
    model = DiT(vocab=meta["vocab_size"], dim=meta["dim"],
                n_blocks=meta["n_blocks"], n_heads=meta["n_heads"],
                cond_dim=meta["cond_dim"], causal=model_causal)
    state = _strip_state_dict_prefix(state)
    model.load_state_dict(state, strict=True)
    used_ema = False

    if fmt in ("lightning", "pt") and use_ema and payload is not None:
        parts = _ema_payload(payload.get("ema"))
        if parts is not None:
            _apply_shadow_params(model, parts[1])
            used_ema = True

    meta = dict(meta)
    meta["causal"] = model_causal
    meta["used_ema"] = bool(used_ema)
    return model.to(device).eval(), meta


def load_lightning_ckpt(path, causal=False, device="cuda"):
    """Official Lightning checkpoint (ar.ckpt or mdlm.ckpt), with EMA weights.

    The official sampler copies the EMA shadow parameters into the backbone
    before sampling, so we do the same. If no EMA is stored, the base weights
    are used.
    """
    ck = _lenient_torch_load(path)
    sd = _lightning_backbone_state(ck)
    cfg = infer_dit_config(sd)
    model = DiT(vocab=cfg["vocab_size"], dim=cfg["dim"], n_blocks=cfg["n_blocks"],
                n_heads=cfg["n_heads"], cond_dim=cfg["cond_dim"], causal=causal)
    model.load_state_dict(sd, strict=True)
    ema = ck.get("ema") if isinstance(ck, dict) else None
    shadow = _ema_shadow(ema)
    if shadow is not None and _ema_present(ema):
        _apply_shadow_params(model, shadow)
    return model.to(device).eval()
