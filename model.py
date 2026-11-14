"""DiT backbone compatible with the kuleshov-group MDLM checkpoints.

Ported from the official modeling_mdlm.py (mdlm-owt on Hugging Face) and
models/autoregressive.py (ar.ckpt). Parameter names match the originals so
the weights load with strict=True. flash-attn is replaced by PyTorch SDPA,
which runs on Windows and on Turing GPUs (T4).
"""
import math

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


def load_mdlm_owt(device="cuda"):
    """The pretrained 169M MDLM (kuleshov-group/mdlm-owt)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    path = hf_hub_download("kuleshov-group/mdlm-owt", "model.safetensors")
    sd = {k.removeprefix("backbone."): v for k, v in load_file(path).items()}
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


def load_lightning_ckpt(path, causal, device="cuda"):
    """Official Lightning checkpoint (ar.ckpt or mdlm.ckpt), with EMA weights.

    The official sampler copies the EMA shadow parameters into the backbone
    before sampling, so we do the same.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_lenient_pickle)
    sd = {k.removeprefix("backbone."): v for k, v in ck["state_dict"].items()
          if k.startswith("backbone.")}
    model = DiT(causal=causal)
    model.load_state_dict(sd, strict=True)
    shadow = ck["ema"]["shadow_params"]
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(shadow) == len(params), (len(shadow), len(params))
    with torch.no_grad():
        for p, s in zip(params, shadow):
            assert p.shape == s.shape, (p.shape, s.shape)
            p.copy_(s)
    return model.to(device).eval()
