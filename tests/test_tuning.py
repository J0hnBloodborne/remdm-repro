"""Unit tests for the automated inference-time tuning harness (tune.py).

Everything here is self-contained: the checkpoint tests build two-block DiT
models in tmp_path and the sampler tests use the toy denoiser of
test_samplers.py, so the whole file runs in seconds on CPU or on CUDA and
never downloads anything.
"""
import csv
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tune  # noqa: E402
from model import DiT  # noqa: E402
from samplers import (EPS_T, SAMPLERS, SamplerConfig, iter_sample,  # noqa: E402
                      sample, step_probs)
from test_samplers import DEV, K, MASK_ID, Toy  # noqa: E402

META_KEYS = ("source", "resolved_path", "format", "vocab_size", "dim", "n_blocks",
             "n_heads", "cond_dim", "mask_id", "max_len", "causal", "params",
             "step", "objective", "tokenizer_hint", "has_ema")

# dim // 64 is the number of heads the loader infers from a state dict, so the
# tiny model below is reconstructed exactly by model.load_checkpoint.
TINY = dict(vocab=64, dim=256, n_blocks=2, n_heads=4, cond_dim=16)


def tiny_dit(**kwargs):
    """A two-block DiT small enough for a unit test."""
    conf = dict(TINY)
    conf.update(kwargs)
    try:
        return DiT(vocab_size=conf["vocab"], dim=conf["dim"], n_blocks=conf["n_blocks"],
                   n_heads=conf["n_heads"], cond_dim=conf["cond_dim"], causal=False)
    except TypeError:
        return DiT(vocab=conf["vocab"], dim=conf["dim"], n_blocks=conf["n_blocks"],
                   n_heads=conf["n_heads"], cond_dim=conf["cond_dim"], causal=False)


def ema_shadow(model, delta=0.25):
    """A clearly different set of weights, in model.parameters() order."""
    return [p.detach().clone() + delta for p in model.parameters()]


def assert_same_params(loaded, reference):
    """Every parameter of two DiTs must match, bit for bit."""
    got = dict(loaded.named_parameters())
    names = set(got)
    want = {k: v for k, v in reference.state_dict().items() if k in names}
    assert set(want) == names
    for key, value in want.items():
        assert torch.equal(got[key].detach().cpu(), value.cpu()), key


# ---------------------------------------------------------------------------
# checkpoint loader
# ---------------------------------------------------------------------------

def test_load_checkpoint_flat_pt_with_and_without_ema(tmp_path):
    from model import inspect_checkpoint, load_checkpoint

    model = tiny_dit()
    shadow = ema_shadow(model)
    path = tmp_path / "tiny.pt"
    torch.save({"model": model.state_dict(), "ema": shadow, "step": 4321,
                "args": {"name": "tiny", "T": 1000, "n_heads": TINY["n_heads"],
                         "seq_len": 8, "mask_id": TINY["vocab"] - 1}}, path)

    meta = inspect_checkpoint(str(path))
    for key in META_KEYS:
        assert key in meta, key
    assert meta["vocab_size"] == TINY["vocab"]
    assert meta["dim"] == TINY["dim"]
    assert meta["n_blocks"] == TINY["n_blocks"]
    assert meta["n_heads"] == TINY["n_heads"]
    assert meta["cond_dim"] == TINY["cond_dim"]
    assert meta["has_ema"]
    assert meta["step"] == 4321
    assert int(meta["params"]) > 0

    loaded, loaded_meta = load_checkpoint(str(path), device=DEV, use_ema=True)
    assert loaded_meta["used_ema"] is True
    for p, s in zip(loaded.parameters(), shadow):
        assert torch.equal(p.detach().cpu(), s.cpu())

    raw, raw_meta = load_checkpoint(str(path), device=DEV, use_ema=False)
    assert raw_meta["used_ema"] is False
    assert_same_params(raw, model)

    # a bare state_dict, without the train.py wrapper, also loads
    bare = tmp_path / "bare.pt"
    torch.save(model.state_dict(), bare)
    assert not inspect_checkpoint(str(bare))["has_ema"]
    bare_model, _ = load_checkpoint(str(bare), device=DEV)
    assert_same_params(bare_model, model)


def test_load_checkpoint_safetensors(tmp_path):
    from safetensors.torch import save_file
    from model import inspect_checkpoint, load_checkpoint

    model = tiny_dit().to(DEV).eval()
    path = tmp_path / "tiny.safetensors"
    save_file({f"backbone.{k}": v.detach().contiguous()
               for k, v in model.state_dict().items()},
              str(path), metadata={"n_heads": str(TINY["n_heads"]), "step": "1234"})

    meta = inspect_checkpoint(str(path))
    for key in META_KEYS:
        assert key in meta, key
    assert meta["vocab_size"] == TINY["vocab"]
    assert meta["dim"] == TINY["dim"]
    assert meta["n_blocks"] == TINY["n_blocks"]
    assert meta["n_heads"] == TINY["n_heads"]
    assert meta["cond_dim"] == TINY["cond_dim"]
    assert not meta["has_ema"]

    loaded, _ = load_checkpoint(str(path), device=DEV)
    loaded = loaded.eval()
    ids = torch.randint(0, 60, (2, 8),
                        generator=torch.Generator().manual_seed(3)).to(DEV)
    with torch.no_grad():
        ref = model(ids)
        got = loaded(ids)
    assert torch.equal(ref, got)


def test_load_checkpoint_lightning_ckpt(tmp_path):
    from model import inspect_checkpoint, load_checkpoint

    model = tiny_dit()
    shadow = ema_shadow(model)
    state = {"backbone." + k: v.detach().clone()
             for k, v in model.state_dict().items()}

    with_ema = tmp_path / "with_ema.ckpt"
    torch.save({"state_dict": state, "ema": {"shadow_params": shadow},
                "n_heads": TINY["n_heads"], "step": 777}, with_ema)
    meta = inspect_checkpoint(str(with_ema))
    assert meta["has_ema"]
    assert meta["n_heads"] == TINY["n_heads"]
    loaded, loaded_meta = load_checkpoint(str(with_ema), device=DEV, use_ema=True)
    assert loaded_meta["used_ema"] is True
    for p, s in zip(loaded.parameters(), shadow):
        assert torch.equal(p.detach().cpu(), s.cpu())

    without_ema = tmp_path / "no_ema.ckpt"
    torch.save({"state_dict": state, "n_heads": TINY["n_heads"]}, without_ema)
    assert not inspect_checkpoint(str(without_ema))["has_ema"]
    plain, _ = load_checkpoint(str(without_ema), device=DEV)
    assert_same_params(plain, model)


def test_load_checkpoint_missing_raises(tmp_path):
    from model import load_checkpoint

    with pytest.raises(FileNotFoundError):
        load_checkpoint(str(tmp_path / "does_not_exist.pt"), device=DEV)


def test_infer_n_heads_from_rotary_without_args(tmp_path):
    from model import inspect_checkpoint, load_checkpoint

    model = tiny_dit(vocab=64, dim=64, n_blocks=2, n_heads=4, cond_dim=16)
    path = tmp_path / "non64_heads.pt"
    torch.save(model.state_dict(), path)
    meta = inspect_checkpoint(str(path))
    assert meta["dim"] == 64
    assert meta["n_heads"] == 4
    loaded, _ = load_checkpoint(str(path), device=DEV)
    assert_same_params(loaded, model)


def test_run_diagnostic_synthetic_data(tmp_path):
    import numpy as np

    model = Toy(32)
    data = np.random.default_rng(0).integers(0, K, size=(8, 32), dtype=np.int64)
    data_path = tmp_path / "toy_valid.npy"
    np.save(data_path, data)
    res = tune.run_diagnostic(
        model, data_path, device=DEV, blocks=6, batch_size=3,
        corrupt_frac=0.15, seed=7, mask_id=MASK_ID, vocab_size=K + 1,
        placed_passes=4, repredict_passes=8)
    for key in ("raw", "placed", "repredict"):
        assert key in res
        assert 0.0 <= res[key]["auroc"] <= 1.0
        assert 0.0 < res[key]["coverage"] <= 1.0


# ---------------------------------------------------------------------------
# the remdm-repredict sampler
# ---------------------------------------------------------------------------

def test_repredict_in_samplers_and_step_probs():
    assert "remdm-repredict" in SAMPLERS
    loop = SamplerConfig("remdm-loop", 16, length=8, eta=0.02)
    repredict = SamplerConfig("remdm-repredict", 16, length=8, eta=0.02,
                              repredict_every=16, repredict_frac=0.05,
                              repredict_temp=1.0)
    dt = (1 - EPS_T) / 16
    for t in (1.0, 0.9, 0.7, 0.56, 0.55, 0.4, 0.2, 0.06, 0.05, 0.01):
        p_loop, s_loop = step_probs(loop, t, dt)
        p_rep, s_rep = step_probs(repredict, t, dt)
        assert float(p_loop) == pytest.approx(float(p_rep), abs=1e-12)
        assert float(s_loop) == pytest.approx(float(s_rep), abs=1e-12)


def test_repredict_iter_sample_matches_sample():
    cfg = SamplerConfig("remdm-repredict", 12, length=64, eta=0.02, repredict_every=4,
                        repredict_frac=0.5, repredict_temp=1.0)
    model = Toy(cfg.length)
    x_ref, nfe_ref = sample(model, cfg, 1, torch.Generator(DEV).manual_seed(17),
                             device=DEV, mask_id=MASK_ID)
    events = list(iter_sample(model, cfg, torch.Generator(DEV).manual_seed(17),
                               device=DEV, mask_id=MASK_ID))
    assert len(events) >= cfg.steps
    assert events[-1]["masked"] == 0
    assert torch.equal(events[-1]["x"], x_ref[0])
    assert events[-1]["nfe"] == int(nfe_ref[0].item())


def test_repredict_preserves_fixed_tokens():
    cfg = SamplerConfig("remdm-repredict", 12, length=64, eta=0.02, repredict_every=4,
                        repredict_frac=0.5, repredict_temp=1.0)
    model = Toy(cfg.length)
    init_ids = torch.full((cfg.length,), MASK_ID, dtype=torch.long)
    fixed_mask = torch.zeros(cfg.length, dtype=torch.bool)
    fixed_pairs = [(0, 0), (1, 1), (cfg.length - 2, 2), (cfg.length - 1, 0)]
    fixed_positions = {pos for pos, _ in fixed_pairs}
    for pos, tok in fixed_pairs:
        init_ids[pos] = tok
        fixed_mask[pos] = True

    events = list(iter_sample(model, cfg, torch.Generator(DEV).manual_seed(23),
                               device=DEV, mask_id=MASK_ID,
                               fixed=(init_ids, fixed_mask)))
    assert len(events) >= cfg.steps
    for ev in events:
        row = ev["x"].tolist()
        for pos, tok in fixed_pairs:
            assert row[pos] == tok
        assert {pos for pos, _ in ev["unmasked"]}.isdisjoint(fixed_positions)
        assert set(ev["remasked"]).isdisjoint(fixed_positions)
    assert events[-1]["masked"] == 0
    assert (events[-1]["x"] < K).all()


def test_repredict_refresh_increases_nfe_and_weights_surprisal():
    from samplers import _repredict_remask_probs

    model = Toy(64)
    fast = SamplerConfig("remdm-repredict", 16, length=64, eta=0.02, repredict_every=2,
                          repredict_frac=0.5, repredict_temp=1.0)
    slow = SamplerConfig("remdm-repredict", 16, length=64, eta=0.02, repredict_every=999,
                          repredict_frac=0.5, repredict_temp=1.0)
    loop = SamplerConfig("remdm-loop", 16, length=64, eta=0.02)

    _, nfe_fast = sample(model, fast, 4, torch.Generator(DEV).manual_seed(5),
                          device=DEV, mask_id=MASK_ID)
    _, nfe_slow = sample(model, slow, 4, torch.Generator(DEV).manual_seed(5),
                          device=DEV, mask_id=MASK_ID)
    _, nfe_loop = sample(model, loop, 4, torch.Generator(DEV).manual_seed(5),
                          device=DEV, mask_id=MASK_ID)
    assert float(nfe_fast.float().mean()) > float(nfe_slow.float().mean())
    assert float(nfe_fast.float().mean()) > float(nfe_loop.float().mean())

    # conf holds the surprisal -log p(token), so a larger conf is a less likely
    # (more surprising) token and has to be remasked more often.
    conf = torch.tensor([-math.log(0.05), -math.log(0.95), -math.log(0.5)])
    eligible = torch.tensor([True, True, False])
    sigma = 0.1
    probs = _repredict_remask_probs(conf, eligible, sigma, 0.1)
    assert probs.shape == conf.shape
    assert float(probs[0]) > float(probs[1])
    assert float(probs[2]) == pytest.approx(0.0, abs=1e-12)
    hot = _repredict_remask_probs(conf, eligible, sigma, 1e6)
    assert float(hot[0]) == pytest.approx(float(hot[1]), rel=1e-3)
    assert float(hot.max()) <= sigma * 1.001


# ---------------------------------------------------------------------------
# the tuning harness
# ---------------------------------------------------------------------------

def test_build_grid_presets_and_dedup():
    quick = tune.build_grid("quick")
    assert len(quick) == 6
    assert [c["sampler"] for c in quick] == [
        "mdlm", "mdlm", "remdm-cap", "remdm-loop", "remdm-conf", "remdm-repredict"]
    assert quick[0]["nucleus_p"] == 0.9
    assert quick[1]["nucleus_p"] == 0.85
    assert quick[2]["eta"] == 0.02
    assert quick[3]["eta"] == 0.02
    repredict = quick[5]
    assert (repredict["eta"], repredict["repredict_every"],
            repredict["repredict_frac"], repredict["repredict_temp"]) == (0.02, 16, 0.05, 1.0)

    compare = tune.build_grid("owt-compare")
    assert len(compare) == 10
    assert sum(c["sampler"] == "remdm-repredict" for c in compare) == 3

    grid = tune.build_grid("repredict-grid")
    assert len(grid) == 38
    assert sum(c["sampler"] == "remdm-repredict" for c in grid) == 36

    # mdlm ignores eta, remdm-cap ignores t_on, remdm-loop ignores repredict_*:
    # the Cartesian product collapses to 1 + 2 + 4 configurations.
    custom = tune.build_grid("custom", samplers=["mdlm", "remdm-cap", "remdm-loop"],
                             etas=[0.02, 0.04], nucleus_ps=[0.9],
                             t_ons=[0.55, 0.7], repredict_everys=[8, 16])
    counts = {}
    for entry in custom:
        counts[entry["sampler"]] = counts.get(entry["sampler"], 0) + 1
    assert counts == {"mdlm": 1, "remdm-cap": 2, "remdm-loop": 4}
    ids = [tune.config_id(entry) for entry in custom]
    assert len(set(ids)) == len(ids)


def test_pareto_frontier():
    rows = [
        {"config_id": "a", "sampler": "mdlm", "entropy_mean": 4.0,
         "gen_ppl_mean": 90.0, "nfe_mean": 40.0},
        {"config_id": "b", "sampler": "remdm-cap", "entropy_mean": 4.5,
         "gen_ppl_mean": 100.0, "nfe_mean": 50.0},
        {"config_id": "c", "sampler": "remdm-loop", "entropy_mean": 4.2,
         "gen_ppl_mean": 110.0, "nfe_mean": 60.0},
    ]
    out = tune.pareto_frontier(rows)
    assert {r["config_id"] for r in out if r["pareto"]} == {"a", "b"}
    assert all("pareto" in r for r in out)

    # without a perplexity the cost is the number of network passes
    nfe_rows = [
        {"config_id": "x", "entropy_mean": 3.0, "gen_ppl_mean": None, "nfe_mean": 10.0},
        {"config_id": "y", "entropy_mean": 3.5, "gen_ppl_mean": None, "nfe_mean": 20.0},
    ]
    out2 = tune.pareto_frontier(nfe_rows)
    assert {r["config_id"] for r in out2 if r["pareto"]} == {"x", "y"}

    table = tune.format_leaderboard(out, title="toy")
    assert "config_id" in table
    assert "toy" in table


def test_entropy_formula_matches_score():
    import score

    tokens = torch.randint(0, 7, (5, 12), generator=torch.Generator().manual_seed(1))
    assert tune.entropies(tokens) == pytest.approx(score.entropies(tokens))


def test_run_tuning_end_to_end_toy(tmp_path):
    model = Toy(64)
    configs = [
        {"sampler": "mdlm", "nucleus_p": 0.9},
        {"sampler": "remdm-repredict", "eta": 0.02, "repredict_every": 4,
         "repredict_frac": 0.5, "repredict_temp": 1.0},
    ]
    out_dir = tmp_path / "run"
    payload = tune.run_tuning(model=model, configs=configs, steps=8, n_samples=4,
                               batch_size=2, out_dir=out_dir, device=DEV,
                               eval_model="none", mask_id=MASK_ID, length=64,
                               print_table=False)
    assert len(payload["results"]) == 2

    csv_path = out_dir / "tuning_results.csv"
    json_path = out_dir / "tuning_results.json"
    assert csv_path.exists()
    assert json_path.exists()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    for key in ("checkpoint_meta", "eval_model", "steps", "n_samples", "seed",
                "timestamp", "diagnostic", "results"):
        assert key in data, key
    assert data["eval_model"] == "none"
    assert data["steps"] == 8
    assert data["n_samples"] == 4
    assert len(data["results"]) == 2

    row = data["results"][0]
    for key in ("config_id", "sampler", "entropy_mean", "entropy_std",
                "unique_token_ratio", "nfe_mean", "nfe_std", "wall_seconds",
                "sec_per_sample", "gen_ppl_mean", "gen_ppl_median", "pareto"):
        assert key in row, key
    assert row["entropy_mean"] > 0.0
    assert row["gen_ppl_mean"] is None
    assert row["nfe_mean"] > 0

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert {r["sampler"] for r in rows} == {"mdlm", "remdm-repredict"}


def test_run_tuning_with_diagnostic_flag(tmp_path):
    import numpy as np

    model = Toy(32)
    data = np.random.default_rng(1).integers(0, K, size=(8, 32), dtype=np.int64)
    data_path = tmp_path / "toy_diag.npy"
    np.save(data_path, data)
    out_dir = tmp_path / "diag_run"
    payload = tune.run_tuning(
        model=model,
        checkpoint_meta={"source": "toy", "vocab_size": K + 1, "mask_id": MASK_ID},
        configs=[{"sampler": "mdlm", "nucleus_p": 0.9}],
        steps=6, n_samples=2, batch_size=2, out_dir=out_dir, device=DEV,
        eval_model="none", mask_id=MASK_ID, length=32,
        run_diagnostic=True, diag_data=str(data_path), diag_blocks=6,
        print_table=False)
    diag = payload["diagnostic"]
    assert isinstance(diag, dict)
    for key in ("raw", "placed", "repredict"):
        assert key in diag and 0.0 <= diag[key]["auroc"] <= 1.0


def test_gen_ppl_short_texts_are_nan():
    class DummyTok:
        eos_token_id = 0
        def __call__(self, text, truncation=True, max_length=1024):
            return {"input_ids": [1] if text == "one" else []}

    class DummyModel:
        def __call__(self, x):
            raise AssertionError("model should not be called on <2-token texts")

    ppls = tune.gen_ppl_per_text(["", "one"], DummyModel(), DummyTok(), device="cpu")
    assert all(math.isnan(p) for p in ppls)


def test_pareto_frontier_consistent_axis_with_missing_ppl():
    rows = [
        {"config_id": "scored", "sampler": "mdlm", "entropy_mean": 4.0,
         "gen_ppl_mean": 50.0, "nfe_mean": 128.0},
        {"config_id": "failed", "sampler": "remdm-cap", "entropy_mean": 4.5,
         "gen_ppl_mean": None, "nfe_mean": 10.0},
    ]
    out = tune.pareto_frontier(rows)
    # failed row gets inf ppl cost, so it cannot dominate scored row,
    # while scored row does not dominate failed because failed has higher entropy.
    assert {r["config_id"] for r in out if r["pareto"]} == {"scored", "failed"}
    # If failed has lower/equal entropy, it is strictly dominated.
    rows[1]["entropy_mean"] = 3.5
    out2 = tune.pareto_frontier(rows)
    assert {r["config_id"] for r in out2 if r["pareto"]} == {"scored"}


# ---------------------------------------------------------------------------
# decoded-text generative perplexity for non-GPT-2 vocabularies
# ---------------------------------------------------------------------------

def _write_wordlevel_tokenizer(path, vocab=None):
    """Save a tiny HuggingFace tokenizers JSON file."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = vocab or {"<eos>": 0, "<mask>": 1, "hello": 2, "story": 3}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<eos>"))
    tok.pre_tokenizer = Whitespace()
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return path


class FakeDecoderTokenizer:
    """Minimal tokenizers.Tokenizer stand-in with decode()."""

    def __init__(self, id2word=None):
        self.id2word = id2word or {2: "hello", 3: "world", 4: "story"}

    def decode(self, ids, skip_special_tokens=True):
        words = []
        for i in ids:
            w = self.id2word.get(int(i))
            if w is None:
                continue
            if skip_special_tokens and w.startswith("<"):
                continue
            words.append(w)
        return " ".join(words)


class FakeGpt2Tokenizer:
    eos_token_id = 0

    def __init__(self, vocab_size=6, out_tokens=(1, 2, 3)):
        self.vocab_size = vocab_size
        self.out_tokens = list(out_tokens)

    def __call__(self, text, truncation=True, max_length=1024):
        toks = self.out_tokens if text.strip() else []
        return {"input_ids": toks[:max_length]}


class FakeGpt2Model:
    """Deterministic AR model with uniform logits -> perplexity = vocab_size."""

    class _Out:
        def __init__(self, logits):
            self.logits = logits

    def __init__(self, vocab_size=6):
        self.vocab_size = vocab_size
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        b, t = x.shape
        return self._Out(torch.zeros(b, t, self.vocab_size, device=x.device))


def test_resolve_decoder_tokenizer_autodiscovery_and_explicit(tmp_path):
    # checkpoint at <root>/runs/train/<name>/last.pt -> <root>/runs/data/...
    runs = tmp_path / "runs"
    tok_path = _write_wordlevel_tokenizer(runs / "data" / "tinystories_bpe8k.json")
    ckpt = runs / "train" / "ts_cont" / "last.pt"
    tok, source, err = tune.resolve_decoder_tokenizer(8192, checkpoint_path=ckpt)
    assert err is None
    assert tok is not None
    assert Path(source) == tok_path

    # explicit --tokenizer works for any vocabulary
    explicit = _write_wordlevel_tokenizer(tmp_path / "custom_tok.json")
    tok2, source2, err2 = tune.resolve_decoder_tokenizer(
        12345, checkpoint_path=ckpt, tokenizer_path=explicit)
    assert err2 is None and tok2 is not None
    assert Path(source2) == explicit

    # missing explicit file and unsupported vocab fail gracefully
    tok3, _, err3 = tune.resolve_decoder_tokenizer(
        8192, tokenizer_path=tmp_path / "missing.json")
    assert tok3 is None and "not found" in err3
    tok4, _, err4 = tune.resolve_decoder_tokenizer(12345)
    assert tok4 is None and "no decoder tokenizer" in err4


def test_decode_generated_tokens_strips_mask_and_eos():
    dec = FakeDecoderTokenizer()
    rows = torch.tensor([[2, 1, 3, 0, 0], [0, 1, 0, 0, 0], [4, 0, 2, 3, 0]])
    texts = tune.decode_generated_tokens(rows, dec, mask_id=1, eos_id=0,
                                         vocab_size=8192)
    assert texts == ["hello world", "", "story hello world"]


def test_gpt2_evaluator_decoded_text_perplexity_stub_cpu():
    dec = FakeDecoderTokenizer()
    gpt2_tok = FakeGpt2Tokenizer(vocab_size=6, out_tokens=(1, 2, 3))
    gpt2 = FakeGpt2Model(vocab_size=6)
    evaluator = tune.GPT2Evaluator(
        gpt2, gpt2_tok, device="cpu", batch_size=2, use_autocast=False,
        decode_fn=lambda toks: tune.decode_generated_tokens(
            toks, dec, mask_id=1, eos_id=0, vocab_size=8192))
    tokens = torch.tensor([[2, 1, 3, 0, 0], [0, 1, 0, 0, 0], [4, 2, 3, 1, 0]])
    texts = evaluator.decode(tokens)
    assert texts == ["hello world", "", "story hello world"]
    non_empty = [t for t in texts if t.strip()]
    ppls = evaluator.score_texts(non_empty)
    # uniform logits over 6 tokens -> exp(log 6) = 6 for every scored text
    assert len(ppls) == 2
    assert all(math.isfinite(p) for p in ppls)
    assert ppls == pytest.approx([6.0, 6.0], rel=1e-5)
    # <2-token texts stay NaN without touching the model
    calls = gpt2.calls
    short = evaluator.score_texts([""])
    assert math.isnan(short[0])
    assert gpt2.calls == calls
    # truncation to max_length: 1 token after truncation -> NaN
    evaluator.max_length = 1
    assert math.isnan(evaluator.score_texts(["hello world"])[0])


def test_run_tuning_decoded_text_mode_records_eval_mode(tmp_path, monkeypatch):
    model = Toy(64)
    gpt2 = FakeGpt2Model(vocab_size=6)
    gpt2_tok = FakeGpt2Tokenizer(vocab_size=6, out_tokens=(1, 2, 3))
    dec = FakeDecoderTokenizer({i: f"w{i}" for i in range(2, 64)})
    monkeypatch.setattr(tune, "load_eval_model", lambda *a, **k: (gpt2, gpt2_tok))
    monkeypatch.setattr(tune, "resolve_decoder_tokenizer",
                        lambda *a, **k: (dec, "fake_tok.json", None))
    out_dir = tmp_path / "decoded_run"
    payload = tune.run_tuning(
        model=model,
        checkpoint_meta={"source": "runs/train/ts_cont/last.pt",
                         "resolved_path": str(tmp_path / "runs/train/ts_cont/last.pt"),
                         "vocab_size": 8192, "mask_id": 1},
        configs=[{"sampler": "mdlm", "nucleus_p": 0.9}],
        steps=4, n_samples=2, batch_size=2, out_dir=out_dir, device=DEV,
        eval_model="gpt2", mask_id=1, length=16, print_table=False,
        save_samples=True)
    assert payload["eval_status"] == "ok"
    assert payload["eval_mode"] == "decoded_text"
    assert payload["eval_tokenizer"] == "fake_tok.json"
    row = payload["results"][0]
    assert row["gen_ppl_status"] == "ok"
    assert row["gen_ppl_mean"] == pytest.approx(6.0, rel=1e-5)
    # samples preview uses decoded-text decode_fn (not GPT-2 token ids)
    preview = (out_dir / "samples_preview.txt").read_text(encoding="utf-8")
    assert "===== mdlm" in preview


def test_run_tuning_skips_when_no_tokenizer_for_non_gpt2_vocab(tmp_path, monkeypatch):
    model = Toy(64)
    def _boom(*a, **k):
        raise AssertionError("AR model must not be loaded when tokenizer is missing")
    monkeypatch.setattr(tune, "load_eval_model", _boom)
    payload = tune.run_tuning(
        model=model,
        checkpoint_meta={"source": "mystery/last.pt", "vocab_size": 12345,
                         "mask_id": MASK_ID},
        configs=[{"sampler": "mdlm", "nucleus_p": 0.9}],
        steps=4, n_samples=2, batch_size=2, out_dir=tmp_path / "skip_run",
        device=DEV, eval_model="gpt2", length=16, print_table=False)
    assert payload["eval_status"].startswith("skipped:")
    assert "no decoder tokenizer" in payload["eval_status"]
    assert payload["eval_mode"] == "disabled"
    row = payload["results"][0]
    assert row["gen_ppl_mean"] is None
    assert row["gen_ppl_status"] == "disabled"
    # explicit missing --tokenizer path also skips gracefully
    payload2 = tune.run_tuning(
        model=model,
        checkpoint_meta={"source": "x", "vocab_size": 8192, "mask_id": 1},
        configs=[{"sampler": "mdlm", "nucleus_p": 0.9}],
        steps=4, n_samples=2, batch_size=2, out_dir=tmp_path / "skip_run2",
        device=DEV, eval_model="gpt2", mask_id=1, length=16, print_table=False,
        tokenizer=str(tmp_path / "nope.json"))
    # either skipped (repo tokenizer absent) or ok (repo tokenizer present)
    assert payload2["eval_mode"] in ("disabled", "decoded_text")
    if payload2["eval_mode"] == "disabled":
        assert payload2["eval_status"].startswith("skipped:")


def test_cli_tokenizer_flag_default_and_parse():
    parser = tune.build_parser()
    assert parser.parse_args([]).tokenizer is None
    assert parser.parse_args(["--tokenizer", "tok.json"]).tokenizer == "tok.json"
