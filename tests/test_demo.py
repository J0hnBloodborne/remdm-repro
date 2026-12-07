"""Unit and API tests for the ReMDM demo backend and iter_sample generator."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from samplers import SamplerConfig, iter_sample, sample  # noqa: E402
from test_samplers import DEV, K, MASK_ID, Toy  # noqa: E402


ITER_CASES = [
    SamplerConfig("mdlm", 16, length=12),
    SamplerConfig("mdlm", 16, length=12, nucleus_p=1.0),
    SamplerConfig("mdlm", 16, length=12, precision="bf16-official"),
    SamplerConfig("remdm-cap", 16, length=12, eta=0.25),
    SamplerConfig("remdm-loop", 20, length=12, eta=0.25),
    SamplerConfig("fb", 16, length=12),
    SamplerConfig("remdm-conf", 16, length=12),
]


@pytest.mark.parametrize("cfg", ITER_CASES, ids=lambda c: f"{c.sampler}-{c.precision}-p{c.nucleus_p}")
def test_iter_sample_matches_sample(cfg):
    model = Toy(cfg.length)
    x_ref, nfe_ref = sample(
        model, cfg, 1, torch.Generator(DEV).manual_seed(17), device=DEV, mask_id=MASK_ID
    )
    events = list(
        iter_sample(model, cfg, torch.Generator(DEV).manual_seed(17), device=DEV, mask_id=MASK_ID)
    )

    assert len(events) >= cfg.steps
    assert events[-1]["masked"] == 0
    assert torch.equal(events[-1]["x"], x_ref[0])
    assert events[-1]["nfe"] == int(nfe_ref[0].item())

    # Replay sparse step diffs and verify they reconstruct x exactly at every step.
    state = [MASK_ID] * cfg.length
    for ev in events:
        for pos, tok in ev["unmasked"]:
            state[pos] = tok
        for pos in ev["remasked"]:
            state[pos] = MASK_ID
        assert state == ev["x"].tolist()
        assert state.count(MASK_ID) == ev["masked"]


@pytest.mark.parametrize(
    "cfg",
    [
        SamplerConfig("mdlm", 20, length=12),
        SamplerConfig("remdm-cap", 20, length=12, eta=0.35),
        SamplerConfig("remdm-loop", 24, length=12, eta=0.35),
        SamplerConfig("fb", 20, length=12),
        SamplerConfig("remdm-conf", 20, length=12),
    ],
    ids=lambda c: c.sampler,
)
def test_iter_sample_preserves_fixed(cfg):
    model = Toy(cfg.length)
    init_ids = torch.full((cfg.length,), MASK_ID, dtype=torch.long)
    fixed_mask = torch.zeros(cfg.length, dtype=torch.bool)
    fixed_pairs = [(0, 0), (1, 1), (cfg.length - 2, 2), (cfg.length - 1, 0)]
    fixed_positions = {pos for pos, _ in fixed_pairs}
    for pos, tok in fixed_pairs:
        init_ids[pos] = tok
        fixed_mask[pos] = True

    events = list(
        iter_sample(
            model,
            cfg,
            torch.Generator(DEV).manual_seed(23),
            device=DEV,
            mask_id=MASK_ID,
            fixed=(init_ids, fixed_mask),
        )
    )

    assert len(events) >= cfg.steps
    for ev in events:
        row = ev["x"].tolist()
        for pos, tok in fixed_pairs:
            assert row[pos] == tok
        unmasked_pos = {pos for pos, _ in ev["unmasked"]}
        remasked_pos = set(ev["remasked"])
        assert unmasked_pos.isdisjoint(fixed_positions)
        assert remasked_pos.isdisjoint(fixed_positions)

    final_x = events[-1]["x"]
    assert events[-1]["masked"] == 0
    assert (final_x < K).all()
