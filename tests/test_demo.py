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


def _make_ui_fixture(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>ReMDM Lab</title>", encoding="utf-8")
    replays_dir = tmp_path / "replays"
    replays_dir.mkdir()
    sample_replay = {
        "id": "sample_replay",
        "title": "Sample Replay",
        "subtitle": "ts_cont | L=256 | T=64",
        "meta": {"mode": "single", "model": "ts_cont", "length": 256, "steps": 64, "seed": 1},
        "fixed_positions": [],
        "initial_tokens": [],
        "frames": [],
        "final": {"left": {"nfe": 64, "entropy": 4.2, "remasks": 0}},
    }
    import json
    (replays_dir / "sample_replay.json").write_text(json.dumps(sample_replay), encoding="utf-8")
    return tmp_path


def test_api_status_replays_and_stop(tmp_path):
    from fastapi.testclient import TestClient
    import demo

    ui_dir = _make_ui_fixture(tmp_path)
    app = demo.create_app(gpu_mode=False, runs_dir=ROOT / "runs", ui_dir=ui_dir)
    client = TestClient(app)

    r = client.get("/")
    assert r.status_code == 200
    assert "ReMDM Lab" in r.text

    status = client.get("/api/status").json()
    assert status["gpu_mode"] is False
    assert status["busy"] is False
    assert "ts_cont" in status["models"]
    assert "mdlm-owt" in status["models"]
    assert any(rp["id"] == "sample_replay" for rp in status["replays"])

    ok_rp = client.get("/api/replays/sample_replay")
    assert ok_rp.status_code == 200
    assert ok_rp.json()["id"] == "sample_replay"

    assert client.get("/api/replays/does_not_exist").status_code == 404
    assert client.get("/api/replays/..%2Findex.html").status_code in (400, 404)

    stop = client.post("/api/stop")
    assert stop.status_code == 200
    assert stop.json() == {"ok": True}


def test_api_results_live_and_snapshot(tmp_path):
    import json
    from fastapi.testclient import TestClient
    import demo

    ui_dir = _make_ui_fixture(tmp_path)
    live_app = demo.create_app(gpu_mode=False, runs_dir=ROOT / "runs", ui_dir=ui_dir)
    live_res = TestClient(live_app).get("/api/results")
    assert live_res.status_code == 200
    data = live_res.json()

    assert data["source"] == "live_runs"
    assert len(data["table1"]) == 11
    by_id = {row["id"]: row for row in data["table1"]}
    assert by_id["human_owt"]["fp64"]["gen_ppl"] == pytest.approx(14.66, abs=0.05)
    assert by_id["remdm-loop_T1024_eta0.02"]["fp64"]["mauve"] == pytest.approx(0.383, abs=0.002)
    assert by_id["remdm-loop_T1024_eta0.02"]["seed2"]["mauve"] == pytest.approx(0.364, abs=0.002)

    me = data["matched_entropy"]
    assert set(me["mdlm_curves"].keys()) == {"128", "512", "1024"}
    assert len(me["remdm_points"]) == 6
    assert all(pt["mauve_ratio"] > 1.5 for pt in me["remdm_points"])
    assert len(me["nfe_2000"]) >= 2
    assert len(me["nfe_1000"]) >= 4

    diag = {s["id"]: s for s in data["diagnostic"]["signals"]}
    assert diag["repredict"]["auroc"] == pytest.approx(0.9926, abs=0.001)
    assert diag["placed"]["auroc"] == pytest.approx(0.9254, abs=0.001)
    assert diag["raw"]["auroc"] == pytest.approx(0.7891, abs=0.001)

    ts = data["tinystories"]
    assert len(ts["eval_table"]) == 3
    for name in ("ts_cont", "ts_disc", "ts_disc_nocarry"):
        steps = [pt["step"] for pt in ts["curves"][name]]
        assert len(steps) == len(set(steps)) == 23
        assert steps[-1] == 45000

    # Snapshot fallback when runs/ is absent.
    (ui_dir / "results_snapshot.json").write_text(json.dumps(data), encoding="utf-8")
    snap_app = demo.create_app(gpu_mode=False, runs_dir=tmp_path / "missing_runs", ui_dir=ui_dir)
    snap_res = TestClient(snap_app).get("/api/results")
    assert snap_res.status_code == 200
    snap_data = snap_res.json()
    assert snap_data["source"] == "snapshot"
    assert snap_data["table1"] == data["table1"]


def test_api_stream_validation_and_offline_503(tmp_path):
    from fastapi.testclient import TestClient
    import demo

    ui_dir = _make_ui_fixture(tmp_path)
    app = demo.create_app(gpu_mode=False, runs_dir=ROOT / "runs", ui_dir=ui_dir)
    client = TestClient(app)

    base = {
        "mode": "compare",
        "model": "ts_cont",
        "length": 256,
        "steps": 64,
        "seed": 42,
        "start_text": "Once upon a time,",
        "end_text": "and they lived happily ever after.",
        "left": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
        "right": {"sampler": "remdm-cap", "eta": 0.04, "nucleus_p": 0.9, "precision": "fp64"},
    }

    # Invalid sampler -> 400
    bad_sampler = {**base, "left": {**base["left"], "sampler": "bogus"}}
    assert client.post("/api/stream", json=bad_sampler).status_code == 400

    # Invalid length for ts_cont -> 400
    assert client.post("/api/stream", json={**base, "length": 512}).status_code == 400

    # Out-of-range steps -> 400
    assert client.post("/api/stream", json={**base, "steps": 16}).status_code == 400

    # Overlong prompt (> length - 8 tokens) must fail with 400 BEFORE GPU 503 check
    long_prompt = " ".join(["story"] * 260)
    r_long = client.post("/api/stream", json={**base, "start_text": long_prompt})
    assert r_long.status_code == 400

    # Valid payload under gpu_mode=False -> 503
    r_offline = client.post("/api/stream", json=base)
    assert r_offline.status_code == 503


def test_build_fixed_tensors_infilling():
    import demo

    mgr = demo.ModelManager(runs_dir=ROOT / "runs", gpu_mode=False)
    tok = mgr.get_tokenizer("ts_cont")

    assert demo.build_fixed_tensors(tok, "ts_cont", 256, "", "") is None

    res = demo.build_fixed_tensors(tok, "ts_cont", 256, "Once upon a time,", "The end.")
    init_ids, fixed_mask, fixed_positions, initial_tokens = res
    assert init_ids.shape == (256,)
    assert fixed_mask.shape == (256,)
    assert int(init_ids[0].item()) == 0  # BOS pinned when start_text is non-empty
    assert bool(fixed_mask[0].item()) is True
    assert bool(fixed_mask[-1].item()) is True
    assert bool(fixed_mask[128].item()) is False
    assert int(init_ids[128].item()) == 1  # TinyStories MASK_ID
    assert set(fixed_positions) == set(fixed_mask.nonzero(as_tuple=True)[0].tolist())
    assert len(initial_tokens) == len(fixed_positions)

