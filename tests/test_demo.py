"""Unit and API tests for the ReMDM demo backend and iter_sample generator."""
import csv
import json
import math
import sys
import threading
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import demo  # noqa: E402
from samplers import SamplerConfig, iter_sample, sample  # noqa: E402
from test_samplers import DEV, K, MASK_ID, Toy  # noqa: E402


ITER_CASES = [
    SamplerConfig("mdlm", 16, length=12),
    SamplerConfig("mdlm", 16, length=12, nucleus_p=1.0),
    SamplerConfig("mdlm", 16, length=12, precision="bf16-official"),
    SamplerConfig("mdlm", 16, length=12, precision="fp32"),
    SamplerConfig("remdm-cap", 16, length=12, eta=0.25),
    SamplerConfig("remdm-rescale", 16, length=12, eta=0.5),
    SamplerConfig("remdm-rescale", 16, length=12, eta=0.5, precision="fp32"),
    SamplerConfig("remdm-loop", 20, length=12, eta=0.25),
    SamplerConfig("fb", 16, length=12),
    SamplerConfig("remdm-conf", 16, length=12),
]


def _assert_unmasked_conf(ev):
    assert "unmasked_conf" in ev
    confs = ev["unmasked_conf"]
    assert len(confs) == len(ev["unmasked"])
    for value in confs:
        assert isinstance(value, (int, float))
        assert math.isfinite(value)
        assert 0.0 <= float(value) <= 1.0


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
        _assert_unmasked_conf(ev)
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
        SamplerConfig("mdlm", 20, length=12, precision="fp32"),
        SamplerConfig("remdm-cap", 20, length=12, eta=0.35),
        SamplerConfig("remdm-rescale", 20, length=12, eta=0.35),
        SamplerConfig("remdm-rescale", 20, length=12, eta=0.35, precision="fp32"),
        SamplerConfig("remdm-loop", 24, length=12, eta=0.35),
        SamplerConfig("remdm-loop", 24, length=12, eta=0.35, precision="fp32"),
        SamplerConfig("fb", 20, length=12),
        SamplerConfig("remdm-conf", 20, length=12),
    ],
    ids=lambda c: f"{c.sampler}-{c.precision}-eta{c.eta}",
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
        _assert_unmasked_conf(ev)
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


def _make_ui_fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.html").write_text("<!doctype html><title>ReMDM Lab</title>", encoding="utf-8")
    replays_dir = root / "replays"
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
    (replays_dir / "sample_replay.json").write_text(json.dumps(sample_replay), encoding="utf-8")
    return root


_SCORE_FIELDS = ("job", "n", "nfe", "entropy", "gen_ppl", "mauve", "mauve_std")


def _score_row(job, *, n=5000, nfe=1024, entropy=5.3, gen_ppl=30.0, mauve=0.1, mauve_std=0.01):
    return {
        "job": job,
        "n": n,
        "nfe": nfe,
        "entropy": entropy,
        "gen_ppl": gen_ppl,
        "mauve": mauve,
        "mauve_std": mauve_std,
    }


def _write_scores(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_SCORE_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_minimal_tokenizer(path: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    path.parent.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0,
        "Once": 1,
        "upon": 2,
        "a": 3,
        "time": 4,
        "The": 5,
        "end": 6,
        "story": 7,
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(path))


def _make_runs_fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    scores = root / "scores"
    scores.mkdir(parents=True, exist_ok=True)

    _write_scores(
        scores / "summary_headline_n5000.csv",
        [
            _score_row(
                "mdlm_T1024",
                n=5000,
                nfe=1024,
                entropy=5.46,
                gen_ppl=51.3,
                mauve=0.042,
                mauve_std=0.006,
            ),
            _score_row(
                "remdm-loop_T1024_eta0.02",
                n=5000,
                nfe=1024,
                entropy=5.38,
                gen_ppl=28.6,
                mauve=0.383,
                mauve_std=0.012,
            ),
        ],
    )
    _write_scores(
        scores / "summary_bf16_n5000.csv",
        [
            _score_row(
                "remdm-loop_T1024_eta0.02_bf16",
                n=5000,
                nfe=1024,
                entropy=5.39,
                gen_ppl=29.0,
                mauve=0.380,
                mauve_std=0.011,
            ),
        ],
    )
    _write_scores(
        scores / "summary_s2_n5000.csv",
        [
            _score_row(
                "remdm-loop_T1024_eta0.02_s2",
                n=5000,
                nfe=1024,
                entropy=5.36,
                gen_ppl=28.9,
                mauve=0.364,
                mauve_std=0.010,
            ),
        ],
    )

    sweep_rows = []
    for t_val in (128, 512, 1024):
        for p_suffix, entropy, mauve, gen_ppl in (
            ("", 5.4, 0.06, 40.0),
            ("_p0.85", 5.2, 0.04, 45.0),
            ("_p0.8", 5.0, 0.02, 50.0),
        ):
            sweep_rows.append(
                _score_row(
                    f"mdlm_T{t_val}{p_suffix}",
                    n=2000,
                    nfe=t_val,
                    entropy=entropy,
                    gen_ppl=gen_ppl,
                    mauve=mauve,
                    mauve_std=0.005,
                )
            )
    remdm_sweep = [
        ("remdm-cap_T128_eta0.04", 128),
        ("remdm-cap_T512_eta0.01", 512),
        ("remdm-cap_T512_eta0.02", 512),
        ("remdm-cap_T512_eta0.03", 512),
        ("remdm-cap_T512_eta0.04", 512),
        ("remdm-loop_T1024_eta0.02", 1024),
    ]
    for job, t_val in remdm_sweep:
        sweep_rows.append(
            _score_row(
                job,
                n=2000,
                nfe=t_val,
                entropy=5.3,
                gen_ppl=42.0,
                mauve=0.40,
                mauve_std=0.02,
            )
        )
    _write_scores(scores / "summary_sweep_n2000.csv", sweep_rows)

    _write_scores(
        scores / "summary_first25.csv",
        [
            _score_row(
                "mdlm_T1024",
                n=1000,
                nfe=1024,
                entropy=5.46,
                gen_ppl=51.0,
                mauve=0.05,
                mauve_std=0.008,
            ),
            _score_row(
                "remdm-loop_T1024_eta0.02",
                n=1000,
                nfe=1024,
                entropy=5.38,
                gen_ppl=29.0,
                mauve=0.39,
                mauve_std=0.012,
            ),
        ],
    )
    _write_scores(
        scores / "summary_t2048_n1000.csv",
        [
            _score_row(
                "mdlm_T2048",
                n=1000,
                nfe=2048,
                entropy=5.44,
                gen_ppl=50.4,
                mauve=0.048,
                mauve_std=0.007,
            ),
            _score_row(
                "remdm-loop_T2048_eta0.02",
                n=1000,
                nfe=2048,
                entropy=5.36,
                gen_ppl=27.8,
                mauve=0.411,
                mauve_std=0.013,
            ),
        ],
    )
    _write_scores(
        scores / "summary_t2048_p085_n1000.csv",
        [
            _score_row(
                "mdlm_T2048_p0.85",
                n=1000,
                nfe=2048,
                entropy=5.30,
                gen_ppl=47.2,
                mauve=0.071,
                mauve_std=0.009,
            ),
        ],
    )

    ppl_dir = scores / "ppl"
    ppl_dir.mkdir(parents=True, exist_ok=True)
    (ppl_dir / "human_owt_valid_n5000.json").write_text(
        json.dumps({"mauve": 1.0, "gen_ppl": 14.66, "entropy": 5.44}),
        encoding="utf-8",
    )
    diagnostic = {
        "blocks": 500,
        "corrupt_frac": 0.05,
        "n_tokens": 511000,
        "repredict": {"auroc": 0.9926, "coverage": 0.73},
        "placed": {"auroc": 0.9254, "coverage": 0.999},
        "raw": {"auroc": 0.7891, "coverage": 1.0},
    }
    (scores / "diagnostic_500.json").write_text(json.dumps(diagnostic), encoding="utf-8")

    train_dir = root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_summary = {
        "ts_cont": {"cont_subs_ppl": 25.1, "disc_subs_ppl": 0.0, "t0_recon_nll": 0.0},
        "ts_disc": {"cont_subs_ppl": 0.0, "disc_subs_ppl": 26.4, "t0_recon_nll": 0.0},
        "ts_disc_nocarry": {"cont_subs_ppl": 0.0, "disc_subs_ppl": 28.2, "t0_recon_nll": 0.0},
    }
    (train_dir / "eval_summary.json").write_text(json.dumps(eval_summary), encoding="utf-8")
    for idx, name in enumerate(("ts_cont", "ts_disc", "ts_disc_nocarry")):
        run_dir = train_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for i, step in enumerate(range(1000, 46000, 2000)):
            lines.append(
                json.dumps(
                    {
                        "step": step,
                        "hours": round(0.25 * (i + 1) * (idx + 1), 2),
                        "val_ppl": round(40.0 - 0.5 * i + idx, 3),
                        "val_nelbo": round(3.0 - 0.01 * i, 4),
                    }
                )
            )
        (run_dir / "log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _write_minimal_tokenizer(root / "data" / "tinystories_bpe8k.json")
    return root


def _write_fake_checkpoint(
    path: Path,
    *,
    vocab=50,
    dim=8,
    n_blocks=2,
    n_heads=2,
    cond_dim=16,
    step=45000,
    args=None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        "backbone.vocab_embed.embedding.weight": torch.zeros(vocab, dim),
        "backbone.sigma_map.mlp.0.weight": torch.zeros(cond_dim, dim),
        "backbone.rotary_emb.inv_freq": torch.zeros(dim // n_heads),
    }
    for block in range(n_blocks):
        state_dict[f"backbone.blocks.{block}.proj.weight"] = torch.zeros(2, 2)
    torch.save(
        {
            "model": state_dict,
            "step": step,
            "args": args
            if args is not None
            else {"objective": "custom-test", "mask_id": 7, "length": 512},
        },
        path,
    )
    return path


def _add_ts_checkpoints(runs_dir: Path):
    _write_fake_checkpoint(
        runs_dir / "train" / "ts_cont" / "last.pt", step=45000, args={"T": 0}
    )
    _write_fake_checkpoint(
        runs_dir / "train" / "ts_disc" / "last.pt", step=45000, args={"T": 1000}
    )
    _write_fake_checkpoint(
        runs_dir / "train" / "ts_disc_nocarry" / "last.pt",
        step=45000,
        args={"T": 1000, "no_carry_over": True},
    )


def test_api_status_replays_and_stop(tmp_path):
    from fastapi.testclient import TestClient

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
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    live_app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    live_res = TestClient(live_app).get("/api/results")
    assert live_res.status_code == 200
    data = live_res.json()

    assert data["source"] == "live_runs"
    assert len(data["table1"]) == 11
    by_id = {row["id"]: row for row in data["table1"]}
    assert by_id["human_owt"]["fp64"]["gen_ppl"] == pytest.approx(14.66, abs=0.05)
    assert by_id["human_owt"]["fp64"]["mauve"] == pytest.approx(1.0)
    assert by_id["human_owt"]["fp64"]["entropy"] == pytest.approx(5.44)
    assert by_id["human_owt"]["fp64"]["nfe"] is None
    assert by_id["remdm-loop_T1024_eta0.02"]["fp64"]["mauve"] == pytest.approx(0.383, abs=0.002)
    assert by_id["remdm-loop_T1024_eta0.02"]["bf16"]["mauve"] == pytest.approx(0.380, abs=0.002)
    assert by_id["remdm-loop_T1024_eta0.02"]["seed2"]["mauve"] == pytest.approx(0.364, abs=0.002)
    seed_summary = by_id["remdm-loop_T1024_eta0.02"]["seed_summary"]
    assert seed_summary["mauve_mean"] == pytest.approx(0.5 * (0.383 + 0.364))
    assert seed_summary["mauve_half_range"] == pytest.approx(0.5 * abs(0.383 - 0.364))

    me = data["matched_entropy"]
    assert set(me["mdlm_curves"].keys()) == {"128", "512", "1024"}
    for curve in me["mdlm_curves"].values():
        assert len(curve) == 3
        assert {pt["p"] for pt in curve} == {0.8, 0.85, 0.9}
        entropies = [pt["entropy"] for pt in curve]
        assert entropies == sorted(entropies)
    assert len(me["remdm_points"]) == 6
    assert all(pt["mauve_ratio"] > 1.5 for pt in me["remdm_points"])
    assert [pt["job"] for pt in me["remdm_points"]] == [
        "remdm-cap_T128_eta0.04",
        "remdm-cap_T512_eta0.01",
        "remdm-cap_T512_eta0.02",
        "remdm-cap_T512_eta0.03",
        "remdm-cap_T512_eta0.04",
        "remdm-loop_T1024_eta0.02",
    ]
    assert len(me["nfe_2000"]) >= 2
    assert len(me["nfe_2000"]) == 4
    assert len(me["nfe_1000"]) >= 4
    assert len(me["nfe_1000"]) == 5

    diag = {s["id"]: s for s in data["diagnostic"]["signals"]}
    assert data["diagnostic"]["blocks"] == 500
    assert diag["repredict"]["auroc"] == pytest.approx(0.9926, abs=0.001)
    assert diag["repredict"]["coverage"] == pytest.approx(0.73)
    assert diag["placed"]["auroc"] == pytest.approx(0.9254, abs=0.001)
    assert diag["raw"]["auroc"] == pytest.approx(0.7891, abs=0.001)

    ts = data["tinystories"]
    assert len(ts["eval_table"]) == 3
    eval_by_id = {row["id"]: row for row in ts["eval_table"]}
    assert eval_by_id["ts_cont"]["hours"] == pytest.approx(5.75, abs=0.01)
    assert eval_by_id["ts_cont"]["cont_subs_ppl"] == pytest.approx(25.1)
    assert eval_by_id["ts_disc"]["disc_subs_ppl"] == pytest.approx(26.4)
    assert eval_by_id["ts_disc_nocarry"]["disc_subs_ppl"] == pytest.approx(28.2)
    for name in ("ts_cont", "ts_disc", "ts_disc_nocarry"):
        steps = [pt["step"] for pt in ts["curves"][name]]
        assert len(steps) == len(set(steps)) == 23
        assert steps[-1] == 45000
        assert all(pt["val_ppl"] > 0 and "val_nelbo" in pt for pt in ts["curves"][name])

    assert "tuning" not in data

    # Snapshot fallback when runs_dir has no CSVs.
    (ui_dir / "results_snapshot.json").write_text(json.dumps(data), encoding="utf-8")
    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    snap_app = demo.create_app(gpu_mode=False, runs_dir=empty_runs, ui_dir=ui_dir)
    snap_res = TestClient(snap_app).get("/api/results")
    assert snap_res.status_code == 200
    snap_data = snap_res.json()
    assert snap_data["source"] == "snapshot"
    assert snap_data["table1"] == data["table1"]


def test_api_results_404_without_live_or_snapshot(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    app = demo.create_app(gpu_mode=False, runs_dir=empty_runs, ui_dir=ui_dir)
    res = TestClient(app).get("/api/results")
    assert res.status_code == 404
    assert "Neither" in res.json()["detail"]


def test_api_results_optional_tuning_sections(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    client = TestClient(app)

    initial = client.get("/api/results").json()
    assert initial["source"] == "live_runs"
    assert "tuning" not in initial

    ui_tuning = {
        "checkpoint_meta": {
            "source": "kuleshov-group/mdlm-owt",
            "resolved_path": "/secret/cache/path",
            "dim": 768,
        },
        "eval_status": "ok",
        "results": [{"config_id": "mdlm_p0.9", "sampler": "mdlm"}],
    }
    (ui_dir / "tuning_snapshot.json").write_text(json.dumps(ui_tuning), encoding="utf-8")
    from_ui = client.get("/api/results").json()
    assert from_ui["source"] == "live_runs"
    assert from_ui["tuning"]["source"] == "demo_ui/tuning_snapshot.json"
    assert "resolved_path" not in from_ui["tuning"]["checkpoint_meta"]
    assert from_ui["tuning"]["checkpoint_meta"]["dim"] == 768
    assert from_ui["tuning"]["results"] == ui_tuning["results"]

    sweep_dir = runs_dir / "tuning" / "sweep1"
    sweep_dir.mkdir(parents=True)
    runs_tuning = {
        "checkpoint_meta": {"source": "local", "resolved_path": "/secret/sweep"},
        "eval_status": "ok",
        "results": [{"config_id": "remdm_rescale_p0.9", "sampler": "remdm-rescale"}],
    }
    (sweep_dir / "tuning_results.json").write_text(
        json.dumps(runs_tuning), encoding="utf-8"
    )
    from_runs = client.get("/api/results").json()
    assert from_runs["source"] == "live_runs"
    assert from_runs["tuning"]["source"] == "runs/tuning/sweep1/tuning_results.json"
    assert from_runs["tuning"]["checkpoint_meta"] == {"source": "local"}
    assert from_runs["tuning"]["results"] == runs_tuning["results"]

    # Tuning is also attached to the snapshot fallback path.
    (ui_dir / "results_snapshot.json").write_text(
        json.dumps({"source": "old", "table1": [], "matched_entropy": {}}),
        encoding="utf-8",
    )
    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    snap_app = demo.create_app(gpu_mode=False, runs_dir=empty_runs, ui_dir=ui_dir)
    snap = TestClient(snap_app).get("/api/results").json()
    assert snap["source"] == "snapshot"
    assert snap["table1"] == []
    assert snap["tuning"]["source"] == "demo_ui/tuning_snapshot.json"


def test_model_registry_discovery_and_custom_checkpoints(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    _add_ts_checkpoints(runs_dir)
    (runs_dir / "train" / "not_a_run").mkdir()
    (runs_dir / "train" / "stray.txt").write_text("ignore", encoding="utf-8")

    custom_pt = _write_fake_checkpoint(
        tmp_path / "checkpoints" / "custom_named.pt",
        step=1234,
        args={"objective": "custom-test", "mask_id": 7, "length": 512},
    )
    path_only_pt = _write_fake_checkpoint(
        tmp_path / "checkpoints" / "path_only.pt",
        step=99,
        args={"objective": "path-test", "length": 256},
    )
    missing_pt = tmp_path / "checkpoints" / "ghost.pt"

    parsed = demo._parse_extra_checkpoints(
        [f"named={custom_pt}", str(path_only_pt), ("pair", str(custom_pt)), "", "   "]
    )
    assert parsed == [
        ("named", str(custom_pt)),
        ("path_only", str(path_only_pt)),
        ("pair", str(custom_pt)),
    ]

    mgr = demo.ModelManager(
        runs_dir=runs_dir,
        gpu_mode=False,
        extra_checkpoints=[f"named={custom_pt}", str(path_only_pt), f"ghost={missing_pt}"],
    )
    reg = mgr.registry()
    assert mgr.model_availability() == reg
    assert {
        "ts_cont",
        "mdlm-owt",
        "ts_disc",
        "ts_disc_nocarry",
        "named",
        "path_only",
        "ghost",
    } <= set(reg)
    assert "not_a_run" not in reg
    assert "stray" not in reg

    ts_cont = reg["ts_cont"]
    assert ts_cont["kind"] == "tinystories"
    assert ts_cont["tokenizer"] == "tinystories"
    assert ts_cont["available"] is True
    assert ts_cont["unavailable_reason"] is None
    assert ts_cont["objective"] == demo.TS_OBJECTIVE_LABELS["continuous"] == "Continuous SUBS"
    assert ts_cont["label"] == "TinyStories (36.9M)"
    assert ts_cont["params"] == "36.9M"
    assert ts_cont["vocab"] == demo.train_mod.VOCAB == 8192
    assert ts_cont["mask_id"] == demo.train_mod.MASK == 1
    assert ts_cont["lengths"] == [256]
    assert ts_cont["default_length"] == 256
    assert ts_cont["default_steps"] == 256
    assert ts_cont["step"] == 45000
    assert Path(ts_cont["path"]) == runs_dir / "train" / "ts_cont" / "last.pt"
    assert ts_cont["bos_id"] == 0
    assert ts_cont["eos_id"] == 0
    assert ts_cont["custom"] is False

    ts_disc = reg["ts_disc"]
    assert ts_disc["label"] == demo.TS_DISCOVERED_LABELS["discrete"]
    assert ts_disc["label"] == "TinyStories - Discrete SUBS (36.9M)"
    assert ts_disc["short_label"] == "ts_disc"
    assert ts_disc["objective"] == "Discrete SUBS"
    assert ts_disc["kind"] == "tinystories"
    assert ts_disc["tokenizer"] == "tinystories"
    assert ts_disc["available"] is True
    assert ts_disc["unavailable_reason"] is None
    assert ts_disc["params"] == "36.9M"
    assert ts_disc["vocab"] == 8192
    assert ts_disc["mask_id"] == 1
    assert ts_disc["lengths"] == [256]
    assert ts_disc["bos_id"] == 0
    assert ts_disc["eos_id"] == 0
    assert ts_disc["step"] == 45000
    assert Path(ts_disc["path"]) == runs_dir / "train" / "ts_disc" / "last.pt"
    assert ts_disc["custom"] is False

    ts_nc = reg["ts_disc_nocarry"]
    assert ts_nc["label"] == demo.TS_DISCOVERED_LABELS["discrete_nocarry"]
    assert ts_nc["label"] == "TinyStories - Discrete D3PM, no carry-over (36.9M)"
    assert ts_nc["objective"] == "Discrete D3PM no-carry"
    assert ts_nc["short_label"] == "ts_disc_nocarry"
    assert ts_nc["available"] is True

    owt = reg["mdlm-owt"]
    assert owt["label"] == "MDLM OpenWebText (169.6M)"
    assert owt["params"] == "169.6M"
    assert owt["vocab"] == demo.model_mod.VOCAB == 50258
    assert owt["mask_id"] == demo.model_mod.MASK_ID == 50257
    assert owt["available"] is True
    assert owt["objective"] == "MDLM (OpenWebText)"
    assert owt["custom"] is False
    assert owt["kind"] == "mdlm-owt"
    assert owt["tokenizer"] == "gpt2"
    assert owt["lengths"] == [256, 512, 1024]
    assert owt["default_length"] == 256
    assert isinstance(owt["cached"], bool)

    named = reg["named"]
    assert named["id"] == "named"
    assert named["label"] == "named (custom checkpoint)"
    assert named["short_label"] == "named"
    assert named["custom"] is True
    assert named["kind"] == "custom"
    assert named["path"] == str(custom_pt)
    assert named["available"] is True
    assert named["unavailable_reason"] is None
    assert named["vocab"] == 50
    assert named["mask_id"] == 7
    assert named["step"] == 1234
    assert named["objective"] == "custom-test"
    assert named["arch"] == {
        "vocab": 50,
        "dim": 8,
        "n_blocks": 2,
        "n_heads": 2,
        "cond_dim": 16,
        "causal": False,
        "params": 540,
    }
    assert named["params"] == demo._params_label(540) == "540"
    assert named["tokenizer"] == "gpt2"
    assert named["bos_id"] == 50256
    assert named["eos_id"] == 50256
    assert named["lengths"] == [256, 512]
    assert named["default_length"] == 256
    assert named["cached"] is True

    path_only = reg["path_only"]
    assert path_only["custom"] is True
    assert path_only["label"] == "path_only (custom checkpoint)"
    assert path_only["step"] == 99
    assert path_only["objective"] == "path-test"
    assert path_only["lengths"] == [256]
    assert path_only["available"] is True

    ghost = reg["ghost"]
    assert ghost["custom"] is True
    assert ghost["kind"] == "custom"
    assert ghost["available"] is False
    assert ghost["vocab"] is None
    assert ghost["mask_id"] is None
    assert "Checkpoint file not found" in ghost["unavailable_reason"]
    assert missing_pt.name in ghost["unavailable_reason"]
    assert str(tmp_path) not in ghost["unavailable_reason"]

    # Newly appearing checkpoints are discovered without restarting the manager.
    assert "late_run" not in mgr.registry()
    _write_fake_checkpoint(
        runs_dir / "train" / "late_run" / "last.pt", step=777, args={"T": 500}
    )
    reg2 = mgr.registry()
    assert "late_run" in reg2
    assert reg2["late_run"]["step"] == 777
    assert reg2["late_run"]["objective"] == "Discrete SUBS"
    assert mgr.refresh_registry()["late_run"]["step"] == 777

    app = demo.create_app(
        gpu_mode=False,
        runs_dir=runs_dir,
        ui_dir=ui_dir,
        extra_checkpoints=[f"named={custom_pt}", str(path_only_pt), f"ghost={missing_pt}"],
    )
    status = TestClient(app).get("/api/status").json()
    assert status["gpu_mode"] is False
    assert status["busy"] is False
    assert status["loaded_model"] is None
    assert status["samplers"] == list(demo.SAMPLERS) == [
        "mdlm",
        "remdm-cap",
        "remdm-rescale",
        "remdm-conf",
        "remdm-loop",
        "fb",
        "remdm-repredict",
    ]
    assert status["precisions"] == list(demo.VALID_PRECISIONS) == [
        "fp64",
        "fp32",
        "bf16-official",
    ]
    models = status["models"]
    expected_fields = (
        "id",
        "label",
        "short_label",
        "params",
        "vocab",
        "mask_id",
        "lengths",
        "default_length",
        "default_steps",
        "available",
        "unavailable_reason",
        "objective",
        "step",
        "tokenizer",
        "custom",
        "cached",
        "kind",
    )
    for name in (
        "ts_cont",
        "ts_disc",
        "ts_disc_nocarry",
        "named",
        "path_only",
        "ghost",
        "mdlm-owt",
    ):
        assert name in models
        for field in expected_fields:
            assert field in models[name], (name, field)
        assert "path" not in models[name], (name, "local path must not leak in /api/status")
    assert str(tmp_path) not in json.dumps(status)
    assert models["named"]["custom"] is True
    assert models["named"]["available"] is True
    assert models["named"]["vocab"] == 50
    assert models["named"]["mask_id"] == 7
    assert models["ghost"]["available"] is False
    assert models["ts_disc"]["objective"] == "Discrete SUBS"


def test_api_stream_unavailable_model_rejected_before_sse(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    missing_ckpt = tmp_path / "checkpoints" / "absent.pt"
    app = demo.create_app(
        gpu_mode=True,
        runs_dir=empty_runs,
        ui_dir=ui_dir,
        extra_checkpoints=[f"ghost={missing_ckpt}"],
    )
    mgr = app.state.mgr
    client = TestClient(app)
    payload = {
        "mode": "single",
        "model": "ts_cont",
        "length": 256,
        "steps": 64,
        "seed": 1,
        "left": {"sampler": "mdlm"},
    }

    r_missing_ts = client.post("/api/stream", json=payload)
    assert r_missing_ts.status_code in (400, 503)
    assert r_missing_ts.status_code == 503
    assert "application/json" in r_missing_ts.headers.get("content-type", "")
    assert "text/event-stream" not in r_missing_ts.headers.get("content-type", "")
    detail = r_missing_ts.json()["detail"]
    assert "not available" in detail
    assert "Missing TinyStories checkpoint" in detail
    assert not mgr.run_lock.locked()

    r_unknown = client.post("/api/stream", json={**payload, "model": "does_not_exist"})
    assert r_unknown.status_code == 400
    assert "application/json" in r_unknown.headers.get("content-type", "")
    assert "text/event-stream" not in r_unknown.headers.get("content-type", "")
    assert "Unknown model" in r_unknown.json()["detail"]

    r_ghost = client.post("/api/stream", json={**payload, "model": "ghost"})
    assert r_ghost.status_code == 503
    assert "application/json" in r_ghost.headers.get("content-type", "")
    assert "text/event-stream" not in r_ghost.headers.get("content-type", "")
    ghost_detail = r_ghost.json()["detail"]
    assert "ghost" in ghost_detail
    assert "not available" in ghost_detail
    assert "Checkpoint file not found" in ghost_detail

    _write_fake_checkpoint(
        empty_runs / "train" / "ts_disc" / "last.pt", args={"T": 1000}
    )
    r_disc = client.post("/api/stream", json={**payload, "model": "ts_disc"})
    assert r_disc.status_code == 503
    assert "application/json" in r_disc.headers.get("content-type", "")
    assert "text/event-stream" not in r_disc.headers.get("content-type", "")
    disc_detail = r_disc.json()["detail"]
    assert "not available" in disc_detail
    assert "Missing TinyStories tokenizer" in disc_detail
    assert not mgr.run_lock.locked()


def test_api_stream_checkpoint_vs_checkpoint_validation(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    _add_ts_checkpoints(runs_dir)
    mgr = demo.ModelManager(runs_dir=runs_dir, gpu_mode=False)
    valid = {
        "mode": "compare",
        "model": "ts_cont",
        "length": 256,
        "steps": 64,
        "seed": 42,
        "start_text": "Once upon a time,",
        "end_text": "The end.",
        "left": {
            "model": "ts_disc",
            "sampler": "mdlm",
            "eta": 0.0,
            "nucleus_p": 0.9,
            "precision": "fp64",
        },
        "right": {
            "model": "ts_cont",
            "sampler": "remdm-rescale",
            "eta": 0.3,
            "nucleus_p": 0.9,
            "precision": "fp32",
            "t_on": 0.6,
            "t_off": 0.1,
            "alpha_on": 0.85,
        },
    }

    plan = demo._validate_stream_payload(valid, mgr)
    assert plan.left_model == "ts_disc"
    assert plan.right_model == "ts_cont"
    assert plan.same_model is False
    assert plan.meta["mode"] == "compare"
    assert plan.meta["left"]["model"] == "ts_disc"
    assert plan.meta["right"]["model"] == "ts_cont"
    assert plan.right_cfg.precision == "fp32"
    assert plan.right_cfg.t_on == 0.6
    meta, left_cfg, right_cfg, tok, fixed_info = plan
    assert meta is plan.meta
    assert left_cfg is plan.left_cfg
    assert right_cfg is plan.right_cfg
    assert tok is plan.tok("ts_disc")
    assert fixed_info is plan.fixed_for("ts_disc")
    assert fixed_info is not None and len(fixed_info) == 4
    assert fixed_info[0].shape == (256,)
    assert plan.tok("ts_cont") is not None
    assert set(plan.tokenizers) == {"ts_disc", "ts_cont"}
    assert set(plan.fixed) == {"ts_disc", "ts_cont"}

    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    client = TestClient(app)

    r_offline = client.post("/api/stream", json=valid)
    assert r_offline.status_code == 503
    assert "application/json" in r_offline.headers.get("content-type", "")
    assert "GPU live generation is disabled" in r_offline.json()["detail"]

    bad_right = {**valid, "right": {**valid["right"], "model": "bogus_model"}}
    r_bad_right = client.post("/api/stream", json=bad_right)
    assert r_bad_right.status_code == 400
    assert "Unknown model" in r_bad_right.json()["detail"]
    assert "bogus_model" in r_bad_right.json()["detail"]

    bad_left = {**valid, "left": {**valid["left"], "model": "bogus_model"}}
    r_bad_left = client.post("/api/stream", json=bad_left)
    assert r_bad_left.status_code == 400
    assert "Unknown model" in r_bad_left.json()["detail"]

    incompat = {
        **valid,
        "length": 512,
        "left": {**valid["left"], "model": "mdlm-owt"},
        "right": {**valid["right"], "model": "ts_cont"},
    }
    r_incompat = client.post("/api/stream", json=incompat)
    assert r_incompat.status_code == 400
    incompat_detail = r_incompat.json()["detail"]
    assert "Length 512 is not valid for ts_cont" in incompat_detail
    assert "allowed: [256]" in incompat_detail

    no_right = {k: v for k, v in valid.items() if k != "right"}
    r_no_right = client.post("/api/stream", json=no_right)
    assert r_no_right.status_code == 400
    assert "right sampler config is required" in r_no_right.json()["detail"]

    r_bad_mode = client.post("/api/stream", json={**valid, "mode": "weird"})
    assert r_bad_mode.status_code == 400
    assert "mode must be" in r_bad_mode.json()["detail"]


def test_schedule_knob_validation(tmp_path):
    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    _add_ts_checkpoints(runs_dir)
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    client = TestClient(app)

    pane = {
        "sampler": "remdm-rescale",
        "eta": 0.3,
        "nucleus_p": 0.95,
        "precision": "fp32",
        "t_on": 0.6,
        "t_off": 0.1,
        "alpha_on": 0.85,
    }
    clean, cfg = demo._validate_pane(pane, "left", 64, 256)
    assert clean == {**pane, "paradigm": "diffusion"}
    assert cfg == SamplerConfig(
        sampler="remdm-rescale",
        steps=64,
        nucleus_p=0.95,
        eta=0.3,
        t_on=0.6,
        t_off=0.1,
        alpha_on=0.85,
        length=256,
        precision="fp32",
    )

    payload = {
        "mode": "single",
        "model": "ts_cont",
        "length": 256,
        "steps": 64,
        "seed": 42,
        "left": pane,
    }
    r_valid = client.post("/api/stream", json=payload)
    assert r_valid.status_code == 503
    assert "GPU live generation is disabled" in r_valid.json()["detail"]

    loop_pane = {
        "sampler": "remdm-loop",
        "eta": 0.02,
        "nucleus_p": 0.9,
        "precision": "fp64",
        "t_on": 0.55,
        "t_off": 0.05,
        "alpha_on": 0.9,
    }
    r_loop = client.post("/api/stream", json={**payload, "left": loop_pane})
    assert r_loop.status_code == 503

    invalid_cases = [
        ({**pane, "t_on": 0.05, "t_off": 0.05}, "0 < t_off < t_on < 1"),
        ({**pane, "t_on": 1.0}, "0 < t_off < t_on < 1"),
        ({**pane, "t_off": 0.0}, "0 < t_off < t_on < 1"),
        ({**pane, "t_on": -0.1}, "0 < t_off < t_on < 1"),
        ({**pane, "alpha_on": 0.05}, "alpha_on must be in [0.1, 1)"),
        ({**pane, "alpha_on": 1.0}, "alpha_on must be in [0.1, 1)"),
        ({**pane, "eta": -0.01}, "eta must be in [0, 1]"),
        ({**pane, "eta": 1.01}, "eta must be in [0, 1]"),
        ({**pane, "nucleus_p": 0.0}, "nucleus_p must be in (0, 1]"),
        ({**pane, "nucleus_p": 1.01}, "nucleus_p must be in (0, 1]"),
        ({**pane, "precision": "int8"}, "Invalid left precision"),
        ({**pane, "sampler": "not-a-sampler"}, "Unknown left sampler"),
        ({**pane, "t_on": "abc"}, "Invalid numeric parameter in left"),
    ]
    for bad_pane, fragment in invalid_cases:
        resp = client.post("/api/stream", json={**payload, "left": bad_pane})
        assert resp.status_code == 400, (bad_pane, resp.text)
        assert "text/event-stream" not in resp.headers.get("content-type", "")
        assert fragment.lower() in resp.json()["detail"].lower(), (
            bad_pane,
            resp.json()["detail"],
        )

    r_non_dict = client.post("/api/stream", json={**payload, "left": "not-a-dict"})
    assert r_non_dict.status_code == 400
    assert "Invalid left sampler config" in r_non_dict.json()["detail"]

    with pytest.raises(HTTPException) as exc_info:
        demo._validate_pane([], "left", 64, 256)
    assert exc_info.value.status_code == 400


def test_api_tokenize_budget(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    client = TestClient(app)
    tok = app.state.mgr.get_tokenizer("ts_cont")

    payload = {
        "model": "ts_cont",
        "length": 256,
        "start_text": "Once upon a time,",
        "end_text": "The end.",
    }
    res = client.post("/api/tokenize_budget", json=payload)
    assert res.status_code == 200
    data = res.json()
    expected_start = 1 + len(tok.encode("Once upon a time,"))
    expected_end = len(tok.encode(" The end."))
    assert data["model"] == "ts_cont"
    assert data["length"] == 256
    assert data["start_tokens"] == expected_start
    assert data["end_tokens"] == expected_end
    assert data["used"] == expected_start + expected_end
    assert data["limit"] == data["max_allowed"] == 256 - 8
    assert data["bos_pinned"] is True
    assert data["ok"] is True
    assert "prompt tokens used" in data["message"]
    assert "keeps 8 positions free" in data["message"]

    empty = client.post(
        "/api/tokenize_budget",
        json={"model": "ts_cont", "length": 256, "start_text": "", "end_text": ""},
    ).json()
    assert empty["start_tokens"] == 0
    assert empty["end_tokens"] == 0
    assert empty["used"] == 0
    assert empty["bos_pinned"] is False
    assert empty["ok"] is True

    end_only = client.post(
        "/api/tokenize_budget",
        json={"model": "ts_cont", "length": 32, "end_text": "The end."},
    ).json()
    assert end_only["start_tokens"] == 0
    assert end_only["end_tokens"] == expected_end
    assert end_only["bos_pinned"] is False
    assert end_only["max_allowed"] == 32 - 8 == 24
    assert end_only["ok"] is True

    long_text = " ".join(["story"] * 300)
    over = client.post(
        "/api/tokenize_budget", json={**payload, "start_text": long_text}
    )
    assert over.status_code == 200
    bad = over.json()
    expected_long = 1 + len(tok.encode(long_text))
    assert bad["ok"] is False
    assert bad["bos_pinned"] is True
    assert bad["start_tokens"] == expected_long
    assert bad["used"] == expected_long + bad["end_tokens"]
    assert bad["used"] > bad["max_allowed"] == 248
    assert "too long" in bad["message"].lower()

    assert (
        client.post("/api/tokenize_budget", json={**payload, "model": "nope"}).status_code
        == 400
    )
    bad_len = client.post("/api/tokenize_budget", json={**payload, "length": "abc"})
    assert bad_len.status_code == 400
    assert "length must be an integer" in bad_len.json()["detail"]
    bad_json = client.post(
        "/api/tokenize_budget",
        content="not json",
        headers={"content-type": "application/json"},
    )
    assert bad_json.status_code == 400
    assert "Invalid JSON" in bad_json.json()["detail"]
    bad_obj = client.post("/api/tokenize_budget", json=["not", "a", "dict"])
    assert bad_obj.status_code == 400
    assert "JSON object" in bad_obj.json()["detail"]

    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    app_missing = demo.create_app(gpu_mode=False, runs_dir=empty_runs, ui_dir=ui_dir)
    missing = TestClient(app_missing).post(
        "/api/tokenize_budget", json={"model": "ts_cont", "length": 256}
    )
    assert missing.status_code == 503
    assert "Missing TinyStories tokenizer" in missing.json()["detail"]


class _TinyModel(torch.nn.Module):
    """Tiny CPU-only denoiser with 4-token vocab (3 tokens + mask_id=3)."""

    def __init__(self, vocab=4, seed=7):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(torch.randn(vocab, vocab, generator=gen) * 0.5)

    def hidden(self, x):
        return torch.nn.functional.embedding(x, self.weight)

    def logits(self, hidden):
        return hidden


def _install_cpu_toy(monkeypatch, mgr, *, length=12, steps=32):
    base = mgr.registry()
    entry = dict(base["ts_cont"])
    entry.update(
        {
            "id": "ts_cont",
            "label": "CPU toy",
            "params": "4",
            "vocab": K + 1,
            "mask_id": MASK_ID,
            "bos_id": 0,
            "eos_id": 0,
            "lengths": [length],
            "default_length": length,
            "default_steps": steps,
            "available": True,
            "unavailable_reason": None,
            "kind": "tinystories",
            "tokenizer": "tinystories",
            "custom": False,
        }
    )
    toy = _TinyModel(vocab=K + 1, seed=7)
    mgr.gpu_mode = True
    mgr.device = "cpu"
    monkeypatch.setattr(
        mgr,
        "registry",
        lambda: {"ts_cont": dict(entry), "mdlm-owt": base["mdlm-owt"]},
    )
    monkeypatch.setattr(
        mgr, "load_model", lambda model_name, device=None: toy
    )
    return toy


def _sse_events(text):
    events = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        events.append((event_name, data))
    return events


def test_api_stream_busy_lock_and_release(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    mgr = app.state.mgr
    _install_cpu_toy(monkeypatch, mgr, length=12, steps=32)
    client = TestClient(app)
    payload = {
        "mode": "single",
        "model": "ts_cont",
        "length": 12,
        "steps": 32,
        "seed": 5,
        "left": {"sampler": "remdm-cap", "eta": 0.2, "nucleus_p": 0.9, "precision": "fp64"},
    }

    assert mgr.run_lock.acquire(blocking=False) is True
    try:
        assert client.get("/api/status").json()["busy"] is True
        busy = client.post("/api/stream", json=payload)
        assert busy.status_code == 409
        assert "application/json" in busy.headers.get("content-type", "")
        assert "text/event-stream" not in busy.headers.get("content-type", "")
        assert "already running" in busy.json()["detail"].lower()
        assert "event:" not in busy.text
    finally:
        mgr.run_lock.release()
    assert not mgr.run_lock.locked()
    assert client.get("/api/status").json()["busy"] is False

    ok = client.post("/api/stream", json=payload)
    assert ok.status_code == 200
    assert ok.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(ok.text)
    names = [name for name, _ in events]
    assert names[0] == "init"
    assert names[-1] == "done"
    assert "error" not in names
    steps = [data for name, data in events if name == "step"]
    assert len(steps) >= 32
    assert steps[0]["step"] == 1
    assert steps[0]["t"] <= 1.0
    assert "left" in steps[0]["panes"]
    first_left = steps[0]["panes"]["left"]
    assert {
        "changes",
        "confs",
        "remasked",
        "remask_count",
        "nfe",
        "masked",
    } <= set(first_left)
    for step in steps:
        pane = step["panes"].get("left")
        if pane is not None:
            assert len(pane["confs"]) == len(pane["changes"])
            for value in pane["confs"]:
                assert math.isfinite(value)
                assert 0.0 <= value <= 1.0
    init_data = events[0][1]
    assert init_data["meta"]["mode"] == "single"
    assert init_data["meta"]["model"] == "ts_cont"
    assert init_data["fixed_positions"] == []
    assert init_data["initial_tokens"] == []
    done_data = events[-1][1]
    assert done_data["cancelled"] is False
    assert "left" in done_data["final"]
    assert done_data["final"]["left"]["nfe"] > 0
    assert done_data["final"]["left"]["remasks"] >= 0
    assert not mgr.run_lock.locked()
    assert client.get("/api/status").json()["busy"] is False

    def fail_load(model_name, device=None):
        raise RuntimeError("toy exploded")

    monkeypatch.setattr(mgr, "load_model", fail_load)
    err = client.post("/api/stream", json=payload)
    assert err.status_code == 200
    err_events = _sse_events(err.text)
    err_names = [name for name, _ in err_events]
    assert err_names[0] == "init"
    assert "error" in err_names
    err_data = [data for name, data in err_events if name == "error"][0]
    assert "toy exploded" in err_data["message"]
    assert not mgr.run_lock.locked()
    assert client.get("/api/status").json()["busy"] is False


def test_api_stream_validation_and_offline_503(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    _add_ts_checkpoints(runs_dir)
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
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


def test_build_fixed_tensors_infilling(tmp_path):
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    mgr = demo.ModelManager(runs_dir=runs_dir, gpu_mode=False)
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

    end_only = demo.build_fixed_tensors(tok, "ts_cont", 32, "", "The end.")
    end_ids, end_mask, end_positions, end_tokens = end_only
    assert int(end_ids[0].item()) == 1  # No BOS pin without start_text
    assert bool(end_mask[0].item()) is False
    assert bool(end_mask[-1].item()) is True
    assert set(end_positions) == set(end_mask.nonzero(as_tuple=True)[0].tolist())
    assert len(end_tokens) == len(end_positions)

    with pytest.raises(ValueError):
        demo.build_fixed_tensors(tok, "ts_cont", 16, " ".join(["story"] * 20), "")


def test_favicon_and_tuning_snapshot_sanitization(tmp_path):
    from fastapi.testclient import TestClient

    real_ui = ROOT / "demo_ui"
    runs_dir = tmp_path / "empty_runs"
    runs_dir.mkdir()
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=real_ui)
    client = TestClient(app)

    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "icon" in fav.headers.get("content-type", "")
    assert len(fav.content) > 100

    res = client.get("/api/results")
    assert res.status_code == 200
    body = res.json()
    assert "tuning" in body
    tuning = body["tuning"]
    assert tuning["source"] == "demo_ui/tuning_snapshot.json"
    assert len(tuning["results"]) >= 6
    assert "eval_tokenizer" not in tuning
    meta = tuning["checkpoint_meta"]
    for forbidden in ("resolved_path", "path", "cwd", "checkpoint_path"):
        assert forbidden not in meta
    assert "C:" not in str(meta.get("source", "")) and "\\" not in str(meta.get("source", ""))

class _ToyRawTokenizer:
    """Minimal whitespace tokenizer compatible with TokenizerAdapter (gpt2 kind)."""

    def __init__(self):
        words = ["Once", "upon", "a", "time", "The", "end", "story", "fox"]
        self._vocab = {w: i + 1 for i, w in enumerate(words)}
        self._inv = {v: k for k, v in self._vocab.items()}
        self.eos_token_id = 10

    def encode(self, text, add_special_tokens=False):
        return [self._vocab[w] for w in str(text).split() if w in self._vocab]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self._inv.get(int(i), "?") for i in ids)


class ToyCausalLM(torch.nn.Module):
    """Tiny mock HF-style causal LM exposing logits + KV cache."""

    def __init__(self, vocab=11, dim=8, seed=3):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab = vocab
        self.embed = torch.nn.Parameter(torch.randn(vocab, dim, generator=gen) * 0.7)
        self.proj = torch.nn.Parameter(torch.randn(dim, vocab, generator=gen) * 0.7)
        self.calls = 0

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        self.calls += 1
        ids = input_ids.reshape(1, -1)
        embs = torch.nn.functional.embedding(ids, self.embed)
        if past_key_values is not None:
            embs = torch.cat([past_key_values[0], embs], dim=1)
        lengths = torch.arange(
            1, embs.shape[1] + 1, device=embs.device, dtype=embs.dtype
        ).view(1, -1, 1)
        ctx = torch.cumsum(embs, dim=1) / lengths
        logits = ctx @ self.proj
        new_past = (embs,) if use_cache else None
        return types.SimpleNamespace(logits=logits, past_key_values=new_past)


class FallbackCausalLM(torch.nn.Module):
    """DiT(causal=True)-like module without KV cache: forward(x, sigma) -> logits."""

    def __init__(self, toy: ToyCausalLM):
        super().__init__()
        self.toy = toy

    def forward(self, x, sigma=None):
        return self.toy(x).logits


def test_iter_sample_ar_determinism_and_schema():
    cfg = SamplerConfig("ar", 24, length=16, nucleus_p=0.9, precision="fp64")
    model_a = ToyCausalLM(vocab=11, seed=3)
    model_b = ToyCausalLM(vocab=11, seed=3)
    model_c = ToyCausalLM(vocab=11, seed=3)
    ev_a = list(
        demo.iter_sample_ar(
            model_a, cfg, torch.Generator("cpu").manual_seed(11), device="cpu", bos_id=10
        )
    )
    ev_b = list(
        demo.iter_sample_ar(
            model_b, cfg, torch.Generator("cpu").manual_seed(11), device="cpu", bos_id=10
        )
    )
    ev_c = list(
        demo.iter_sample_ar(
            model_c, cfg, torch.Generator("cpu").manual_seed(12), device="cpu", bos_id=10
        )
    )
    assert len(ev_a) == cfg.steps
    assert [e["x"].tolist() for e in ev_a] == [e["x"].tolist() for e in ev_b]
    assert [e["unmasked_conf"] for e in ev_a] == [e["unmasked_conf"] for e in ev_b]
    assert ev_a[-1]["x"].tolist() != ev_c[-1]["x"].tolist()

    state = [-1] * cfg.length
    for ev in ev_a:
        assert set(ev) == {
            "step",
            "t",
            "x",
            "unmasked",
            "unmasked_conf",
            "remasked",
            "nfe",
            "masked",
        }
        assert ev["remasked"] == []
        assert len(ev["unmasked_conf"]) == len(ev["unmasked"])
        for conf in ev["unmasked_conf"]:
            assert isinstance(conf, float)
            assert math.isfinite(conf)
            assert 0.0 <= conf <= 1.0
        for pos, tok in ev["unmasked"]:
            state[pos] = tok
        assert state == ev["x"].tolist()
        assert ev["masked"] == state.count(-1)
    assert ev_a[-1]["masked"] == 0
    assert all(tok >= 0 for tok in state)
    assert ev_a[-1]["nfe"] == cfg.length
    assert model_a.calls == ev_a[-1]["nfe"]
    assert ev_a[-1]["t"] == 0.0


def test_iter_sample_ar_pins_prefix_and_ignores_suffix():
    cfg = SamplerConfig("ar", 16, length=20, precision="fp64")
    model = ToyCausalLM(vocab=11, seed=5)
    init_ids = torch.full((20,), -1, dtype=torch.long)
    fixed_mask = torch.zeros(20, dtype=torch.bool)
    prefix = [1, 2, 3]
    for i, tid in enumerate(prefix):
        init_ids[i] = tid
        fixed_mask[i] = True
    # A pinned suffix position is ignored by AR.
    init_ids[19] = 8
    fixed_mask[19] = True
    events = list(
        demo.iter_sample_ar(
            model,
            cfg,
            torch.Generator("cpu").manual_seed(4),
            device="cpu",
            bos_id=10,
            fixed=(init_ids, fixed_mask),
        )
    )
    assert len(events) == cfg.steps
    state = [-1] * 20
    state[:3] = prefix
    total_gen = 0
    seen_positions = set()
    for ev in events:
        row = ev["x"].tolist()
        assert row[:3] == prefix
        for pos, tok in ev["unmasked"]:
            assert pos >= 3
            state[pos] = tok
            seen_positions.add(pos)
        total_gen += len(ev["unmasked"])
        assert state == row
        assert ev["masked"] == 17 - total_gen
    assert events[-1]["masked"] == 0
    assert events[-1]["nfe"] == 17
    assert 19 in seen_positions
    assert all(tok >= 0 for tok in state)


@pytest.mark.parametrize("precision", ["fp64", "fp32", "bf16-official"])
@pytest.mark.parametrize("nucleus_p", [0.9, 1.0])
def test_iter_sample_ar_precision_and_nucleus(precision, nucleus_p):
    cfg = SamplerConfig(
        "ar", 16, length=12, nucleus_p=nucleus_p, precision=precision
    )
    model = ToyCausalLM(vocab=11, seed=9)
    events = list(
        demo.iter_sample_ar(
            model, cfg, torch.Generator("cpu").manual_seed(3), device="cpu", bos_id=10
        )
    )
    assert len(events) == cfg.steps
    assert events[-1]["masked"] == 0
    assert bool((events[-1]["x"] >= 0).all())
    for ev in events:
        for conf in ev["unmasked_conf"]:
            assert math.isfinite(conf)
            assert 0.0 <= conf <= 1.0


def test_iter_sample_ar_cancel_and_no_cache_fallback():
    cfg = SamplerConfig("ar", 32, length=16, precision="fp64")
    cancel = threading.Event()
    cancel.set()
    model = ToyCausalLM(vocab=11, seed=2)
    events = list(
        demo.iter_sample_ar(
            model,
            cfg,
            torch.Generator("cpu").manual_seed(1),
            device="cpu",
            bos_id=10,
            cancel_event=cancel,
        )
    )
    assert len(events) < cfg.steps
    assert events[-1]["masked"] > 0
    assert bool((events[-1]["x"] < 0).any())

    cancel2 = threading.Event()
    model2 = ToyCausalLM(vocab=11, seed=2)
    gen = demo.iter_sample_ar(
        model2,
        cfg,
        torch.Generator("cpu").manual_seed(1),
        device="cpu",
        bos_id=10,
        cancel_event=cancel2,
    )
    collected = []
    for idx, ev in enumerate(gen):
        collected.append(ev)
        if idx == 2:
            cancel2.set()
    assert len(collected) < cfg.steps
    assert collected[-1]["masked"] > 0

    cfg2 = SamplerConfig("ar", 20, length=14, precision="fp64")
    kv_model = ToyCausalLM(vocab=11, seed=6)
    fb_model = FallbackCausalLM(ToyCausalLM(vocab=11, seed=6))
    ev_kv = list(
        demo.iter_sample_ar(
            kv_model,
            cfg2,
            torch.Generator("cpu").manual_seed(8),
            device="cpu",
            bos_id=10,
        )
    )
    ev_fb = list(
        demo.iter_sample_ar(
            fb_model,
            cfg2,
            torch.Generator("cpu").manual_seed(8),
            device="cpu",
            bos_id=10,
        )
    )
    assert len(ev_kv) == len(ev_fb) == cfg2.steps
    assert torch.equal(ev_kv[-1]["x"], ev_fb[-1]["x"])
    assert [e["unmasked_conf"] for e in ev_kv] == [
        e["unmasked_conf"] for e in ev_fb
    ]
    assert ev_fb[-1]["nfe"] == 14
    assert ev_fb[-1]["masked"] == 0


def test_ar_models_registry_and_extra_ar(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")

    mgr = demo.ModelManager(runs_dir=runs_dir, gpu_mode=False)
    reg = mgr.registry()
    gpt2 = reg["gpt2-ar"]
    assert gpt2["label"] == "GPT-2 Small AR (124.4M)"
    assert gpt2["short_label"] == "gpt2-ar"
    assert gpt2["paradigm"] == "ar"
    assert gpt2["kind"] == "hf-ar"
    assert gpt2["repo_id"] == "openai-community/gpt2"
    assert gpt2["params"] == "124.4M"
    assert gpt2["vocab"] == 50257
    assert gpt2["mask_id"] is None
    assert gpt2["bos_id"] == 50256 and gpt2["eos_id"] == 50256
    assert gpt2["lengths"] == [256, 512, 1024]
    assert gpt2["default_length"] == 256
    assert gpt2["default_steps"] == 256
    assert gpt2["tokenizer"] == "gpt2"
    assert gpt2["objective"] == "Autoregressive (GPT-2)"
    assert gpt2["available"] is True
    assert isinstance(gpt2["cached"], bool)

    tsar = reg["ts-ar"]
    assert tsar["label"] == "TinyStories-33M AR (33.4M)"
    assert tsar["short_label"] == "ts-ar"
    assert tsar["paradigm"] == "ar"
    assert tsar["kind"] == "hf-ar"
    assert tsar["repo_id"] == "roneneldan/TinyStories-33M"
    assert tsar["params"] == "33.4M"
    assert tsar["vocab"] == 50257
    assert tsar["mask_id"] is None
    assert tsar["bos_id"] == 50256 and tsar["eos_id"] == 50256
    assert tsar["lengths"] == [256, 512]
    assert tsar["objective"] == "Autoregressive (TinyStories)"
    assert tsar["available"] is True
    assert isinstance(tsar["cached"], bool)

    assert reg["ts_cont"]["paradigm"] == "diffusion"
    assert reg["mdlm-owt"]["paradigm"] == "diffusion"

    ckpt = tmp_path / "checkpoints" / "myar.ckpt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {
                "backbone.vocab_embed.embedding.weight": torch.zeros(50, 8),
                "backbone.sigma_map.mlp.0.weight": torch.zeros(16, 8),
            },
            "step": 2,
            "args": {"objective": "ar-test"},
        },
        ckpt,
    )
    empty_ckpt = tmp_path / "checkpoints" / "empty_ar.ckpt"
    torch.save({"state_dict": {}, "step": 1}, empty_ckpt)

    mgr_extra = demo.ModelManager(
        runs_dir=runs_dir,
        gpu_mode=False,
        extra_ar_models=[
            f"localar={ckpt}",
            str(empty_ckpt),
            "myar=some-org/tiny-ar",
            "plain-org/plain-ar",
        ],
    )
    reg2 = mgr_extra.registry()
    local = reg2["localar"]
    assert local["kind"] == "ar-ckpt"
    assert local["paradigm"] == "ar"
    assert local["custom"] is True
    assert local["path"] == str(ckpt)
    assert local["vocab"] == 50
    assert local["mask_id"] is None
    assert local["tokenizer"] == "gpt2"
    assert local["bos_id"] == 50256 and local["eos_id"] == 50256
    assert local["lengths"] == [256, 512, 1024]
    assert local["default_length"] == 256
    assert local["available"] is True

    empty = reg2["empty_ar"]
    assert empty["kind"] == "ar-ckpt"
    assert empty["vocab"] == 50257
    assert empty["available"] is True

    hf = reg2["myar"]
    assert hf["kind"] == "hf-ar"
    assert hf["paradigm"] == "ar"
    assert hf["custom"] is True
    assert hf["repo_id"] == "some-org/tiny-ar"
    assert hf["tokenizer"] == "some-org/tiny-ar"
    assert hf["lengths"] == [256, 512, 1024]
    assert hf["default_length"] == 256
    assert hf["bos_id"] == 50256 and hf["eos_id"] == 50256
    assert isinstance(hf["cached"], bool)
    assert hf["cached"] == mgr_extra._hf_ar_cached("some-org/tiny-ar")
    assert hf["available"] is True
    assert hf["objective"] == "Autoregressive (some-org/tiny-ar)"
    assert reg2["plain-ar"]["repo_id"] == "plain-org/plain-ar"
    assert mgr_extra._registry_signature() != mgr._registry_signature()

    app = demo.create_app(
        gpu_mode=False,
        runs_dir=runs_dir,
        ui_dir=ui_dir,
        extra_ar_models=[f"localar={ckpt}", "myar=some-org/tiny-ar"],
    )
    status = TestClient(app).get("/api/status").json()
    models = status["models"]
    assert models["gpt2-ar"]["paradigm"] == "ar"
    assert models["ts-ar"]["paradigm"] == "ar"
    assert models["ts_cont"]["paradigm"] == "diffusion"
    assert models["mdlm-owt"]["paradigm"] == "diffusion"
    assert models["localar"]["kind"] == "ar-ckpt"
    assert "path" not in models["localar"]
    assert str(tmp_path) not in json.dumps(status)


def test_api_tokenize_budget_ar_ignores_end_text(tmp_path):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    mgr = app.state.mgr
    mgr._tokenizers["gpt2-ar"] = demo.TokenizerAdapter(
        "mdlm-owt", _ToyRawTokenizer(), eos_id=10
    )
    client = TestClient(app)
    res = client.post(
        "/api/tokenize_budget",
        json={
            "model": "gpt2-ar",
            "length": 256,
            "start_text": "Once upon",
            "end_text": "The end",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["model"] == "gpt2-ar"
    assert data["start_tokens"] == 3
    assert data["end_tokens"] == 0
    assert data["ar_suffix_ignored"] is True
    assert data["used"] == 3
    assert data["ok"] is True
    assert "ignores ending text" in data["message"].lower()

    no_end = client.post(
        "/api/tokenize_budget",
        json={
            "model": "gpt2-ar",
            "length": 256,
            "start_text": "Once upon",
            "end_text": "",
        },
    ).json()
    assert no_end["ar_suffix_ignored"] is False
    assert no_end["end_tokens"] == 0


def _install_cpu_ar_toy(monkeypatch, mgr, *, length=24, steps=32):
    from tokenizers import Tokenizer

    base = mgr.registry()
    ts_entry = dict(base["ts_cont"])
    toy_vocab = max(9, K + 1)
    ts_entry.update(
        {
            "id": "ts_cont",
            "label": "CPU toy diffusion",
            "params": "9",
            "paradigm": "diffusion",
            "vocab": toy_vocab,
            "mask_id": MASK_ID,
            "bos_id": 0,
            "eos_id": 0,
            "lengths": [length],
            "default_length": length,
            "default_steps": steps,
            "available": True,
            "unavailable_reason": None,
            "kind": "tinystories",
            "tokenizer": "tinystories",
            "custom": False,
        }
    )
    ar_entry = dict(base["gpt2-ar"])
    ar_entry.update(
        {
            "id": "gpt2-ar",
            "label": "CPU toy AR",
            "short_label": "gpt2-ar",
            "params": "11",
            "paradigm": "ar",
            "kind": "hf-ar",
            "vocab": 11,
            "mask_id": None,
            "bos_id": 10,
            "eos_id": 10,
            "lengths": [length],
            "default_length": length,
            "default_steps": steps,
            "tokenizer": "gpt2",
            "available": True,
            "unavailable_reason": None,
            "cached": True,
            "custom": False,
        }
    )
    diff_model = _TinyModel(vocab=toy_vocab, seed=7)
    ar_model = ToyCausalLM(vocab=11, seed=7)
    mgr.gpu_mode = True
    mgr.device = "cpu"
    monkeypatch.setattr(
        mgr,
        "registry",
        lambda: {"ts_cont": dict(ts_entry), "gpt2-ar": dict(ar_entry)},
    )
    monkeypatch.setattr(
        mgr,
        "load_model",
        lambda model_name, device=None: ar_model if model_name == "gpt2-ar" else diff_model,
    )
    mgr._tokenizers.clear()
    mgr._tokenizers["gpt2-ar"] = demo.TokenizerAdapter(
        "mdlm-owt", _ToyRawTokenizer(), eos_id=10
    )
    ts_raw_path = mgr.runs_dir / "data" / "tinystories_bpe8k.json"
    mgr._tokenizers["ts_cont"] = demo.TokenizerAdapter(
        "ts_cont", Tokenizer.from_file(str(ts_raw_path)), eos_id=0
    )
    return ar_model, diff_model


def test_api_stream_single_ar(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    mgr = app.state.mgr
    _install_cpu_ar_toy(monkeypatch, mgr, length=24, steps=32)
    client = TestClient(app)
    payload = {
        "mode": "single",
        "model": "gpt2-ar",
        "length": 24,
        "steps": 32,
        "seed": 5,
        "start_text": "",
        "end_text": "",
        "left": {"sampler": "ar", "nucleus_p": 0.9, "precision": "fp64"},
    }
    resp = client.post("/api/stream", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "init"
    assert names[-1] == "done"
    assert "error" not in names
    init_data = events[0][1]
    assert init_data["meta"]["left"]["sampler"] == "ar"
    assert init_data["meta"]["left"]["paradigm"] == "ar"
    steps = [data for name, data in events if name == "step"]
    assert len(steps) == 32
    assert steps[0]["step"] == 1
    assert steps[-1]["step"] == 32
    total_changes = 0
    for step in steps:
        pane = step["panes"]["left"]
        total_changes += len(pane["changes"])
        for value in pane["confs"]:
            assert math.isfinite(value)
            assert 0.0 <= value <= 1.0
    assert steps[-1]["panes"]["left"]["masked"] == 0
    assert total_changes == 24
    done_data = events[-1][1]
    assert done_data["cancelled"] is False
    assert done_data["final"]["left"]["nfe"] == 24
    assert done_data["final"]["left"]["remasks"] == 0
    assert not mgr.run_lock.locked()


def test_api_stream_compare_diffusion_vs_ar(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    mgr = app.state.mgr
    _install_cpu_ar_toy(monkeypatch, mgr, length=24, steps=32)
    client = TestClient(app)
    payload = {
        "mode": "compare",
        "model": "ts_cont",
        "length": 24,
        "steps": 32,
        "seed": 7,
        "start_text": "Once upon",
        "end_text": "The end",
        "left": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
        "right": {
            "sampler": "ar",
            "nucleus_p": 0.9,
            "precision": "fp64",
            "model": "gpt2-ar",
        },
    }
    resp = client.post("/api/stream", json=payload)
    assert resp.status_code == 200
    events = _sse_events(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "init"
    assert names[-1] == "done"
    assert "error" not in names
    init_data = events[0][1]
    left_fixed = init_data["fixed_positions"]
    right_fixed = init_data["right_fixed_positions"]
    assert len(left_fixed) == len(right_fixed) + 2
    assert right_fixed == left_fixed[: len(right_fixed)]
    assert max(right_fixed) < 24 - 2
    assert init_data["meta"]["right"]["ar_suffix_ignored"] is True
    assert init_data["meta"]["ar_suffix_ignored"] is True
    assert init_data["meta"]["left"].get("ar_suffix_ignored") is not True
    step_events = [data for name, data in events if name == "step"]
    assert len(step_events) == 32
    assert step_events[-1]["panes"]["right"]["masked"] == 0
    assert step_events[-1]["panes"]["left"]["masked"] == 0
    for step in step_events:
        for side in ("left", "right"):
            pane = step["panes"][side]
            for value in pane["confs"]:
                assert math.isfinite(value)
                assert 0.0 <= value <= 1.0
    done_data = events[-1][1]
    assert done_data["cancelled"] is False
    assert done_data["final"]["right"]["remasks"] == 0
    assert done_data["final"]["left"]["nfe"] > 0
    assert done_data["final"]["right"]["nfe"] > 0
    assert not mgr.run_lock.locked()


def test_api_stream_ar_validation_errors(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    mgr = app.state.mgr
    _install_cpu_ar_toy(monkeypatch, mgr, length=24, steps=32)
    client = TestClient(app)

    diff_payload = {
        "mode": "single",
        "model": "ts_cont",
        "length": 24,
        "steps": 32,
        "seed": 1,
        "left": {"sampler": "ar", "nucleus_p": 0.9, "precision": "fp64"},
    }
    r_diff = client.post("/api/stream", json=diff_payload)
    assert r_diff.status_code == 400
    assert "text/event-stream" not in r_diff.headers.get("content-type", "")

    ar_payload = {
        "mode": "single",
        "model": "gpt2-ar",
        "length": 24,
        "steps": 32,
        "seed": 1,
        "left": {"sampler": "bogus", "nucleus_p": 0.9, "precision": "fp64"},
    }
    r_ar = client.post("/api/stream", json=ar_payload)
    assert r_ar.status_code == 400
    assert "text/event-stream" not in r_ar.headers.get("content-type", "")

    bad_nucleus = {
        **ar_payload,
        "left": {"sampler": "ar", "nucleus_p": 1.5, "precision": "fp64"},
    }
    assert client.post("/api/stream", json=bad_nucleus).status_code == 400

    clean, cfg = demo._validate_pane({"sampler": "mdlm"}, "left", 32, 24, paradigm="ar")
    assert clean["sampler"] == "ar"
    assert clean["paradigm"] == "ar"
    assert cfg.sampler == "ar"
    clean_d, cfg_d = demo._validate_pane({"sampler": "mdlm"}, "left", 32, 24)
    assert clean_d["paradigm"] == "diffusion"
    assert cfg_d.sampler == "mdlm"
    with pytest.raises(Exception):
        demo._validate_pane({"sampler": "ar"}, "left", 32, 24, paradigm="diffusion")


@pytest.mark.parametrize(
    "right_cfg",
    [
        {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
        {"sampler": "remdm-cap", "eta": 0.04, "nucleus_p": 0.9, "precision": "fp64"},
        {
            "sampler": "remdm-loop",
            "eta": 0.02,
            "t_on": 0.55,
            "t_off": 0.05,
            "alpha_on": 0.9,
            "nucleus_p": 0.9,
            "precision": "fp64",
        },
        {"sampler": "fb", "eta": 0.04, "nucleus_p": 0.9, "precision": "fp64"},
        {"sampler": "remdm-conf", "eta": 0.04, "nucleus_p": 0.9, "precision": "fp64"},
        {"sampler": "remdm-rescale", "eta": 0.04, "nucleus_p": 0.9, "precision": "fp64"},
    ],
)
def test_api_stream_compare_all_right_samplers(tmp_path, monkeypatch, right_cfg):
    """Switching the right-side sampler to any supported diffusion style must stream cleanly."""
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    mgr = app.state.mgr
    _install_cpu_ar_toy(monkeypatch, mgr, length=24, steps=32)
    client = TestClient(app)

    payload = {
        "mode": "compare",
        "model": "ts_cont",
        "length": 24,
        "steps": 32,
        "seed": 11,
        "start_text": "Once upon",
        "end_text": "",
        "left": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
        "right": dict(right_cfg),
    }
    resp = client.post("/api/stream", json=payload)
    assert resp.status_code == 200
    events = _sse_events(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "init"
    assert names[-1] == "done"
    assert "error" not in names

    step_events = [data for name, data in events if name == "step"]
    # Samplers with noise-removal (e.g., fb or remdm-conf) may emit step T+1.
    assert len(step_events) in (32, 33)
    assert step_events[-1]["panes"]["left"]["masked"] == 0
    assert step_events[-1]["panes"]["right"]["masked"] == 0
    for step in step_events:
        for side in ("left", "right"):
            pane = step["panes"][side]
            for val in pane["confs"]:
                assert math.isfinite(val)
                assert 0.0 <= val <= 1.0
    done = events[-1][1]
    assert done["cancelled"] is False
    assert math.isfinite(done["final"]["left"]["entropy"])
    assert math.isfinite(done["final"]["right"]["entropy"])
    assert not mgr.run_lock.locked()


def test_api_stream_cancel_during_load_model_and_keepalive(tmp_path, monkeypatch):
    """Slow load_model emits keepalives + loading progress; cancel during load exits cleanly."""
    import time
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    mgr = app.state.mgr
    _, diff_model = _install_cpu_ar_toy(monkeypatch, mgr, length=24, steps=32)
    monkeypatch.setattr(demo, "_SSE_KEEPALIVE_S", 0.03)

    def slow_cancel_load(model_name, device=None):
        time.sleep(0.12)
        mgr.cancel_event.set()
        return diff_model

    monkeypatch.setattr(mgr, "load_model", slow_cancel_load)
    client = TestClient(app)
    payload = {
        "mode": "single",
        "model": "ts_cont",
        "length": 24,
        "steps": 32,
        "seed": 1,
        "left": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
    }
    resp = client.post("/api/stream", json=payload)
    assert resp.status_code == 200
    assert ": keepalive\n\n" in resp.text
    events = _sse_events(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "init"
    assert "progress" in names
    progress_events = [data for name, data in events if name == "progress"]
    assert any(p.get("phase") == "loading" and p.get("model") == "ts_cont" for p in progress_events)
    assert [data for name, data in events if name == "step"] == []
    assert names[-1] == "done"
    assert events[-1][1]["cancelled"] is True
    assert not mgr.run_lock.locked()


def test_api_stream_client_disconnect_releases_lock(tmp_path, monkeypatch):
    """Closing the SSE stream early must cancel the worker and release run_lock."""
    import time
    from fastapi.testclient import TestClient

    ui_dir = _make_ui_fixture(tmp_path / "ui")
    runs_dir = _make_runs_fixture(tmp_path / "runs")
    app = demo.create_app(gpu_mode=False, runs_dir=runs_dir, ui_dir=ui_dir)
    mgr = app.state.mgr
    _install_cpu_ar_toy(monkeypatch, mgr, length=24, steps=32)

    real_iter = demo.iter_sample

    def slow_iter(*args, **kwargs):
        for ev in real_iter(*args, **kwargs):
            time.sleep(0.02)
            yield ev

    monkeypatch.setattr(demo, "iter_sample", slow_iter)
    client = TestClient(app)
    payload = {
        "mode": "single",
        "model": "ts_cont",
        "length": 24,
        "steps": 32,
        "seed": 3,
        "left": {"sampler": "mdlm", "eta": 0.0, "nucleus_p": 0.9, "precision": "fp64"},
    }
    with client.stream("POST", "/api/stream", json=payload) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("event: step"):
                break

    deadline = time.monotonic() + 3.0
    while mgr.run_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not mgr.run_lock.locked()
    assert mgr.cancel_event.is_set()

    # A follow-up request must not hit 409 Conflict.
    monkeypatch.setattr(demo, "iter_sample", real_iter)
    resp2 = client.post("/api/stream", json=payload)
    assert resp2.status_code == 200
    events2 = _sse_events(resp2.text)
    assert events2[-1][0] == "done"
    assert events2[-1][1]["cancelled"] is False
    assert not mgr.run_lock.locked()


def test_prewarm_ar_backend_disables_safetensors_conversion(monkeypatch):
    """_prewarm_ar_backend must disable background safetensors conversion threads safely."""
    import os

    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    demo._prewarm_ar_backend()
    assert os.environ.get("DISABLE_SAFETENSORS_CONVERSION") == "1"




