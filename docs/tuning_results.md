# Inference-Time Sampler Tuning & `remdm-repredict` Benchmarks

This note documents the unified MDLM checkpoint loader (`model.py`), the re-prediction remasking sampler (`remdm-repredict` in `samplers.py`), and the automated inference-time tuning harness (`tune.py`) added for [Issue #8](https://github.com/J0hnBloodborne/remdm-repro/issues/8).

## Motivation

The corruption diagnostic in `diagnose.py` (see also `docs/progress.md`) shows why `remdm-conf` leaves quality on the table:

| Detection Signal | 64-Block OWT AUROC | Coverage | Mechanism |
| --- | ---: | ---: | --- |
| `raw` (`-p(tok)` unmasked) | `0.788` | `100.0%` | Untrained on unmasked positions under SUBS |
| `placed` (`remdm-conf` stale conf) | `0.928` | `99.97%` | Stored at unmask time under partial context |
| `repredict` (sparse 2% probe) | **`0.992`** | `72.8%` *(64 passes)* | Near-full bidirectional context re-evaluation |

`remdm-repredict` puts that `0.992` signal to work directly inside the `remdm-loop` schedule: during phase 2 (`t_off < t <= t_on`), every `repredict_every` phase-2 steps it masks a random `repredict_frac` probe of unmasked non-fixed tokens, refreshes their surprisal `-log p(token | near-full context)` in one batched forward pass (clamped to `[0, 14.0]` to stay on the same scale as draft surprisal), and distributes each step's remask probability proportionally to `softmax(surprisal / repredict_temp)`.

## Benchmark 1: `kuleshov-group/mdlm-owt` (`T = 128`, `L = 1024`)

Measured on a single local NVIDIA RTX 3060 (12 GB), `precision=fp64`, `seed=0`, `n_samples=8`, `batch_size=4`, evaluated offline with `openai-community/gpt2` per-sequence generative perplexity (`eval_model=gpt2`, bf16 autocast; distinct from `score.py`'s corpus-level fp32 `gpt2-large` table, used here for fast self-contained ranking):

```bash
python tune.py --checkpoint mdlm-owt --preset owt-compare \
    --steps 128 --n-samples 8 --batch-size 4 \
    --eval-model gpt2 --run-diagnostic --diag-blocks 64 \
    --out runs/tuning/owt_t128
```

| Config ID | Sampler | Entropy (nats) ↑ | GPT-2 Gen-PPL ↓ | Median PPL ↓ | Mean NFE ↓ | s / sample | Pareto |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `remdm-repredict_p0.9_eta0.04` | `remdm-repredict` | `5.217` | **`22.61`** | `23.70` | `132.0` | `2.89` | `*` |
| `remdm-repredict_p0.9_eta0.02` | `remdm-repredict` | **`5.321`** | **`25.40`** | `24.92` | `132.1` | `2.75` | `*` |
| `remdm-repredict_p0.9_eta0.02_every8_temp0.5` | `remdm-repredict` | `5.317` | `27.02` | `26.78` | `136.0` | `2.76` | |
| `remdm-cap_p0.9_eta0.02` | `remdm-cap` | `5.226` | `28.64` | `28.11` | `128.0` | `2.70` | |
| `mdlm_p0.85` | `mdlm` | `5.261` | `30.66` | `32.27` | `128.0` | `2.56` | |
| `remdm-cap_p0.9_eta0.04` | `remdm-cap` | `5.317` | `33.49` | `33.57` | `128.0` | `2.90` | |
| `remdm-conf_p0.9` | `remdm-conf` | `5.332` | `36.48` | `36.03` | `128.0` | `2.53` | `*` |
| `remdm-loop_p0.9_eta0.04` | `remdm-loop` | `5.436` | `39.46` | `37.08` | `128.0` | `2.88` | `*` |
| `mdlm_p0.9` | `mdlm` | `5.339` | `41.15` | `43.47` | `128.0` | `2.59` | |
| `remdm-loop_p0.9_eta0.02` | `remdm-loop` | `5.494` | `48.44` | `51.00` | `128.0` | `2.61` | `*` |

### Key Takeaways

- **Strong Pareto gains at +3.1% NFE overhead:** `remdm-repredict` (`eta=0.02`, `every=16`, `frac=0.05`, `temp=1.0`) reaches **25.40 Gen-PPL at 5.321 entropy** (`132.1` NFE) — strictly dominating `mdlm_p0.85` (`30.66 / 5.261`), `remdm-cap_eta0.02` (`28.64 / 5.226`), and `remdm-cap_eta0.04` (`33.49 / 5.317`) on **both** lower perplexity and higher entropy.
- **Lowest perplexity overall:** Increasing `eta` to `0.04` pushes GPT-2 Gen-PPL down to **22.61** (`5.217` entropy, `132.0` NFE) — a **26.3% reduction** vs `mdlm_p0.85` (`30.66`) at similar diversity.
- **Moderate refresh cadence (`every=16, temp=1.0`) beats aggressive probing (`every=8, temp=0.5`):** Doubling the probe rate and sharpening temperature added +4 NFEs (`136.0` vs `132.1`) without beating `every=16, temp=1.0`, confirming that sparse periodic refreshes are sufficient.

## Benchmark 2: Custom `.pt` Checkpoint (`ts_cont`, 36.9M, BPE-8k, `L = 256`)

Demonstrates automatic format/architecture/EMA/vocab inference (`vocab=8192`, `dim=512`, `n_blocks=8`, `n_heads=8`, `mask_id=1`, `used_ema=True`) and automatic GPT-2 Gen-PPL skipping for non-50258 vocabularies:

```bash
python tune.py --checkpoint runs/train/ts_cont/last.pt --preset quick \
    --steps 128 --n-samples 16 --batch-size 16 --eval-model none \
    --out runs/tuning/ts_cont_t128
```

| Config ID | Sampler | Entropy (nats) ↑ | Mean NFE ↓ | s / sample | Pareto (NFE) |
| --- | --- | ---: | ---: | ---: | :---: |
| `mdlm_p0.9` | `mdlm` | `4.295` | `111.6` | `0.257` | `*` |
| `mdlm_p0.85` | `mdlm` | `4.276` | `111.6` | `0.195` | |
| `remdm-conf_p0.9` | `remdm-conf` | `4.286` | `118.6` | `0.214` | |
| `remdm-cap_p0.9_eta0.02` | `remdm-cap` | `4.322` | `124.9` | `0.223` | `*` |
| `remdm-loop_p0.9_eta0.02` | `remdm-loop` | `4.297` | `126.1` | `0.223` | |
| `remdm-repredict_p0.9_eta0.02` | `remdm-repredict` | `4.261` | `130.5` | `0.242` | |

## Tuning Your Own MDLM Checkpoint

`model.load_checkpoint()` and `tune.py` accept any local `.safetensors`, `.pt` / `.pth` (`train.py` wrapper or bare state dict), `.ckpt` (PyTorch Lightning with or without EMA), checkpoint directory, or Hugging Face repo ID:

```bash
# Quick comparison on a custom local checkpoint (auto-detects architecture, EMA, mask_id, max_len)
python tune.py --checkpoint /path/to/your_mdlm.ckpt --preset quick --steps 128 --n-samples 16

# Focused sweep over remdm-repredict hyperparameters
python tune.py --checkpoint /path/to/your_mdlm.pt --preset custom \
    --samplers mdlm remdm-loop remdm-repredict \
    --etas 0.02 0.04 --repredict-everys 8 16 --repredict-temps 0.5 1.0 \
    --steps 128 --n-samples 16 --out runs/tuning/custom_sweep

# Run corruption diagnostic on a custom checkpoint + validation .npy blocks
python diagnose.py --checkpoint /path/to/your_mdlm.pt --data /path/to/valid.npy --blocks 200
```
