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

## Benchmark 2: Custom TinyStories `.pt` Checkpoints (36.9M, BPE-8k, `L = 256`, `T = 128`)

All three custom TinyStories checkpoints (`ts_cont`, `ts_disc`, `ts_disc_nocarry` — 36.9M params each, `vocab=8192`, `dim=512`, `n_blocks=8`, `n_heads=8`, `mask_id=1`, `step=45000`, `used_ema=True`) were swept on the same RTX 3060 (`preset=quick`, `T=128`, `n_samples=16`, `batch_size=16`, `seed=0`). Because these checkpoints use a custom 8k BPE vocabulary (`runs/data/tinystories_bpe8k.json`), `tune.py` automatically discovers the tokenizer (or accepts `--tokenizer PATH`), decodes generated IDs back to text, and scores them with `openai-community/gpt2` (`eval_mode="decoded_text"`):

```bash
for ckpt in ts_cont ts_disc ts_disc_nocarry; do
  python tune.py --checkpoint runs/train/${ckpt}/last.pt \
      --tokenizer runs/data/tinystories_bpe8k.json \
      --preset quick --steps 128 --n-samples 16 --batch-size 16 \
      --eval-model openai-community/gpt2 --out runs/tuning/${ckpt}_t128
done
```

### 3-Way Training Objective Summary (Decoded-Text GPT-2 Gen-PPL ↓ / Entropy ↑)

| Config ID | `ts_cont` (Continuous SUBS) | `ts_disc` (Discrete SUBS) | `ts_disc_nocarry` (Discrete D3PM) | Mean NFE |
| --- | ---: | ---: | ---: | ---: |
| `remdm-repredict_p0.9_eta0.02` | **`15.82`** *(4.261)* \* | **`15.86`** *(4.300)* \* | **`16.43`** *(4.309)* \* | `130.3` |
| `mdlm_p0.85` | `16.99` *(4.276)* \* | `16.71` *(4.253)* | `18.11` *(4.305)* | `111.6` |
| `remdm-cap_p0.9_eta0.02` | `17.20` *(4.322)* \* | `17.76` *(4.337)* \* | `18.42` *(4.315)* \* | `124.9` |
| `remdm-conf_p0.9` | `18.47` *(4.286)* | `17.30` *(4.248)* | `18.45` *(4.300)* | `118.4` |
| `mdlm_p0.9` | `18.71` *(4.295)* | `18.34` *(4.298)* | `19.47` *(4.309)* | `111.6` |
| `remdm-loop_p0.9_eta0.02` | `19.25` *(4.297)* | `18.92` *(4.324)* | `19.53` *(4.361)* \* | `126.1` |

*\* denotes Pareto-optimal on `(entropy ↑, GPT-2 Gen-PPL ↓)`. Values shown as `Gen-PPL (Entropy)`.*

### Detailed Per-Checkpoint Breakdown

<details>
<summary>Full metrics for <code>ts_cont</code>, <code>ts_disc</code>, and <code>ts_disc_nocarry</code></summary>

#### `ts_cont` (Continuous-Time SUBS, 45k steps)

| Config ID | Sampler | Entropy ↑ | GPT-2 Gen-PPL ↓ | Median PPL ↓ | Mean NFE ↓ | s / sample | Pareto |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `remdm-repredict_p0.9_eta0.02` | `remdm-repredict` | `4.261` | **`15.82`** | `15.95` | `130.5` | `0.233` | `*` |
| `mdlm_p0.85` | `mdlm` | `4.276` | `16.99` | `15.95` | `111.6` | `0.193` | `*` |
| `remdm-cap_p0.9_eta0.02` | `remdm-cap` | `4.322` | `17.20` | `17.43` | `124.9` | `0.224` | `*` |
| `remdm-conf_p0.9` | `remdm-conf` | `4.286` | `18.47` | `17.62` | `118.6` | `0.223` | |
| `mdlm_p0.9` | `mdlm` | `4.295` | `18.71` | `16.57` | `111.6` | `0.219` | |
| `remdm-loop_p0.9_eta0.02` | `remdm-loop` | `4.297` | `19.25` | `18.53` | `126.1` | `0.221` | |

#### `ts_disc` (Discrete-Time SUBS, 45k steps)

| Config ID | Sampler | Entropy ↑ | GPT-2 Gen-PPL ↓ | Median PPL ↓ | Mean NFE ↓ | s / sample | Pareto |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `remdm-repredict_p0.9_eta0.02` | `remdm-repredict` | `4.300` | **`15.86`** | `15.82` | `130.3` | `0.233` | `*` |
| `mdlm_p0.85` | `mdlm` | `4.253` | `16.71` | `16.42` | `111.6` | `0.193` | |
| `remdm-conf_p0.9` | `remdm-conf` | `4.248` | `17.30` | `16.22` | `118.2` | `0.207` | |
| `remdm-cap_p0.9_eta0.02` | `remdm-cap` | `4.337` | `17.76` | `17.70` | `124.9` | `0.222` | `*` |
| `mdlm_p0.9` | `mdlm` | `4.298` | `18.34` | `17.87` | `111.6` | `0.219` | |
| `remdm-loop_p0.9_eta0.02` | `remdm-loop` | `4.324` | `18.92` | `19.07` | `126.1` | `0.225` | |

#### `ts_disc_nocarry` (Discrete-Time D3PM, No Carry-Over, 45k steps)

| Config ID | Sampler | Entropy ↑ | GPT-2 Gen-PPL ↓ | Median PPL ↓ | Mean NFE ↓ | s / sample | Pareto |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `remdm-repredict_p0.9_eta0.02` | `remdm-repredict` | `4.309` | **`16.43`** | `15.74` | `130.1` | `0.234` | `*` |
| `mdlm_p0.85` | `mdlm` | `4.305` | `18.11` | `17.44` | `111.6` | `0.195` | |
| `remdm-cap_p0.9_eta0.02` | `remdm-cap` | `4.315` | `18.42` | `18.85` | `124.9` | `0.223` | `*` |
| `remdm-conf_p0.9` | `remdm-conf` | `4.300` | `18.45` | `18.29` | `118.4` | `0.210` | |
| `mdlm_p0.9` | `mdlm` | `4.309` | `19.47` | `17.92` | `111.6` | `0.216` | |
| `remdm-loop_p0.9_eta0.02` | `remdm-loop` | `4.361` | `19.53` | `18.26` | `126.1` | `0.228` | `*` |

</details>

### Key Takeaways (TinyStories 3-Way Comparison)

- **`remdm-repredict` wins on every training objective:** Across `ts_cont`, `ts_disc`, and `ts_disc_nocarry`, `remdm-repredict_p0.9_eta0.02` achieves the lowest decoded-text GPT-2 Gen-PPL (`15.82`, `15.86`, and `16.43`) — cutting perplexity by **13.5%–15.6%** relative to `mdlm_p0.9` (`18.71`, `18.34`, `19.47`) while maintaining parity on diversity (`4.26–4.31` nats) and staying on the Pareto frontier for all three checkpoints.
- **SUBS (`ts_cont` / `ts_disc`) outperforms no-carry D3PM (`ts_disc_nocarry`):** Continuous and discrete SUBS tie closely at best Gen-PPL (`15.82` vs `15.86`), while dropping carry-over parameterization degrades baseline `mdlm_p0.9` by `+0.76–1.13` PPL — yet `remdm-repredict` recovers almost the entire gap (`16.43`, beating `ts_cont`'s `mdlm_p0.85` of `16.99`).
- **Decoded-text evaluation unblocks custom vocabularies:** Without `--tokenizer` decoding, custom BPE-8k checkpoints cannot be scored directly by GPT-2 (`vocab=50257`). Re-tokenizing decoded samples via `GPT2Evaluator.score_texts()` makes `tune.py` Pareto selection work out-of-the-box for any custom tokenizer.

## Probe Ablation (`mdlm-owt`, T=128, n=64)

`repredict_every=0` turns the probes off: remasks are then allocated by draft surprisal only (the surprisal of each token when it was placed). RTX 3070, `fp64`, eta = 0.02, per-sequence `gpt2` Gen-PPL.

```bash
python tune.py --checkpoint mdlm-owt --preset custom --samplers mdlm remdm-loop remdm-repredict \
    --etas 0.02 --repredict-everys 0 16 --steps 128 --n-samples 64 --batch-size 8 \
    --out runs/tuning/ablation_every0
```

| Config | Entropy | Gen-PPL | NFE |
|---|---|---|---|
| `mdlm_p0.9` | 5.372 | 45.37 | 127.9 |
| `remdm-loop_p0.9_eta0.02` | 5.416 | 43.88 | 128.0 |
| `remdm-repredict_p0.9_eta0.02_every0` (no probes) | 5.277 | 24.85 | 128.0 |
| `remdm-repredict_p0.9_eta0.02` (every 16) | 5.258 | 24.40 | 132.0 |

- At T=128 the gain over `remdm-loop` comes from allocating the remask budget by draft surprisal. The probes add little (24.85 to 24.40 Gen-PPL for 4 extra NFE).
- Entropy falls by about 0.14 nats against `remdm-loop`, which by itself lowers Gen-PPL. The matched-entropy comparison below controls for this.
- The probes cover a larger share of tokens at T=1024 (longer phase 2), so this result does not yet carry over to T=1024.

Matched entropy at T=128 (same settings, `--samplers mdlm --nucleus-ps 0.8 0.85`):

| Config | Entropy | Gen-PPL |
|---|---|---|
| `mdlm_p0.8` | 5.125 | 23.85 |
| `mdlm_p0.85` | 5.270 | 32.30 |

MDLM interpolated linearly to each repredict row's entropy gives 31.6 Gen-PPL at 5.258 (repredict every 16: 24.40, 23% lower) and 33.2 at 5.277 (no probes: 24.85, 25% lower).

T=1024 (same settings, `--steps 1024`, one `tune.py` run per config because of RTX 3070 CUDA faults; `remdm-loop` succeeded on the second try):

| Config | Entropy | Gen-PPL | NFE |
|---|---|---|---|
| `remdm-loop_p0.9_eta0.02` | 5.253 | 22.63 | 955.5 |
| `remdm-repredict_p0.9_eta0.02_every0` (no probes) | 5.086 | 13.01 | 953.2 |
| `remdm-repredict_p0.9_eta0.02` (every 16) | 5.010 | 12.23 | 986.9 |

At T=1024 repredict lowers entropy by 0.17–0.24 nats against `remdm-loop`, to well below human OWT text (5.438). The probes lower both entropy and Gen-PPL further, so these runs cannot separate their effect from cooling. Temperature sweep at T=1024 (every 16, `--repredict-temps 2`, `4`, `8`, one run each):

| Config | Entropy | Gen-PPL | NFE |
|---|---|---|---|
| `remdm-repredict` temp 1 | 5.010 | 12.23 | 986.9 |
| `remdm-repredict` temp 2 | 5.072 | 13.20 | 987.2 |
| `remdm-repredict` temp 4 | 5.050 | 15.06 | 988.7 |
| `remdm-repredict` temp 8 | 5.176 | 18.42 | 988.3 |

Entropy stays near 5.01–5.07 up to temp 4 and moves toward `remdm-loop` only at temp 8.

`remdm-loop` cooled with a lower nucleus p (`--samplers remdm-loop --nucleus-ps 0.87`, `0.85`, `0.82`, one run each) gives the entropy-matched baseline at T=1024:

| Config | Entropy | Gen-PPL | NFE |
|---|---|---|---|
| `remdm-loop_p0.87_eta0.02` | 5.152 | 18.91 | 955.5 |
| `remdm-loop_p0.85_eta0.02` | 5.045 | 15.44 | 955.5 |
| `remdm-loop_p0.82_eta0.02` | 4.900 | 13.04 | 955.5 |

Cooled `remdm-loop` interpolated linearly to each repredict row's entropy:

| Repredict config | Entropy | Gen-PPL | Cooled loop | Difference |
|---|---|---|---|---|
| no probes, temp 1 | 5.086 | 13.01 | 16.8 | −22% |
| every 16, temp 1 | 5.010 | 12.23 | 14.9 | −18% |
| every 16, temp 2 | 5.072 | 13.20 | 16.3 | −19% |
| every 16, temp 4 | 5.050 | 15.06 | 15.6 | −3% |
| every 16, temp 8 | 5.176 | 18.42 | 19.8 | −7% |

At the default temp 1, repredict beats entropy-matched `remdm-loop` by 18–22% at T=1024, close to its 23–25% gain over entropy-matched MDLM at T=128. The gain shrinks as the temperature spreads the remasks toward uniform. The temp 2 and temp 4 rows have almost the same entropy but differ by 1.9 Gen-PPL, so differences of about 10% are within the n=64 noise. An earlier estimate in this note (about 4% at T=1024, from the cooling slope of MDLM at T=128) was wrong; the direct measurement above replaces it.

`python repredict_budget.py` (2 batches of 8, seed 0) measures the sampler internals at the same settings:

| Quantity | Value |
|---|---|
| Uniform budget sigma * N_elig per phase-2 step | 18.58 remasks |
| Expected remasks after clipping at p = 1 | 17.01 (91.5% of budget) |
| Positions clipped at p = 1 per step | 0.72 |
| Draft vs probe surprisal at 2,949 probed positions | 1.701 vs 1.532 nats; probe higher at 56.5% |
| Masked fraction in phase 2 (steps 64, 96, 121) | loop 0.098, 0.100, 0.098; repredict 0.098, 0.089, 0.088 |

Clipping loses 8.5% of the remask budget, so the masked fraction drifts slightly below the loop schedule. Draft surprisal comes from the top-p-renormalized probability and probe surprisal from the full softmax; the difference is small.

## Tuning Your Own MDLM Checkpoint

`model.load_checkpoint()` and `tune.py` accept any local `.safetensors`, `.pt` / `.pth` (`train.py` wrapper or bare state dict), `.ckpt` (PyTorch Lightning with or without EMA), checkpoint directory, or Hugging Face repo ID:

```bash
# Quick comparison on a custom local checkpoint (auto-detects architecture, EMA, mask_id, max_len, and custom tokenizer)
python tune.py --checkpoint /path/to/your_mdlm.ckpt --tokenizer /path/to/tokenizer.json --preset quick --steps 128 --n-samples 16

# Focused sweep over remdm-repredict hyperparameters
python tune.py --checkpoint /path/to/your_mdlm.pt --preset custom \
    --samplers mdlm remdm-loop remdm-repredict \
    --etas 0.02 0.04 --repredict-everys 8 16 --repredict-temps 0.5 1.0 \
    --steps 128 --n-samples 16 --out runs/tuning/custom_sweep

# Run corruption diagnostic on a custom checkpoint + validation .npy blocks
python diagnose.py --checkpoint /path/to/your_mdlm.pt --data /path/to/valid.npy --blocks 200
```
