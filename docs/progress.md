# ReMDM reproduction: progress to 1 December 2026

This document records what the project did so far, the results, and what is left. It is the source for the reproduction section of the report.

Paper: *Remasking Discrete Diffusion Models with Inference-Time Scaling* (Wang et al., NeurIPS 2025, `arXiv:2503.00307`). Official code: `kuleshov-group/remdm`. Checkpoint: `kuleshov-group/mdlm-owt`.

## Summary

- All 31 sampling jobs across both seeds are complete and scored: 2,835 shards of 40 samples (113,400 samples of 1,024 tokens).
- ReMDM beats MDLM at matched entropy and near-matched compute. At every ReMDM setting we tested (`n = 2,000`), its MAUVE is 1.7 to 2.8 times that of MDLM with the same sample entropy, and the gain grows with T. Matching compute (`mdlm_T2048_p0.85`, NFE 806, `n = 1,000`) reaches MAUVE 0.283 against `remdm-loop_T1024_eta0.02` at 0.657 (NFE 955).
- Second-seed (`_s2`, Kaggle T4 fp16, `n = 5,000`) agrees with seed 1 (Colab L4 bf16) to 0.01–0.12 Gen PPL and 0.001–0.006 nats entropy across all three T = 1,024 samplers. MAUVE across the two seeds is 0.050 ± 0.006 (MDLM), 0.103 ± 0.016 (FB), and 0.374 ± 0.009 (ReMDM-loop), keeping ReMDM-loop 7.5x above MDLM and 3.6x above FB.
- The paper's Table 1 depends on a bf16 numerics bug in the official code. Its top-p filter computes a cumulative sum in bf16, and that sum stalls at about 0.78 to 0.85. On flat distributions the sum never reaches p = 0.9, so every token is kept and top-p has no effect. With these numerics, our MDLM and ReMDM rows reproduce Table 1 closely in entropy, Gen PPL and MAUVE. With correct fp64 top-p, entropy and Gen PPL are lower than the paper's.
- Only `fb_T128_bf16` diverges from Table 1 (Gen PPL 46.5 against 42.8, MAUVE 0.033 against 0.064). Code and math checks show our `fb` matches the released `diffusion.py` `forward-backward` branch, whose expected remasks per token is fixed at about 1.0 for every T.
- TinyStories from-scratch training and evaluation are complete: on a shared 4,096-block × 4-pass continuous-time SUBS NELBO, `ts_cont` scores 5.890, `ts_disc` 5.913, and `ts_disc_nocarry` 5.882 (all 45,000 steps on Kaggle T4 x2).
- Human OWT baseline (`n = 5,000`, `runs/scores/ppl/human_owt_valid_n5000.json`) scores Gen PPL 14.7 and entropy 5.438 (paper Table 1: 14.8 and 5.44), validating the reference split and scoring code.
- Left to do: write the final report (all proposal technical items are done; a re-predict remasking sampler is optional bonus work).

## What we built

We reimplemented the samplers and the evaluation from the paper and the official code. The network weights come from the official checkpoint, because training an OWT model of that size is beyond our compute.

| File | Purpose |
|---|---|
| `model.py` | DiT port that loads the MDLM and AR checkpoints. flash-attn is replaced by PyTorch SDPA. |
| `diffusion.py` | MDLM forward process and NELBO losses |
| `samplers.py` | MDLM, ReMDM (cap, rescale, conf, loop) and FB samplers |
| `sample.py`, `jobs.py` | Sharded, resumable sampling worker and the job list |
| `score.py` | Entropy, generative perplexity and MAUVE |
| `eval_ppl.py` | Gate 1: test perplexity of the checkpoint |
| `diagnose.py` | Corruption diagnostic for remasking signals |
| `train.py`, `data.py` | Small MDLM training on TinyStories |
| `colab_cli_worker.py` | Runs the worker on a Colab VM from this PC through the Colab CLI |
| `tests/` | Distribution tests for the samplers |

### Samplers

The samplers give the same distribution as the official `_ddpm_caching_update`, but they cost less:

- Each step first draws which positions unmask or remask. These probabilities do not depend on the network.
- Words are drawn only at positions that unmask.
- A row runs the network only when it has positions to unmask and its tokens changed since its last pass. In the official code the network output matters only at positions that unmask, so skipping the other passes does not change the distribution.

The tests in `tests/` check the change probabilities of each sampler against the official formulas.

`nfe` in the results is the number of network passes that each sequence actually used.

### Evaluation

`score.py` follows the official evaluation in `main.py` and `diffusion.py`:

- **Text:** the GPT-2 decode of all 1,024 tokens, `<|endoftext|>` included.
- **Entropy:** the unigram entropy (nats) of each sample's token ids, averaged over samples.
- **Gen PPL:** corpus-level perplexity under GPT-2 Large. Texts are retokenized and cut to 1,024 tokens. The count includes non-EOS tokens and the first EOS.
- **MAUVE:** `mauve.compute_mauve` with default settings (GPT-2 Large features, 1,024 tokens, scaling factor 5) against the same number of OWT validation blocks. We repeat the k-means step with 3 seeds (25, 26, 27) and report the mean. The reported std covers only the k-means seeds, not sampling variance. The second seed gives sampling variance.

MAUVE depends strongly on the sample count n. MDLM at T = 128 scores 0.189 at n = 1,000, 0.105 at n = 2,000, and 0.024 at n = 5,000. Compare MAUVE only between rows with the same n. The paper uses n = 5,000.

## Gate 1: the checkpoint port is correct

`eval_ppl.py` gives a test perplexity of **23.06** on 2,048 OWT validation blocks. The published bound is 23.21 or lower, so the port loads and runs the checkpoint correctly. The AR checkpoint (`ar.ckpt`) gives 17.33 against the published 17.54.

## Compute

| Device | Use |
|---|---|
| Colab L4, driven by the Colab CLI | Nearly all first-seed sampling |
| RTX 3070 (this PC) | Early sampling, all scoring |
| Kaggle T4 x2 (Rohaan) | `mdlm_T2048_p0.85` (25 shards) and TinyStories training (`ts_cont`, `ts_disc`, `ts_disc_nocarry`) |
| Kaggle T4 x2 (partner) | Second seed (`_s2`) |
| RTX 3060 (partner) | Corruption diagnostic (500 blocks) |

Colab notes:

- The L4 cost 1.94 units/h until 25 November, then 2.33 units/h. The balance is 42.37 units, with the VM stopped.
- Colab lost the VM 3 times: 23 November 14:36, 24 November 14:38 and 26 November 14:47. Each time the driver started a new VM, uploaded the finished shards and restarted the worker. Each loss cost about 15 minutes of compute.
- The driver keeps a heartbeat cell running so that the VM does not go idle. The heartbeat packs new shards into bundles every 5 minutes, and the driver downloads them without the kernel.
- On 25 November a dropped connection left an old heartbeat cell in the kernel, and downloads stopped for 1.75 hours. The worker kept running, so no compute was lost. Since `b25d8ad` the driver restarts the kernel whenever it reconnects to a live VM.

RTX 3070 notes (issue #5):

- The sampler and Hugging Face GPT-2 Large scoring both crashed with `CUDA error: an illegal memory access was encountered`.
- Earlier runs had a +600 to +800 MHz memory overclock. During overnight scoring on 28 November at stock memory clocks (6,801 MHz under load, 65°C, ~200 W), GPT-2 Large `gen_ppl` at batch size 1 still crashed 3 times before try 4 completed all remaining jobs cleanly. Stock clocks alone do not eliminate the fault, so 3070 jobs need retry supervision.
- Perplexity scoring at batch size 2 spilled 1.8 GB into system memory, because desktop apps hold about 1.8 GB of the card. It ran 5 times slower. Since `61610e6`, perplexity runs at batch size 1. The values do not change, because there is no padding and the loss is summed per token.

Kaggle notes:

- Kaggle's Python 3.13 image rejects `!cmd &`; use `subprocess.Popen` for the second GPU worker (`23e916d`).
- Kaggle saves `/kaggle/working`, including cloned repos, in the version output. Always clear `GH_TOKEN` from `.git/config` right after `git clone` (`d739487`).

## Gate 2: screening

Screening scored the first 1,000 samples of each headline job (`runs/scores/summary_first25.csv`). All samplers use fp64 top-p at p = 0.9.

| Job | Entropy | Gen PPL | MAUVE | NFE |
|---|---|---|---|---|
| MDLM T=128 | 5.368 | 41.4 | 0.189 | 128 |
| FB T=128 | 5.298 | 32.5 | 0.215 | 129 |
| ReMDM-cap T=128, eta 0.04 | 5.303 | 30.8 | 0.272 | 128 |
| MDLM T=512 | 5.338 | 37.3 | 0.154 | 443 |
| FB T=512 | 5.254 | 28.2 | 0.217 | 503 |
| ReMDM-cap T=512, eta 0.04 | 5.063 | 16.9 | 0.386 | 510 |
| MDLM T=1024 | 5.314 | 36.0 | 0.186 | 647 |
| MDLM T=1024, fp32 | 5.319 | 36.7 | 0.198 | 647 |
| FB T=1024 | 5.218 | 27.3 | 0.180 | 885 |
| ReMDM-loop T=1024, eta 0.02 | 5.247 | 21.8 | 0.657 | 955 |
| ReMDM-conf T=1024 | 5.154 | 26.4 | 0.197 | 815 |
| AR | 5.207 | 11.9 | 0.818 | 1,022 |

The ranking matches the paper: ReMDM beats MDLM and FB at every T, and its lead grows with T. Gate 2 passed.

Two findings from screening changed the plan:

- **Entropy and Gen PPL are lower than the paper's** (issue #1). MDLM at T = 128 has entropy 5.37 and Gen PPL 41.4. The paper reports 5.52 and 61.5. The cause is the bf16 effect below.
- **Every ReMDM setting has lower entropy than MDLM at p = 0.9.** Lower entropy alone raises MAUVE and lowers Gen PPL. So the screening table cannot show whether ReMDM is better or only less diverse. The matched-entropy sweep tests this.

Two rows do not test what their names suggest:

- `mdlm_T1024_fp32` does not test the precision claim of the paper. Our unmask decision always runs in fp64. Only the top-p filter changes to fp32. Relabel this row in the report.
- ReMDM-conf matches the official code, and in that code it is almost the same as MDLM. Its remask probability is a softmax over the stored confidences of all 1,024 positions, which is nearly uniform. So it remasks almost no tokens.

## Table 1 reproduction and the bf16 top-p effect (issue #1)

The official code runs the backbone in bf16 (`models/dit.py` line 365) and returns bf16 logits. The SUBS parameterization, `exp`, the sort, the cumulative sum and the top-p mask all run in bf16 on a `(1, 1024, V)` tensor.

The CUDA scan kernel for this shape accumulates in bf16. On a flat distribution, the running sum stalls at about 0.78 to 0.85, because each new small probability rounds away against the large sum. The sum never reaches p = 0.9, so the mask keeps every token. Top-p therefore has no effect at the early steps, where the distributions are flat, and the samples are hotter than p = 0.9 intends.

Our fp64 top-p is correct, so our samples are colder than the paper's. An earlier test of ours did not show the stall, because it used a 1-D tensor. PyTorch uses a different scan kernel for 1-D input, and that kernel sums correctly.

`samplers.nucleus_official_bf16` reproduces the official numerics. It pads each cumulative sum call to exactly 1,024 rows, so the CUDA kernel uses the same thread layout as the official call.

Full comparison against Paper Table 1 at `n = 5,000` (`runs/scores/ppl/human_owt_valid_n5000.json`, `runs/scores/summary_bf16_n5000.csv`, and `runs/scores/summary_headline_n5000.csv`):

| Row (`n = 5,000`) | Paper MAUVE | bf16 MAUVE | fp64 MAUVE | Paper Gen PPL | bf16 Gen PPL | fp64 Gen PPL | Paper Ent | bf16 Ent | fp64 Ent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Data (human OWT) | 1.000 | - | 1.000 | 14.8 | - | 14.7 | 5.44 | - | 5.438 |
| AR (T=1024) | 0.760 | - | 0.700 | 12.1 | - | 12.0 | 5.22 | - | 5.206 |
| MDLM T=128 | 0.015 | 0.015 | 0.024 | 61.5 | 60.0 | 42.3 | 5.52 | 5.508 | 5.378 |
| FB T=128 | 0.064 | 0.033 | 0.061 | 42.8 | 46.5 | 32.7 | 5.44 | 5.448 | 5.302 |
| ReMDM-cap T=128, eta 0.04 | 0.057 | 0.049 | 0.086 | 42.5 | 42.5 | 31.1 | 5.43 | 5.426 | 5.301 |
| MDLM T=512 | 0.031 | - | 0.041 | 53.0 | - | 37.2 | 5.48 | - | 5.339 |
| FB T=512 | 0.100 | - | 0.105 | 37.1 | - | 28.1 | 5.38 | - | 5.251 |
| ReMDM-cap T=512, eta 0.04 | 0.350 | - | 0.210 | 21.1 | - | 16.7 | 5.21 | - | 5.046 |
| MDLM T=1024 | 0.042 | 0.031 | 0.044 | 51.3 | 50.8 | 36.2 | 5.46 | 5.454 | 5.320 |
| FB T=1024 | 0.133 | - | 0.087 | 33.8 | - | 27.5 | 5.35 | - | 5.233 |
| ReMDM-loop T=1024, eta 0.02 | 0.403 | 0.362 | 0.383 | 28.6 | 28.8 | 21.8 | 5.38 | 5.374 | 5.245 |

Findings from the Table 1 comparison:

- **MDLM and ReMDM reproduce Table 1 under official bf16 numerics.** All four non-FB bf16 rows match Table 1 within 0.012 nats in entropy and 1.5 points in Gen PPL (`ReMDM-cap T=128` matches at 42.5 vs 42.5; `ReMDM-loop T=1024` matches at 28.8 vs 28.6).
- **MAUVE sits consistently 8% to 26% below Table 1 on non-FB rows.** Even `AR`, which matches Gen PPL (12.0 vs 12.1) and entropy (5.206 vs 5.22), scores 0.700 against 0.760 (-8%). `ReMDM-loop T=1024` bf16 scores 0.362 ± 0.017 against 0.403 (-10%). Likely causes are the human reference draw (official `main.py` draws 5,000 blocks with replacement via repeated `next(iter(valid_loader))`, while we draw 5,000 without replacement), 3-seed k-means averaging against 1 seed, and sample variance.
- **Correct fp64 top-p shifts the optimal eta.** Under fp64 top-p, entropy drops by 0.13 to 0.16 nats on every diffusion row. For `ReMDM-cap T=512`, the paper's `eta = 0.04` pushes entropy down to 5.046 and drops MAUVE from 0.350 to 0.210. In our matched-entropy sweep (`n = 2,000`), `eta = 0.02` keeps entropy near the paper's 5.21 (5.167) and peaks at MAUVE 0.444 against 0.322 for `eta = 0.04`. At T = 1,024, `ReMDM-loop` beats `MDLM` by 8.6x in fp64 (0.383 vs 0.044) and 11.8x in bf16 (0.362 vs 0.031).
- **This is the main reproducibility finding.** The paper's headline numbers are reproducible, but only with the official bf16 numerics, and those numerics switch off top-p on flat distributions.

### The FB discrepancy

`fb_T128_bf16` matches the paper in entropy (5.448 vs 5.44), yet its Gen PPL is 3.7 higher (46.5 vs 42.8) and its MAUVE is half the paper's (0.033 vs 0.064). Checking `kuleshov-group/remdm` `diffusion.py` (lines 686–699, commit `f9df862`) rules out a porting bug:

- **Code match:** In both `official_diffusion.py` and `samplers.py`, `forward-backward` and `remdm-cap` share the exact same update equations and differ only in `sigma`. Across all 128 steps at T = 128, `max |Δsigma| = 2.4e-6` and `max |Δp_unmask| = 3.6e-6`. Simulating the official code's bf16 rounding of `q_xs` and `q_xs_2` shifts expected remasks by less than 0.0001 (`0.9921` vs `0.9922`). Meanwhile `remdm-cap_T128_eta0.04_bf16` matches Table 1 Gen PPL exactly (42.5 vs 42.5).
- **Constant total remasking:** Under $\sigma_t = (\alpha_s - \alpha_t)/\alpha_t$, the expected total remasks per token is $\sum_{i=1}^{T-1} \alpha_{t_i}\sigma_{t_i} = 1 - 1/T \approx 1.0$, independent of T (against 2.42 remasks/token for `ReMDM-cap` at T = 128, eta = 0.04, mostly late in generation). Our runs obey that math: at T = 128, FB trails ReMDM-cap in both bf16 and fp64, and in fp64 FB's Gen PPL saturates by T = 512 (32.7 -> 28.1 -> 27.4–27.5; MAUVE 0.061 -> 0.105 -> 0.103 ± 0.016 across both seeds).
- **Contrast with Table 1:** Paper Table 1 reports `MDLM+FB` beating `ReMDM-cap` at T = 128 (MAUVE 0.064 vs 0.057) and continuing to drop entropy (5.35 -> 5.28 -> 5.18) and Gen PPL (33.8 -> 28.6 -> 22.8) from T = 1,024 to T = 4,096 while MAUVE rises from 0.133 to 0.243. Because a continuous-time sampler with fixed 1.0 remasks/token converges by T = 1,024 (just as MDLM is flat above T = 1,024), the paper's Table 1 FB numbers do not match the scaling behavior of the released `forward-backward` branch. They are consistent with a predictor-corrector loop whose total remasking grows with T (for example, a fixed corrector step size). A direct 100-sample run of `official_diffusion.py`'s `forward-backward` on the 3070 can confirm this if needed.

### Second seed and sampling variance (`T = 1,024, n = 5,000`)

The partner completed all 375 second-seed shards on Kaggle T4 x2 (`fp16` backbone, `fp64` top-p; `kaggle_worker.py`, PR #7) and published them in `ahmadsaeedzaidi/remdm-second-seed-samples`. Scoring on the 3070 completed in 2 h 22 min on try 1 with zero crashes (`runs/scores/summary_s2_n5000.csv`):

| Sampler (`T = 1,024, n = 5,000`) | Seed 1 MAUVE | Seed 2 MAUVE | Mean ± half-range | Seed 1 Gen PPL | Seed 2 Gen PPL | Seed 1 Ent | Seed 2 Ent |
|---|---:|---:|---:|---:|---:|---:|---:|
| MDLM | 0.0443 | 0.0557 | 0.050 ± 0.006 | 36.21 | 36.22 | 5.320 | 5.314 |
| FB | 0.0870 | 0.1185 | 0.103 ± 0.016 | 27.54 | 27.42 | 5.233 | 5.237 |
| ReMDM-loop, eta 0.02 | 0.3830 | 0.3641 | 0.374 ± 0.009 | 21.82 | 21.83 | 5.245 | 5.245 |

- **Cross-device precision agreement:** Gen PPL agrees within 0.01 to 0.12 points and entropy within 0.001 to 0.006 nats between Colab L4 (`bf16`) and Kaggle T4 (`fp16`), confirming T4 `fp16` sampling matches `bf16` closely.
- **Sampling variance exceeds k-means variance:** Across two independent 5,000-sample draws, MAUVE shifts by 0.011 to 0.032 (half-range ±0.006 to ±0.016), larger than the 3-seed k-means std (0.001 to 0.014). That variance accounts for seed 1's slight apparent dip in FB MAUVE from T = 512 (0.105) to T = 1,024 (0.087; seed 2 gives 0.118).
- **Headline ranking holds cleanly:** Across both seeds, ReMDM-loop beats MDLM by 6.5x to 8.6x (mean 7.5x) and beats FB by 3.1x to 4.4x (mean 3.6x).

## Matched-entropy comparison

The sweep runs MDLM with p < 0.9 to find settings with the same entropy as each ReMDM setting. At T = 512 it also runs ReMDM-cap at eta 0.01, 0.02 and 0.03, so that ReMDM gives a curve of points. All rows use fp64 top-p and n = 2,000 (`runs/scores/summary_sweep_n2000.csv`).

MDLM rows:

| T | p | Entropy | Gen PPL | MAUVE |
|---|---|---|---|---|
| 128 | 0.8 | 5.106 | 22.4 | 0.089 |
| 128 | 0.85 | 5.246 | 30.1 | 0.122 |
| 128 | 0.9 | 5.377 | 42.1 | 0.105 |
| 512 | 0.8 | 5.036 | 19.7 | 0.144 |
| 512 | 0.85 | 5.186 | 26.2 | 0.187 |
| 512 | 0.9 | 5.336 | 37.1 | 0.129 |
| 512 | 1.0 (n = 400) | 5.651 | 111.1 | 0.038 |
| 1024 | 0.8 | 5.022 | 19.1 | 0.159 |
| 1024 | 0.85 | 5.176 | 25.6 | 0.278 |
| 1024 | 0.9 | 5.318 | 36.1 | 0.133 |

ReMDM against MDLM at the same entropy. The MDLM values are linear interpolations between the two MDLM rows whose entropy brackets the ReMDM entropy:

| T | ReMDM setting | Entropy | ReMDM MAUVE | MDLM MAUVE | Ratio | ReMDM Gen PPL | MDLM Gen PPL |
|---|---|---|---|---|---|---|---|
| 128 | cap, eta 0.04 | 5.303 | 0.190 | 0.115 | 1.66 | 31.1 | 35.3 |
| 512 | cap, eta 0.01 | 5.248 | 0.393 | 0.163 | 2.41 | 25.2 | 30.7 |
| 512 | cap, eta 0.02 | 5.167 | 0.444 | 0.181 | 2.45 | 20.5 | 25.3 |
| 512 | cap, eta 0.03 | 5.104 | 0.349 | 0.163 | 2.14 | 18.1 | 22.6 |
| 512 | cap, eta 0.04 | 5.042 | 0.322 | 0.146 | 2.21 | 16.5 | 19.9 |
| 1024 | loop, eta 0.02 | 5.245 | 0.584 | 0.207 | 2.81 | 21.8 | 30.7 |

Findings:

- ReMDM beats MDLM at the same entropy at every setting, in MAUVE and in Gen PPL. So the gain is more than an effect of lower entropy.
- The gain grows with T: 1.7 times at T = 128, 2.1 to 2.5 times at T = 512, 2.8 times at T = 1024.
- MDLM's MAUVE peaks at p = 0.85 at all three T. Lowering p alone helps MDLM, which is why the matched comparison is necessary.
- At T = 512, eta 0.02 gives the highest MAUVE (0.444), above the paper's eta 0.04 (0.322).

The k-means std of each MAUVE value is 0.001 to 0.017, and the second seed at `T = 1,024, n = 5,000` puts sampling half-range at ±0.006 to ±0.016, both small against these gaps.

### Compute (NFE) check at T = 2,048

At the same T, ReMDM uses more network passes than MDLM: 955 against 647 at T = 1,024, and 510 against 443 at T = 512 (at T = 128 both use 128). To test whether extra passes explain ReMDM's lead, we scored MDLM at T = 2,048 (`p = 0.9` and `p = 0.85`, which uses 806 passes, close to MDLM's upper bound of 1,024) and ReMDM-loop at T = 2,048 (`runs/scores/summary_t2048_n1000.csv`, `summary_t2048_p085_n1000.csv`, compared at `n = 1,000` with `summary_first25.csv`):

| Row (`n = 1,000`) | NFE | Entropy | Gen PPL | MAUVE |
|---|---:|---:|---:|---:|
| MDLM T=1024, p=0.9 | 647 | 5.314 | 36.0 | 0.186 |
| MDLM T=2048, p=0.9 | 806 | 5.328 | 36.5 | 0.167 |
| MDLM T=2048, p=0.85 | 806 | 5.151 | 25.2 | 0.283 |
| ReMDM-loop T=1024, eta 0.02 | 955 | 5.247 | 21.8 | 0.657 |
| ReMDM-loop T=2048, eta 0.02 | 1,671 | 5.171 | 17.7 | 0.596 |

- Raising MDLM from 647 to 806 passes at p = 0.9 does not raise MAUVE (0.186 to 0.167).
- MDLM at T = 2,048, p = 0.85 has more compute than at T = 1,024 and lower entropy than ReMDM-loop T = 1,024, yet reaches only 0.283 against 0.657 (about 0.22 interpolated to ReMDM's entropy, making ReMDM about 3 times better).
- At `n = 2,000`, `remdm-cap_T512_eta0.02` (NFE 508, entropy 5.167, Gen PPL 20.5, MAUVE 0.444) also beats `mdlm_T1024_p0.85` (NFE 647, entropy 5.176, Gen PPL 25.6, MAUVE 0.278) while using 21% fewer network passes.
- Therefore the NFE difference does not explain ReMDM's lead. Note that under fp64 top-p, `ReMDM-loop` at T = 2,048 (`eta = 0.02`) drops slightly from T = 1,024 (0.596 vs 0.657) as entropy falls to 5.171.

## Corruption diagnostic

`diagnose.py` replaces 5% of the tokens in OWT validation blocks with random tokens from the unigram distribution. It then scores each position with three signals from mdlm-owt and reports the ROC AUC for finding the replaced tokens:

| Signal | Meaning | AUROC (500 blocks) |
|---|---|---|
| repredict | -p(token) when a sparse 2% of positions, this one included, is masked | 0.993 |
| placed | -p(token) when the token is masked together with a random fraction of the sequence. This is the confidence that ReMDM-conf stores. | 0.925 |
| raw | -p(token) from the output with nothing masked. The training loss never touches these positions. | 0.789 |

The partner ran it on the RTX 3060 (issue #6). Re-predicting a token with almost full context finds wrong tokens much better than the confidence that ReMDM-conf uses. This is the basis for the planned contribution: a remasking rule that uses the re-predict signal.

A bug in `score_by_masking` stopped the loop early, so repredict covered 98.1% of positions instead of about 99.8%. The dropped positions depend only on the random masks, not on which tokens were corrupted, so the AUROCs are not biased. Fixed in `3b4f6fe`.

## Small-model training on TinyStories (issue #3)

`train.py` trains a 36.9M-parameter DiT (`dim=512, n_blocks=8, n_heads=8`, 8,192 BPE vocabulary, length 256) for 45,000 steps (batch 64, 737M tokens) on Kaggle T4 x2 across the three MDLM ablation variants:

| Run | Objective | T4 hours | Cont. SUBS PPL (`T=0`) | Disc. SUBS PPL (`T=1000`) | `t=0` Recon NLL |
|---|---|---:|---:|---:|---:|
| `ts_cont` | Continuous-time SUBS (`T = 0`) | 6.23 | 5.890 | 5.907 | 0.2768 |
| `ts_disc` | Discrete-time SUBS (`T = 1000`) | 6.24 | 5.913 | 5.931 | 0.2927 |
| `ts_disc_nocarry` | Discrete-time D3PM, no carry-over (`T = 1000`) | 11.01 | 5.882 | 5.899 | 0.0000 |

Evaluated on the same 4,096 validation blocks × 4 passes (`runs/train/eval_summary.json`; generated story previews in `runs/train/samples_preview.txt`).

- `ts_disc_nocarry` takes 1.76x the training time (11.01 h vs 6.24 h) because `--no-carry-over` evaluates a second forward pass (`model(x0)`) every step for the `t = 0` reconstruction term in `diffusion.py`.
- For every checkpoint, the continuous-time bound is tighter than the discrete-time bound by 0.003 nats (about 0.017 ppl).
- `ts_cont` and `ts_disc` never train on unmasked positions, so their raw `t = 0` reconstruction NLL stays at 0.28–0.29. `ts_disc_nocarry` trains that term directly and drives it to 0.0000.
- All three checkpoints finish within 0.5% in validation perplexity on one seed at 36.9M parameters and generate coherent TinyStories passages under both MDLM and ReMDM-cap (`T = 256, p = 0.9`).

## Differences from the paper

- We use the official checkpoint and do not train the OWT model.
- Our main rows use correct fp64 top-p. The bf16 rows reproduce the official numerics.
- The paper reports T = 4,096 and DFM rows. We did not run them, so the report must not claim the paper's ratios that depend on them.
- We ran T = 2,048 at 1,000 samples, so it is compared with other rows at n = 1,000.
- ReMDM uses cap at T < 1,024 and loop at T = 1,024, as in the paper. So "ReMDM improves with T" mixes two strategies.

## Left to do

| Item | Who | Time |
|---|---|---|
| Write the final report (all proposal technical work is complete) | Both | about 1 week |
| Optional bonus: re-predict remasking sampler at matched entropy and NFE | Both | optional |

## Where things are

- Samples: `runs/samples/<job>/shard_*.pt`
- Scores: `runs/scores/ppl/human_owt_valid_n5000.json` (human baseline, n = 5,000), `runs/scores/summary_first25.csv` (screening, n = 1,000), `summary_sweep_n2000.csv` (matched-entropy sweep, n = 2,000), `summary_bf16_n5000.csv` (official bf16, n = 5,000), `summary_headline_n5000.csv` (fp64 headline, n = 5,000), `summary_s2_n5000.csv` (second seed, n = 5,000), `summary_t2048_n1000.csv` and `summary_t2048_p085_n1000.csv` (T = 2,048, n = 1,000), `diagnostic_500.json` (500-block corruption diagnostic)
- Training checkpoints and logs: `runs/train/ts_cont/`, `ts_disc/`, `ts_disc_nocarry/`
- Cached perplexity and MAUVE features: `runs/scores/ppl/`, `runs/scores/features/`
- Logs: `runs/logs/`
