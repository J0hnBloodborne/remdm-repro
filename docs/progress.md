# ReMDM reproduction: progress to 27 November 2026

This document records what the project has done so far, the results, and what is left. It is the source for the reproduction section of the report.

Paper: *Remasking Discrete Diffusion Models with Inference-Time Scaling* (Wang et al., NeurIPS 2025). Official code: `kuleshov-group/remdm`. Checkpoint: `kuleshov-group/mdlm-owt`.

## Summary

- The first seed is complete: 2,435 shards of 40 samples, about 97,000 samples of 1,024 tokens.
- ReMDM beats MDLM at matched entropy. At every ReMDM setting we tested, its MAUVE is 1.7 to 2.8 times that of MDLM with the same sample entropy. The gain grows with the number of steps T.
- The paper's numbers depend on a bf16 numerics effect in the official code. Its top-p filter computes a cumulative sum in bf16, and that sum stops growing at about 0.78 to 0.85. On flat distributions the sum never reaches p = 0.9, so every token is kept and top-p has no effect. With these numerics our samples reproduce the paper's Table 1. With correct fp64 top-p, entropy and Gen PPL are lower than the paper's.
- Left for the reproduction: the second seed (partner, Kaggle), scoring of the headline rows at n = 5,000, scoring of T = 2048 and of the second seed, and the small TinyStories training runs.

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
- **MAUVE:** `mauve.compute_mauve` with default settings (GPT-2 Large features, 1,024 tokens) against the same number of OWT validation blocks. We repeat the k-means step with 3 seeds (25, 26, 27) and report the mean. The reported std covers only the k-means seeds, not sampling variance. The second seed gives sampling variance.

MAUVE depends strongly on the sample count n. MDLM at T = 128 scores 0.189 at n = 1,000 and 0.105 at n = 2,000. Compare MAUVE only between rows with the same n. The paper uses n = 5,000.

## Gate 1: the checkpoint port is correct

`eval_ppl.py` gives a test perplexity of **23.06** on 2,048 OWT validation blocks. The published bound is 23.21 or lower, so the port loads and runs the checkpoint correctly.

## Compute

| Device | Use |
|---|---|
| Colab L4, driven by the Colab CLI | Nearly all first-seed sampling |
| RTX 3070 (this PC) | Early sampling, all scoring |
| Kaggle T4 x2 (partner) | Second seed (`_s2`) |
| RTX 3060 (partner) | Corruption diagnostic; planned for training |

Colab notes:

- The L4 cost 1.94 units/h until 25 November, then 2.33 units/h. The balance is now 42.4 units.
- Colab lost the VM 3 times: 23 November 14:36, 24 November 14:38 and 26 November 14:47. Each time the driver started a new VM, uploaded the finished shards and restarted the worker. Each loss cost about 15 minutes of compute.
- The driver keeps a heartbeat cell running so that the VM does not go idle. The heartbeat packs new shards into bundles every 5 minutes, and the driver downloads them without the kernel.
- On 25 November a dropped connection left an old heartbeat cell in the kernel, and downloads stopped for 1.75 hours. The worker kept running, so no compute was lost. Since b25d8ad the driver restarts the kernel whenever it reconnects to a live VM.

RTX 3070 notes (issue #5):

- The sampler and HF GPT-2 code both crashed with "CUDA illegal memory access". The card had a +600 MHz memory overclock (7,601 MHz). At stock clocks the scoring runs completed without a crash. We moved the rest of its sampling to Colab.
- Perplexity scoring at batch size 2 spilled 1.8 GB into system memory, because desktop apps hold about 1.8 GB of the card. It ran 5 times slower. Since 61610e6, perplexity runs at batch size 1. The values do not change, because there is no padding and the loss is summed per token.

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

- **Entropy and Gen PPL are lower than the paper's** (issue #1). MDLM at T = 128 has entropy 5.37 and Gen PPL 41.4. The paper reports 5.52 and 61.5. The cause is the bf16 effect in the next section.
- **Every ReMDM setting has lower entropy than MDLM at p = 0.9.** Lower entropy alone raises MAUVE and lowers Gen PPL. So the screening table cannot show whether ReMDM is better or only less diverse. The matched-entropy sweep tests this.

Two rows do not test what their names suggest:

- `mdlm_T1024_fp32` does not test the precision claim of the paper. Our unmask decision always runs in fp64. Only the top-p filter changes to fp32. Relabel this row in the report.
- ReMDM-conf matches the official code, and in that code it is almost the same as MDLM. Its remask probability is a softmax over the stored confidences of all 1,024 positions, which is nearly uniform. So it remasks almost no tokens.

## The bf16 top-p effect (issue #1)

The official code runs the backbone in bf16 and returns bf16 logits. The SUBS parameterization, `exp`, the sort, the cumulative sum and the top-p mask all run in bf16 on a (1, 1024, V) tensor.

The CUDA scan kernel for this shape accumulates in bf16. On a flat distribution, the running sum stalls at about 0.78 to 0.85, because each new small probability rounds away against the large sum. The sum never reaches p = 0.9, so the mask keeps every token. Top-p therefore has no effect at the early steps, where the distributions are flat, and the samples are hotter than p = 0.9 intends.

Our fp64 top-p is correct, so our samples are colder than the paper's. An earlier test of ours did not show the stall, because it used a 1-D tensor. PyTorch uses a different scan kernel for 1-D input, and that kernel sums correctly.

`samplers.nucleus_official_bf16` reproduces the official numerics. It pads each cumulative sum call to exactly 1,024 rows, so the CUDA kernel uses the same thread layout as the official call. With this path, our entropy and Gen PPL match the paper (n = 5,000, `runs/scores/summary_bf16_n5000.csv`):

| Row | Entropy | Gen PPL | MAUVE | Paper entropy | Paper Gen PPL |
|---|---|---|---|---|---|
| MDLM T=128 | 5.508 | 60.0 | 0.015 | 5.52 | 61.5 |
| FB T=128 | 5.448 | 46.5 | 0.033 | 5.44 | 42.8 |
| ReMDM-cap T=128, eta 0.04 | 5.426 | 42.5 | 0.049 | 5.43 | 42.5 |
| MDLM T=1024 | 5.454 | 50.8 | 0.031 | 5.46 | |
| ReMDM-loop T=1024, eta 0.02 | 5.374 | 28.8 | 0.362 | | |

MDLM and ReMDM-cap match closely. FB matches in entropy, but its Gen PPL is 3.7 higher than the paper's. We have not explained this yet. We have not yet compared the MAUVE column with the paper's table.

This is the main reproducibility finding. The paper's headline numbers are reproducible, but only with the official numerics, and those numerics do not apply the top-p that the paper describes.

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

The k-means std of each MAUVE value is 0.001 to 0.017, small against these gaps. Sampling variance comes from the second seed, which is not scored yet.

**Open question: compute.** The comparison matches entropy and T, but not network passes. ReMDM uses more passes than MDLM at the same T: 955 against 647 at T = 1,024, and 510 against 443 at T = 512. At T = 128 both use 128. The T = 128 result is therefore matched in compute as well. For the other T, the report must either state the difference or compare MDLM at a T with the same number of passes.

## Corruption diagnostic

`diagnose.py` replaces 5% of the tokens in OWT validation blocks with random tokens from the unigram distribution. It then scores each position with three signals from mdlm-owt and reports the ROC AUC for finding the replaced tokens:

| Signal | Meaning | AUROC (500 blocks) |
|---|---|---|
| repredict | -p(token) when a sparse 2% of positions, this one included, is masked | 0.993 |
| placed | -p(token) when the token is masked together with a random fraction of the sequence. This is the confidence that ReMDM-conf stores. | 0.925 |
| raw | -p(token) from the output with nothing masked. The training loss never touches these positions. | 0.789 |

The partner ran it on the RTX 3060 (issue #6). Re-predicting a token with almost full context finds wrong tokens much better than the confidence that ReMDM-conf uses. This is the basis for the planned contribution: a remasking rule that uses the re-predict signal.

A bug in `score_by_masking` stopped the loop early, so repredict covered 98.1% of positions instead of about 99.8%. The dropped positions depend only on the random masks, not on which tokens were corrupted, so the AUROCs are not biased. Fixed in 3b4f6fe.

## Differences from the paper

- We use the official checkpoint and do not train the OWT model.
- Our main rows use correct fp64 top-p. The bf16 rows reproduce the official numerics.
- The paper reports T = 4,096 and DFM rows. We did not run them, so the report must not claim the paper's ratios that depend on them.
- We ran T = 2,048 at 1,000 samples, so it is compared with other rows at n = 1,000.
- ReMDM uses cap at T < 1,024 and loop at T = 1,024, as in the paper. So "ReMDM improves with T" mixes two strategies.

## Left to do

| Item | Who | Time |
|---|---|---|
| Score the headline rows at n = 5,000 for the Table 1 comparison | 3070 | about 5 h |
| Score T = 2,048 at n = 1,000 | 3070 | about 15 min |
| Finish the second seed (`_s2`, 375 shards) and send the shards | Partner, Kaggle | open |
| Score the second seed | 3070 | about 1.5 h |
| Explain the FB Gen PPL gap; compare MAUVE with the paper's table | Rohaan | about 1 h |
| Decide how to handle the NFE difference in the matched comparison | Both | |
| Train the 3 TinyStories variants (issue #3) | 3060 or 3070 | one night |
| Update issue #1 with the explanation | Rohaan | |
| Contribution: re-predict remasking rule at matched entropy | Both | about 1 week |
| Write the report | Both | about 1 week |

## Where things are

- Samples: `runs/samples/<job>/shard_*.pt`
- Scores: `runs/scores/summary_first25.csv` (screening, n = 1,000), `summary_sweep_n2000.csv`, `summary_bf16_n5000.csv`
- Cached perplexity and MAUVE features: `runs/scores/ppl/`, `runs/scores/features/`
- Logs: `runs/logs/`
