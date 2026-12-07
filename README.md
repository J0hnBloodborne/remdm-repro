# ReMDM reproduction

Reimplementation of *Remasking Discrete Diffusion Models with Inference-Time Scaling* (Wang et al., NeurIPS 2025) on the pretrained MDLM checkpoint `kuleshov-group/mdlm-owt`, plus a small MDLM trained from scratch on TinyStories.

| File | Purpose |
|---|---|
| `model.py` | DiT backbone; loads `mdlm-owt` (Hugging Face) and the official `ar.ckpt` |
| `diffusion.py` | MDLM forward process and NELBO losses (continuous and discrete time) |
| `samplers.py` | MDLM, ReMDM (cap, rescale, conf, loop), forward-backward corrector, AR |
| `jobs.py` | Every sampling run in the plan, split into 40-sample shards, in priority order |
| `sample.py` | Resumable sampling worker for any GPU |
| `train.py` | Resumable small-model training on TinyStories |
| `eval_ppl.py` | Gate 1: validation perplexity of `mdlm-owt` (ours: 23.06; published ≤23.21) |
| `score.py` | Generative perplexity, entropy and MAUVE for finished jobs |
| `diagnose.py` | Corruption diagnostic: which signal detects wrong tokens (ROC AUC) |
| `data.py` | OpenWebText validation blocks and TinyStories tokenizer and blocks |
| `demo.py`, `demo_ui/` | Local FastAPI demo UI for live token-level diffusion, infilling, replays, and SVG results |
| `tests/` | Sampler and demo backend tests |

All outputs go to `runs/`, or to the folder in the environment variable `REMDM_OUT`.

## Setup

Windows or Linux with an NVIDIA GPU:

```
git clone https://github.com/J0hnBloodborne/remdm-repro.git
cd remdm-repro
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # skip if torch with CUDA is installed
pip install -r requirements.txt
python -m pytest -q tests         # 9 tests, under 1 minute
```

The first run downloads `mdlm-owt` (680 MB) and GPT-2 tokenizer files from Hugging Face.

## Sampling (most of the compute)

`sample.py` works through all shards in priority order. Each shard is 40 samples (about 7 minutes on an RTX 3070 at T=1024) and is saved atomically when it finishes. Stop the worker at any time with Ctrl+C; at most one shard is lost. Run the same command again to continue.

```
python sample.py --batch-size 8          # RTX 3070 (8 GB) and RTX 3060
python sample.py --batch-size 16         # T4 (16 GB)
python sample.py --status                # shards done per job
python sample.py --max-minutes 690       # stop cleanly before a 12 h limit
```

Priority order: screening at T=1024 (1,000 samples each), screening at T=128 and 512, the rest of the headline rows and the AR baseline, the T=2048 runs and the entropy sweep, then the second seed.

### Sharing work between devices

**Shared folder (recommended).** Point every device at one Google Drive folder. A worker writes a `.claim` file before it starts a shard, and other workers skip claimed shards. Claims older than 2 hours count as abandoned.

```
set REMDM_OUT=G:\My Drive\remdm-runs          # Windows with Google Drive for Desktop
export REMDM_OUT=/content/drive/MyDrive/remdm-runs   # Colab
```

**No shared folder (Kaggle).** Give Kaggle whole jobs that no other device runs, and download its `runs/samples` folder afterwards:

```
python sample.py --only mdlm_T1024_s2 fb_T1024_s2 remdm-loop_T1024_eta0.02_s2
```

Or split all tasks statically with `--worker k/n` (for example `0/3`, `1/3`, `2/3` on three devices).

To merge results, copy every device's `samples/<job>/shard_*.pt` files into one `runs/samples` folder. Shard file names are unique, so nothing overwrites.

### Colab

Open [`colab_worker.ipynb`](https://colab.research.google.com/github/J0hnBloodborne/remdm-repro/blob/main/colab_worker.ipynb) in Colab and follow its first cell. Colab runs the T=128 and T=512 headline rows and the AR baseline, and writes shards to `MyDrive/remdm-runs`. Other devices must skip those jobs:

```
python sample.py --batch-size 8 --skip mdlm_T128 mdlm_T512 fb_T128 fb_T512 remdm-cap_T128_eta0.04 remdm-cap_T512_eta0.04 ar
```

Without a browser, `colab_cli_worker.py` runs jobs through the Colab CLI (`pip install google-colab-cli`, Python 3.12 or later, then log in once). It keeps the VM busy, downloads shards to `runs/samples` every 5 minutes and starts a new VM when one is lost:

```
set COLAB_CLI=<path to colab.exe>
python colab_cli_worker.py
```

The CLI driver runs every first-seed job, not only the jobs above. The RTX 3070 crashed too often (CUDA faults, issue #5) to finish the T=1024 rows, so it no longer runs first-seed jobs. Kaggle runs only the second-seed jobs (`mdlm_T1024_s2 fb_T1024_s2 remdm-loop_T1024_eta0.02_s2`).

### Kaggle notebook

Kaggle runs the second-seed jobs (`mdlm_T1024_s2 fb_T1024_s2 remdm-loop_T1024_eta0.02_s2`), which no other device runs. The T4 computes in fp16 (no bf16); its outputs differ from bf16 by less than bf16 differs from fp32.

For the first session, the Kaggle CLI can upload a private notebook with the sampling code bundled from the local checkout. This workflow needs only the Kaggle credentials.

```
python kaggle_worker.py stage runs/kaggle --owner <kaggle-username>
kaggle kernels push -p runs/kaggle --accelerator NvidiaTeslaT4 --timeout 43200
```

The notebook runs one batch-16 worker per T4. It puts completed shards in `runs/samples`, timings in `w0.log` and `w1.log`, and the session totals in `session.json`.

All three second-seed jobs completed on Kaggle, with 125 shards (5,000 samples) per job. The final session exited successfully on both GPUs. Median times per 40-sample shard in the first session were 9.4 minutes for MDLM, 12.9 minutes for FB, and 15.2 minutes for ReMDM-loop, with batch size 16 fitting on each T4. The complete outputs are available in the private [Kaggle Dataset](https://www.kaggle.com/datasets/ahmadsaeedzaidi/remdm-second-seed-samples) and the [final notebook output](https://www.kaggle.com/code/ahmadsaeedzaidi/remdm-second-seed-t4x2-part-4). Dataset access can be granted through its sharing settings.

For a notebook created in the browser, select GPU T4 x2, turn on internet access, and add a read-only GitHub token scoped to `remdm-repro` as a Kaggle secret named `GH_TOKEN`. Use "Save Version > Save & Run All" so it runs in the background for up to 12 hours.

A new session starts empty. From the second session on, attach the previous version's output first (Add Input > Your Work > this notebook), so the cell restores the finished shards and does not compute them again.

Cell 1 (one worker per GPU):

```
import os, glob, shutil
from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GH_TOKEN")
!git clone -q https://{tok}@github.com/J0hnBloodborne/remdm-repro.git
# The clone is saved in the version's output; remove the token from its .git/config.
!git -C remdm-repro remote set-url origin https://github.com/J0hnBloodborne/remdm-repro.git
%cd /kaggle/working/remdm-repro
os.environ['REMDM_OUT'] = '/kaggle/working/runs'
for f in glob.glob('/kaggle/input/**/samples/*/shard_*.pt', recursive=True):
    dst = '/kaggle/working/runs/samples/' + f.split('/samples/')[-1]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(f, dst)
JOBS = 'mdlm_T1024_s2 fb_T1024_s2 remdm-loop_T1024_eta0.02_s2'
# Kaggle's Python 3.13 image rejects background jobs started with "!... &".
import subprocess
w0 = subprocess.Popen(f'python sample.py --batch-size 16 --max-minutes 690 --worker 0/2 --only {JOBS}',
                      shell=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'},
                      stdout=open('/kaggle/working/w0.log', 'w'), stderr=subprocess.STDOUT)
!CUDA_VISIBLE_DEVICES=1 python sample.py --batch-size 16 --max-minutes 690 --worker 1/2 --only {JOBS} 2>&1 | tee /kaggle/working/w1.log
w0.wait()
```

Cell 2 (wait for the first worker, then show progress):

```
!while pgrep -f "worker 0/2" > /dev/null; do sleep 30; done
!python sample.py --status | grep _s2
```

The shards are in the version's output under `runs/samples`. Download that folder and copy it into the main `runs/samples`.

## Training (RTX 3060)

```
python data.py tinystories                       # once, about 10 minutes
python train.py --name ts_cont                   # continuous time
python train.py --name ts_disc --T 1000          # discrete time
python train.py --name ts_disc_nocarry --T 1000 --no-carry-over
python train.py --name ts_cont --sample 8        # print samples from a checkpoint
```

Each run saves `runs/train/<name>/last.pt` every 10 minutes and resumes from it automatically. `log.jsonl` holds the loss, speed and validation perplexity (every 2,000 steps).

## Scoring

Run on one machine after merging shards. It needs the OpenWebText validation blocks:

```
python data.py owt
python score.py                  # every job with at least 1,000 samples
python eval_ppl.py               # Gate 1
python diagnose.py --blocks 500  # corruption diagnostic, about 30 GPU-minutes
```

Results go to `runs/scores/summary.csv`.

## Interactive demo

Run the local web demo (binds to `127.0.0.1:8000` by default; pass `--port 8765` if 8000 is in use):

```
python demo.py                          # live GPU sampler + interactive results
python demo.py --no-gpu                 # CPU laptop mode using saved replays and snapshot
python demo.py --export-data            # refresh demo_ui/results_snapshot.json from runs/
python demo.py --record-replays         # re-record the 3 preset traces in demo_ui/replays/
```

The Sampler tab streams single or side-by-side Compare runs (`mdlm-owt` and `ts_cont`) with optional prefix/suffix middle infilling, timeline scrubbing, and per-token unmask/remask edit trails. The Results tab renders all measured Table 1, matched-entropy, NFE, corruption diagnostic, and TinyStories ablation figures offline in SVG.
