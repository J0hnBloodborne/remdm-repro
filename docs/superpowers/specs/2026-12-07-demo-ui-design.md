# ReMDM Demo UI Design Spec

Date: 2026-12-07
Project: ReMDM reproduction (`f:\Documents\w2\remdm`)

## Goal

Build a local web demo (`python demo.py`) for class presentation and interactive exploration of *Remasking Discrete Diffusion Models with Inference-Time Scaling* (ReMDM). The demo has two jobs:

1. Show masked diffusion and remasking live at the token level (including side-by-side MDLM vs ReMDM comparison, prompt continuation, and middle infilling), with timeline scrubbing and per-token edit histories.
2. Present all measured reproduction, matched-entropy, NFE, corruption-diagnostic, and TinyStories ablation results in clean, projector-legible interactive figures.

The app runs live on a CUDA GPU (RTX 3070 / RTX 3060) and falls back cleanly on a GPU-free presentation laptop using committed pre-recorded traces and an exported results snapshot.

## Non-goals and constraints

- **Zero new Python dependencies:** uses `fastapi` and `uvicorn` already installed in `.venv`.
- **Zero frontend build step and zero external CDNs:** plain HTML, CSS, and ES modules with bespoke SVG charts so it works offline in a classroom.
- **No modifications to existing sampling or scoring outputs:** `samplers.sample()` and all 11 existing tests in `tests/` stay unchanged.
- **Local only:** binds to `127.0.0.1` by default; no cloud hosting or authentication.

## Visual system and layout

The aesthetic is a light, projector-safe academic research sheet modeled after Distill-style interactive figures. It avoids marketing hero banners, KPI stat card grids, gradients, glowing borders, emojis, and warm-cream/terracotta or dark/neon defaults.

### Tokens

- **Surfaces:** `#FFFFFF` reading canvas, `#F4F6F9` control rail and chart frames, `#DCE2EA` 1 px hairlines.
- **Ink:** `#0F172A` primary text, `#475569` secondary labels and axes.
- **Token state colors (the only color inside generated text):**
  - `[MASK]` slot: quiet `#E2E8F0` horizontal bar (never literal repeated `[MASK]` strings).
  - Newly unmasked token (current step): brief `#EFF6FF` wash with `#1D4ED8` text, settling to `#0F172A` on later steps.
  - Revised token (previously unmasked, later remasked, then unmasked again): `#FEF3C7` wash with a `2px solid #D97706` underline and a subtle superscript count (`²`, `³`, ...) when edited more than once.
  - Active remask (remasked on the current step): `#FEF3C7` empty slot with `#B45309` dashed border so the audience sees tokens disappearing before re-prediction.
  - User-pinned prompt or infill token: `#ECFDF5` subtle tint with `#047857` text.
- **Chart series colors (shared across every results view):** MDLM `#64748B`, FB `#0F766E`, ReMDM `#1D4ED8`, AR `#BE123C`, Human OWT `#0F172A`.
- **Typography (offline-safe system stacks):**
  - UI and controls: `'Segoe UI', system-ui, -apple-system, sans-serif`.
  - Generated text canvas: `Georgia, 'Cambria', serif` at 17 px, line-height 1.8, so tokens read like typeset prose with proofreader markup.
  - Metrics, axes, step counters, and edit trails: `'Cascadia Mono', Consolas, ui-monospace, monospace` with `font-variant-numeric: tabular-nums`.
- **Accessibility floor:** visible keyboard focus outlines, `@media (prefers-reduced-motion: reduce)` disables token flash transitions, responsive stacking below 960 px.

### Page structure

- **Top bar (48 px):** title `ReMDM Lab` on the left, two plain underlined navigation tabs (`Sampler`, `Results`), and a quiet hardware pill on the right (`RTX 3070 · live` or `CPU · replay mode`).
- **Sampler tab:** two-column layout with a 280 px left control rail and the diffusion stage on the right:
  - **Control rail:** Mode (`Compare` default, `Single`), Model (`ts_cont`, `mdlm-owt`), Length (256 fixed for TinyStories; 256 / 512 / 1,024 for OWT), Steps `T` (32 to 1,024), Seed, Left and Right sampler selectors (`mdlm`, `remdm-cap`, `remdm-loop`, `fb`, `remdm-conf`) with `eta`, `nucleus_p`, and `precision` (`fp64` or `bf16-official`), optional `Start` and `End` text inputs for continuation or middle infilling, `Generate` and `Stop` buttons, and a `Saved Replays` list of 3 one-click presets.
  - **Diffusion stage:** top telemetry bar (`Step k / T`, `NFE`, `Masked %`, `Total remasks`, `Entropy`), one pane (`Single`) or two side-by-side panes (`Compare`) rendering typeset tokens, a synchronized timeline scrubber (`|<`, `Play/Pause`, `>|`, playback speed `1x / 3x / 10x`, range slider), and a bottom **Token Revision Inspector** strip. Hovering or clicking any token displays its full history, e.g. `pos 42 · unmasked s18 "sell" -> remasked s51 -> revised s55 "sells"`.
- **Results tab:** four sub-tabs so each figure fills the viewport cleanly without scrolling:
  1. **Table 1 & Precision (`n = 5,000`):** side-by-side table (Paper Table 1, our `bf16-official`, our `fp64`, including `Data (human OWT)`, `AR`, and Seed 1 / Seed 2 mean ± half-range at `T = 1,024`) plus grouped SVG bar chart with a metric toggle (`MAUVE`, `Gen PPL`, `Entropy`).
  2. **Matched Entropy & NFE:** Entropy-vs-MAUVE (or Gen PPL) curves across `T = 128, 512, 1024` (`n = 2,000`) showing ReMDM above MDLM's entire `p`-sweep frontier, paired with an NFE comparison chart (`remdm-cap_T512_eta0.02` vs `mdlm_T1024_p0.85` at `n = 2,000`, and `mdlm_T2048_p0.85` vs `remdm-loop_T1024` at `n = 1,000`).
  3. **Corruption Diagnostic:** horizontal AUROC bars from the 500-block run (`repredict` 0.993, `placed` 0.925, `raw` 0.789) with a short explanation of why SUBS leaves unmasked positions untrained.
  4. **TinyStories Ablation:** validation perplexity curves over 45,000 steps for `ts_cont`, `ts_disc`, and `ts_disc_nocarry`, paired with the shared evaluation table (`Cont. SUBS PPL`, `Disc. SUBS PPL`, `t = 0 Recon NLL`).

## Architecture and module boundaries

### 1. `samplers.py` addition (`iter_sample`)

Add one generator function `iter_sample(model, cfg, generator, device="cuda", mask_id=MASK_ID, fixed=None)` (~45 lines) reusing `step_probs`, `conf_sigma_max`, and `nucleus_sample`.

- **Single sequence (`B = 1`):** keeps the exact same RNG draw order as `sample(..., batch_size=1)` when `fixed is None`, so `iter_sample` matches `sample()` bit-for-bit under the same seed.
- **Fixed prompt/infill mask:** when `fixed = (init_ids, fixed_mask)` (1-D tensors of length `L`), `x[0]` starts from `init_ids`, both `unmask` and `remask` exclude `fixed_mask`, and `noise_removal` skips `fixed_mask`.
- **Sparse yields:** yields one dict per step (`1..T`, plus `T + 1` if `noise_removal` fills remaining masks):
  ```python
  {"step": int, "t": float, "unmasked": [(pos, tok_id), ...],
   "remasked": [pos, ...], "nfe": int, "masked": int, "x": Tensor}
  ```
- **No changes to `sample()`:** existing workers and all 11 existing tests stay untouched.

### 2. Backend (`demo.py`)

Single-file FastAPI application and CLI entrypoint: `python demo.py [--host 127.0.0.1] [--port 8000] [--no-gpu] [--export-data] [--record-replays]`.

- **Model lifecycle:** holds at most one model (`ts_cont` or `mdlm-owt`) on CUDA at a time. Switching models deletes the previous model, calls `gc.collect()` and `torch.cuda.empty_cache()`, and loads the requested checkpoint. A `threading.Lock` allows one active GPU run at a time; a `threading.Event` supports immediate cancellation between steps.
- **Token decoding:**
  - `mdlm-owt`: GPT-2 tokenizer (`AutoTokenizer.from_pretrained("gpt2")`), BOS = EOS = `50256`, `MASK_ID = 50257`. Position 0 is pinned to BOS when `start_text` is non-empty so prompted inputs match OWT wrapped-block formatting.
  - `ts_cont`: `tokenizers.Tokenizer.from_file("runs/data/tinystories_bpe8k.json")`, BOS = EOS = `0`, `MASK_ID = 1`. Position 0 is pinned to BOS (`0`) when `start_text` is non-empty.
  - Per-token string pieces come from `tok.decode([tid])` (rendering EOS tokens as a subtle paragraph break indicator rather than raw `<|endoftext|>`).
- **Endpoints:**
  - `GET /`: serves `demo_ui/index.html`.
  - `GET /static/{path}`: serves files in `demo_ui/`.
  - `GET /api/status`: returns `{cuda_available, gpu_mode, gpu_name, loaded_model, busy, models, replays}`.
  - `GET /api/results`: reads live data from `runs/scores/` and `runs/train/` if present, otherwise serves `demo_ui/results_snapshot.json`. Includes `source: "live_runs" | "snapshot"`.
  - `GET /api/replays/{replay_id}`: serves `demo_ui/replays/{replay_id}.json` (404 if unknown).
  - `POST /api/stream`: validates request parameters and prompt length (`len(start_ids) + len(end_ids) <= length - 8`, returning HTTP 400 on invalid inputs), checks `gpu_mode` (HTTP 503 if disabled/unavailable) and active run lock (HTTP 409 if busy), then streams Server-Sent Events:
    - `event: init` -> `{meta, fixed_positions, initial_tokens}`
    - `event: step` -> `{step, t, panes: {left: {changes, remasked, nfe, masked}, right?: ...}}`
    - `event: done` -> `{cancelled, elapsed_s, final: {left: {nfe, entropy, remasks}, right?: ...}}`
    - `event: error` -> `{message}` (catches `torch.cuda.OutOfMemoryError` and `RuntimeError`, frees CUDA cache, keeps server alive).
  - `POST /api/stop`: signals cancellation on the active run and returns `{ok: true}`.
- **CLI utilities:**
  - `--export-data`: reads `runs/scores/` and `runs/train/` and writes `demo_ui/results_snapshot.json` (~25 KB).
  - `--record-replays`: runs the 3 real preset traces on GPU and writes `demo_ui/replays/*.json` (~150 KB total):
    1. `owt_mdlm_vs_remdm_loop.json` (`mdlm-owt`, len 256, `T = 512`, `mdlm` vs `remdm-loop eta=0.02`)
    2. `ts_middle_infill.json` (`ts_cont`, len 256, `T = 256`, `mdlm` vs `remdm-cap eta=0.04` with pinned opening and ending sentences)
    3. `owt_fp64_vs_bf16.json` (`mdlm-owt`, len 256, `T = 128`, `mdlm fp64` vs `mdlm bf16-official`)

### 3. Static frontend (`demo_ui/`)

- `index.html`: clean semantic shell for both tabs.
- `styles.css`: CSS custom properties for the palette and typography, proofreader token marks, scrubber bar, and print/projector-clean tables.
- `app.js`: fetches `/api/status`, manages Single/Compare controls, opens `fetch` SSE stream on `/api/stream` (using `ReadableStream` SSE parsing so `POST` works cleanly), stores the compact diff log, reconstructs state and per-token revision history at any scrubbed step `k`, handles playback animation, and loads saved replays through the exact same player.
- `charts.js`: pure SVG renderers (no external libraries) for the four Results sub-tabs, with hover tooltips and consistent sampler colors.

## Testing and verification

- **`tests/test_demo.py`:**
  - `test_iter_sample_matches_sample`: runs `iter_sample` and `sample(..., batch_size=1)` on the `Toy` model across `mdlm`, `remdm-cap`, `remdm-loop`, `fb`, and `remdm-conf` with identical seeds and asserts bit-exact final token equality.
  - `test_iter_sample_preserves_fixed`: pins prefix and suffix positions and asserts fixed tokens never change across every yielded step and never appear in `unmasked` or `remasked`.
  - `test_api_offline_mode`: tests `/api/status`, `/api/results`, `/api/replays/{id}`, `POST /api/stream` returning 503 under `--no-gpu`, and prompt-length 400 validation via `fastapi.testclient.TestClient` without requiring CUDA.
- **Existing suite:** `python -m pytest -q tests` passes all 11 existing tests plus `test_demo.py`.
- **Live verification:** start `python demo.py`, generate real replays and snapshot (`--export-data`, `--record-replays`), verify live GPU Compare streaming, middle infilling, timeline scrubbing, token revision tooltips, all 4 Results sub-tabs, and `python demo.py --no-gpu` replay mode in a browser.
