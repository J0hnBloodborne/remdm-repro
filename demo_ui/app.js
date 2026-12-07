import {
  renderDiagnostic,
  renderMatchedEntropy,
  renderTable1,
  renderTinyStories,
} from "./charts.js";

const ETA_SAMPLERS = new Set(["remdm-cap", "remdm-loop", "remdm-rescale"]);
const DEFAULT_ETA = { "remdm-cap": 0.04, "remdm-loop": 0.02, "remdm-rescale": 0.1 };
const EOS_GLYPH = "\u00b6";

const state = {
  status: null,
  results: null,
  table1Metric: "mauve",
  matchedMetric: "mauve",
  mode: "compare",
  run: null,           // { sourceLabel, replayId, meta, fixedSet, initialMap, frames, finalInfo, streaming }
  viewIdx: 0,          // 0..frames.length
  followLive: true,
  playing: false,
  speed: 3,
  playTimer: null,
  streamAbort: null,
  hoveredToken: null,  // { pane, pos }
  pinnedToken: null,   // { pane, pos }
  revisedCursor: -1,
  domCache: {
    left: { nodes: [], sigs: [] },
    right: { nodes: [], sigs: [] },
  },
  lastReconstructed: { left: null, right: null },
};

const $ = (id) => document.getElementById(id);

function escHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function setRailMessage(msg = "") {
  $("rail-message").textContent = msg;
}

/* ============================================================
 * Navigation & Controls
 * ============================================================ */
function initTabs() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      $("view-sampler").classList.toggle("is-active", target === "sampler");
      $("view-results").classList.toggle("is-active", target === "results");
      if (target === "results" && !state.results) {
        loadResults();
      }
    });
  });

  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.subtab;
      document.querySelectorAll(".subtab-btn").forEach((b) => {
        const active = b.dataset.subtab === target;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".subtab-panel").forEach((panel) => {
        panel.classList.toggle("is-active", panel.id === `subtab-${target}`);
      });
    });
  });

  $("table1-metric-toggle").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.table1Metric = btn.dataset.metric;
      $("table1-metric-toggle").querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.metric === state.table1Metric);
      });
      if (state.results) renderTable1(state.results, state.table1Metric);
    });
  });

  $("matched-metric-toggle").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.matchedMetric = btn.dataset.metric;
      $("matched-metric-toggle").querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.metric === state.matchedMetric);
      });
      if (state.results) renderMatchedEntropy(state.results, state.matchedMetric);
    });
  });
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll("[data-mode]").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.mode === mode);
  });
  $("pane-ctrl-right").hidden = mode !== "compare";
  $("panes-grid").classList.toggle("is-compare", mode === "compare");
}

function syncModelLengths(preserveLength = null) {
  const modelName = $("ctrl-model").value;
  const spec = state.status?.models?.[modelName];
  const lengths = spec ? spec.lengths : modelName === "ts_cont" ? [256] : [256, 512, 1024];
  const sel = $("ctrl-length");
  const cur = preserveLength ?? Number(sel.value);
  sel.innerHTML = lengths.map((L) => `<option value="${L}">${L}</option>`).join("");
  if (lengths.includes(cur)) {
    sel.value = String(cur);
  } else {
    sel.value = String(lengths[0]);
  }
}

function syncEtaControl(side) {
  const sampler = $(`${side}-sampler`).value;
  const etaInput = $(`${side}-eta`);
  const usesEta = ETA_SAMPLERS.has(sampler);
  etaInput.disabled = !usesEta;
  if (!usesEta) {
    etaInput.value = "0.00";
  } else if (Number(etaInput.value) === 0) {
    etaInput.value = (DEFAULT_ETA[sampler] ?? 0.04).toFixed(2);
  }
}

function syncRailFromMeta(meta) {
  if (!meta) return;
  setMode(meta.mode || "compare");
  if (meta.model) {
    $("ctrl-model").value = meta.model;
    syncModelLengths(meta.length);
  }
  if (meta.steps) $("ctrl-steps").value = String(meta.steps);
  if (meta.seed !== undefined) $("ctrl-seed").value = String(meta.seed);
  $("ctrl-start").value = meta.start_text || "";
  $("ctrl-end").value = meta.end_text || "";
  if (meta.left) {
    $("left-sampler").value = meta.left.sampler;
    $("left-eta").value = Number(meta.left.eta ?? 0).toFixed(2);
    $("left-p").value = Number(meta.left.nucleus_p ?? 0.9).toFixed(2);
    $("left-precision").value = meta.left.precision || "fp64";
    syncEtaControl("left");
  }
  if (meta.right) {
    $("right-sampler").value = meta.right.sampler;
    $("right-eta").value = Number(meta.right.eta ?? 0).toFixed(2);
    $("right-p").value = Number(meta.right.nucleus_p ?? 0.9).toFixed(2);
    $("right-precision").value = meta.right.precision || "fp64";
    syncEtaControl("right");
  }
}

function formatPaneTitle(sideLabel, paneMeta) {
  if (!paneMeta) return sideLabel;
  const parts = [paneMeta.sampler];
  if (ETA_SAMPLERS.has(paneMeta.sampler)) {
    parts.push(`η=${Number(paneMeta.eta)}`);
  }
  parts.push(`p=${Number(paneMeta.nucleus_p)}`);
  parts.push(paneMeta.precision === "bf16-official" ? "bf16" : paneMeta.precision);
  return `${sideLabel}: ${parts.join(" · ")}`;
}

function updateHardwarePill(busy = false) {
  const pill = $("hw-pill");
  const text = $("hw-pill-text");
  if (!state.status) return;
  pill.classList.toggle("is-live", Boolean(state.status.gpu_mode));
  pill.classList.toggle("is-busy", busy);

  if (busy) {
    const gpu = state.status.gpu_name ? state.status.gpu_name.replace("NVIDIA GeForce ", "") : "GPU";
    text.textContent = `${gpu} | generating`;
  } else if (state.status.gpu_mode) {
    const gpu = state.status.gpu_name ? state.status.gpu_name.replace("NVIDIA GeForce ", "") : "CUDA GPU";
    text.textContent = `${gpu} | live`;
  } else {
    text.textContent = "CPU | replay mode";
  }

  const genBtn = $("btn-generate");
  if (!state.status.gpu_mode) {
    genBtn.disabled = true;
    genBtn.title = "Live GPU sampling is disabled (--no-gpu or no CUDA). Load a Saved Replay instead.";
  } else {
    genBtn.disabled = busy;
    genBtn.title = "";
  }
  $("btn-stop").disabled = !busy;
}

/* ============================================================
 * Token Canvas & Diff State Reconstruction
 * ============================================================ */
function initPaneCanvas(pane, length) {
  const canvas = $(`pane-${pane}-canvas`);
  canvas.innerHTML = "";
  const frag = document.createDocumentFragment();
  const nodes = new Array(length);
  const sigs = new Array(length).fill("");

  for (let i = 0; i < length; i++) {
    const span = document.createElement("span");
    span.className = "tok tok-mask";
    span.dataset.pos = String(i);
    span.dataset.pane = pane;
    nodes[i] = span;
    frag.appendChild(span);
  }
  canvas.appendChild(frag);
  state.domCache[pane] = { nodes, sigs };
}

function computeTextEntropy(tokens) {
  const counts = new Map();
  let total = 0;
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === null) continue;
    total++;
    counts.set(t, (counts.get(t) || 0) + 1);
  }
  if (total === 0) return 0;
  let ent = 0;
  for (const c of counts.values()) {
    const p = c / total;
    ent -= p * Math.log(p);
  }
  return ent;
}

function reconstructPane(run, pane, upToIdx) {
  const L = run.meta.length;
  const tokens = new Array(L).fill(null);
  const lastUnmaskedText = new Array(L).fill(null);
  const wordChanges = new Uint16Array(L);
  const history = Array.from({ length: L }, () => []);

  for (const pos of run.fixedSet) {
    const piece = run.initialMap.get(pos) ?? "";
    tokens[pos] = piece;
    lastUnmaskedText[pos] = piece;
    history[pos].push({ step: 0, kind: "pinned", text: piece });
  }

  let freshSet = new Set();
  let remaskingSet = new Set();
  let totalRemasks = 0;
  let nfe = 0;
  let masked = L - run.fixedSet.size;

  const limit = Math.min(upToIdx, run.frames.length);
  for (let fi = 0; fi < run.frames.length; fi++) {
    const frame = run.frames[fi];
    const pData = frame.panes?.[pane];
    if (!pData) continue;

    const withinView = fi < limit;
    const isCurrent = fi === limit - 1;

    for (const [pos, piece] of pData.changes) {
      const prevHistText = history[pos].reduce((acc, ev) => (ev.text !== null ? ev.text : acc), null);
      let kind;
      if (prevHistText === null) kind = "unmask";
      else if (prevHistText === piece) kind = "kept";
      else kind = "revise";
      history[pos].push({ step: frame.step, kind, text: piece });

      if (withinView) {
        if (lastUnmaskedText[pos] !== null && lastUnmaskedText[pos] !== piece) {
          wordChanges[pos] += 1;
        }
        tokens[pos] = piece;
        lastUnmaskedText[pos] = piece;
        if (isCurrent) freshSet.add(pos);
      }
    }

    for (const pos of pData.remasked) {
      history[pos].push({ step: frame.step, kind: "remask", text: null });
      if (withinView) {
        tokens[pos] = null;
        totalRemasks += 1;
        if (isCurrent) remaskingSet.add(pos);
      }
    }

    if (withinView) {
      nfe = pData.nfe;
      masked = pData.masked;
    }
  }

  // Use exact token-id entropy from backend on final completed step when available.
  const atFinal = !run.streaming && limit === run.frames.length && run.finalInfo?.[pane];
  const entropy = atFinal ? run.finalInfo[pane].entropy : computeTextEntropy(tokens);

  return {
    tokens,
    wordChanges,
    history,
    freshSet,
    remaskingSet,
    totalRemasks,
    nfe,
    masked,
    entropy,
  };
}

function renderPaneDom(pane, run, snap) {
  const cache = state.domCache[pane];
  if (!cache || cache.nodes.length !== run.meta.length) {
    initPaneCanvas(pane, run.meta.length);
  }
  const { nodes, sigs } = state.domCache[pane];
  const activeSel = state.pinnedToken || state.hoveredToken;

  for (let i = 0; i < run.meta.length; i++) {
    const isPinned = run.fixedSet.has(i);
    const isRemasking = snap.remaskingSet.has(i);
    const isFresh = snap.freshSet.has(i);
    const changes = snap.wordChanges[i];
    const tok = snap.tokens[i];
    const isSel = Boolean(activeSel && activeSel.pane === pane && activeSel.pos === i);

    let kind;
    if (isPinned) {
      kind = "pinned";
    } else if (isRemasking) {
      kind = "remasking";
    } else if (tok === null) {
      kind = "mask";
    } else if (changes >= 1) {
      kind = isFresh ? "revised-fresh" : "revised";
    } else if (isFresh) {
      kind = "fresh";
    } else {
      kind = "settled";
    }

    const sig = `${kind}|${changes}|${isSel ? 1 : 0}|${tok ?? ""}`;
    if (sigs[i] === sig) continue;
    sigs[i] = sig;

    const node = nodes[i];
    let cls = "tok";
    if (kind === "mask") cls += " tok-mask";
    else if (kind === "remasking") cls += " tok-remasking";
    else if (kind === "pinned") cls += " tok-pinned";
    else if (kind === "fresh") cls += " tok-fresh";
    else if (kind === "revised") cls += " tok-revised";
    else if (kind === "revised-fresh") cls += " tok-revised tok-fresh";

    if (tok === EOS_GLYPH) cls += " tok-eos";
    if (isSel) cls += " is-selected";

    node.className = cls;

    if (kind === "mask" || kind === "remasking") {
      node.textContent = "";
    } else {
      const display = tok === EOS_GLYPH ? (i === 0 ? `${EOS_GLYPH} ` : `${EOS_GLYPH}\n`) : tok;
      if (changes >= 3 && !isPinned && display.length > 0) {
        node.textContent = display;
        const sup = document.createElement("sup");
        sup.className = "tok-edits";
        sup.textContent = String(changes);
        node.appendChild(sup);
      } else {
        node.textContent = display;
      }
    }
  }

  const L = run.meta.length;
  const maskedPct = ((snap.masked / L) * 100).toFixed(0);
  $(`pane-${pane}-stats`).innerHTML =
    `<span>NFE <b>${snap.nfe}</b></span>` +
    `<span>Masked <b>${maskedPct}%</b></span>` +
    `<span>Remasks <b>${snap.totalRemasks}</b></span>` +
    `<span>Ent <b>${snap.entropy.toFixed(2)}</b></span>`;
}

function renderInspector() {
  const box = $("inspector-content");
  const run = state.run;
  const target = state.pinnedToken || state.hoveredToken;
  const nextBtn = $("btn-next-revised");

  // Show quick-jump button if any revised tokens exist in current view
  const revisedList = collectRevisedTokens();
  nextBtn.hidden = revisedList.length === 0;

  if (!run || !target) {
    box.textContent = "Hover or click any token to inspect its unmask and remask history.";
    return;
  }
  const snap = state.lastReconstructed[target.pane];
  if (!snap) return;
  const events = snap.history[target.pos] || [];
  const sideName = target.pane === "left" ? "Left" : "Right";
  const curStep = state.viewIdx > 0 && run.frames[state.viewIdx - 1] ? run.frames[state.viewIdx - 1].step : 0;

  let html = `<span class="insp-head">${sideName} | pos ${target.pos}</span>`;
  if (!events.length) {
    html += `<span>masked throughout</span>`;
  } else {
    events.forEach((ev, idx) => {
      if (idx > 0) html += `<span class="insp-arrow">-&gt;</span>`;
      const dim = ev.step > curStep ? ' style="opacity:0.45"' : "";
      const txt = ev.text !== null ? ` "${escHtml(ev.text.replaceAll("\n", "\\n"))}"` : "";
      if (ev.kind === "pinned") {
        html += `<span class="insp-chip insp-pin"${dim}>pinned${txt}</span>`;
      } else if (ev.kind === "unmask") {
        html += `<span class="insp-chip insp-unmask"${dim}>s${ev.step} unmasked${txt}</span>`;
      } else if (ev.kind === "remask") {
        html += `<span class="insp-chip insp-remask"${dim}>s${ev.step} remasked</span>`;
      } else if (ev.kind === "kept") {
        html += `<span class="insp-chip insp-kept"${dim}>s${ev.step} kept${txt}</span>`;
      } else {
        html += `<span class="insp-chip insp-revise"${dim}>s${ev.step} revised${txt}</span>`;
      }
    });
  }
  if (state.pinnedToken) {
    html += `<span style="margin-left:8px;color:var(--ink-muted)">(pinned; click again to release)</span>`;
  }
  box.innerHTML = html;
}

function collectRevisedTokens() {
  const out = [];
  if (!state.run) return out;
  const panes = state.run.meta.mode === "compare" ? ["right", "left"] : ["left"];
  for (const pane of panes) {
    const snap = state.lastReconstructed[pane];
    if (!snap) continue;
    for (let i = 0; i < snap.wordChanges.length; i++) {
      if (snap.wordChanges[i] >= 1) out.push({ pane, pos: i, edits: snap.wordChanges[i] });
    }
  }
  out.sort((a, b) => b.edits - a.edits || a.pos - b.pos);
  return out;
}

function renderViewAt(idx) {
  const run = state.run;
  if (!run) return;
  const maxIdx = run.frames.length;
  state.viewIdx = Math.max(0, Math.min(maxIdx, idx));

  const curFrame = state.viewIdx > 0 ? run.frames[state.viewIdx - 1] : null;
  const totalT = run.meta.steps;
  const stepNum = curFrame ? curFrame.step : 0;
  const tVal = curFrame ? curFrame.t : 1.0;

  $("tele-step").textContent = `${stepNum} / ${totalT}`;
  $("tele-t").textContent = tVal.toFixed(3);
  $("tele-source").textContent = run.sourceLabel;

  const slider = $("scrubber-range");
  slider.max = String(maxIdx);
  slider.value = String(state.viewIdx);
  $("scrubber-readout").textContent = `${stepNum} / ${totalT}`;

  const leftSnap = reconstructPane(run, "left", state.viewIdx);
  state.lastReconstructed.left = leftSnap;
  renderPaneDom("left", run, leftSnap);

  if (run.meta.mode === "compare") {
    const rightSnap = reconstructPane(run, "right", state.viewIdx);
    state.lastReconstructed.right = rightSnap;
    renderPaneDom("right", run, rightSnap);
  } else {
    state.lastReconstructed.right = null;
  }

  renderInspector();
}

function updateCanvasSelectionVisuals() {
  if (!state.run) return;
  renderViewAt(state.viewIdx);
}

/* ============================================================
 * Playback Controls
 * ============================================================ */
function stopPlayback() {
  state.playing = false;
  if (state.playTimer) {
    clearTimeout(state.playTimer);
    state.playTimer = null;
  }
  $("btn-play").textContent = "Play";
}

function scheduleNextPlaybackTick() {
  if (!state.playing || !state.run) return;
  const maxIdx = state.run.frames.length;
  if (state.viewIdx >= maxIdx) {
    stopPlayback();
    return;
  }
  const stepAdvance = state.speed === 10 ? 4 : state.speed === 3 ? 2 : 1;
  const delayMs = state.speed === 10 ? 22 : state.speed === 3 ? 34 : 58;
  state.playTimer = setTimeout(() => {
    renderViewAt(Math.min(maxIdx, state.viewIdx + stepAdvance));
    scheduleNextPlaybackTick();
  }, delayMs);
}

function togglePlayback() {
  if (!state.run || state.run.frames.length === 0) return;
  if (state.playing) {
    stopPlayback();
    return;
  }
  if (state.viewIdx >= state.run.frames.length) {
    renderViewAt(0);
  }
  state.playing = true;
  $("btn-play").textContent = "Pause";
  scheduleNextPlaybackTick();
}

/* ============================================================
 * Saved Replays & Live SSE Generation
 * ============================================================ */
function highlightActiveReplay(replayId) {
  document.querySelectorAll(".replay-item").forEach((elBtn) => {
    elBtn.classList.toggle("is-active", elBtn.dataset.replayId === replayId);
  });
}

async function loadReplay(replayId, autoPlay = false) {
  stopPlayback();
  setRailMessage("");
  try {
    const res = await fetch(`/api/replays/${encodeURIComponent(replayId)}`);
    if (!res.ok) {
      throw new Error(`Replay not found (${res.status})`);
    }
    const data = await res.json();
    state.pinnedToken = null;
    state.hoveredToken = null;
    state.revisedCursor = -1;

    syncRailFromMeta(data.meta);
    highlightActiveReplay(replayId);

    $("pane-left-title").textContent = formatPaneTitle("Left", data.meta.left);
    $("pane-right-title").textContent = formatPaneTitle("Right", data.meta.right);

    state.run = {
      sourceLabel: `Replay: ${data.title}`,
      replayId,
      meta: data.meta,
      fixedSet: new Set(data.fixed_positions || []),
      initialMap: new Map(data.initial_tokens || []),
      frames: data.frames || [],
      finalInfo: data.final || null,
      streaming: false,
    };

    initPaneCanvas("left", data.meta.length);
    if (data.meta.mode === "compare") {
      initPaneCanvas("right", data.meta.length);
    }

    if (autoPlay) {
      renderViewAt(0);
      togglePlayback();
    } else {
      renderViewAt(state.run.frames.length);
    }
  } catch (err) {
    setRailMessage(err.message || "Failed to load replay.");
  }
}

function buildRequestBody() {
  const mode = state.mode;
  const body = {
    mode,
    model: $("ctrl-model").value,
    length: Number($("ctrl-length").value),
    steps: Number($("ctrl-steps").value),
    seed: Number($("ctrl-seed").value),
    start_text: $("ctrl-start").value,
    end_text: $("ctrl-end").value,
    left: {
      sampler: $("left-sampler").value,
      eta: Number($("left-eta").value),
      nucleus_p: Number($("left-p").value),
      precision: $("left-precision").value,
    },
  };
  if (mode === "compare") {
    body.right = {
      sampler: $("right-sampler").value,
      eta: Number($("right-eta").value),
      nucleus_p: Number($("right-p").value),
      precision: $("right-precision").value,
    };
  }
  return body;
}

async function startLiveGeneration() {
  stopPlayback();
  setRailMessage("");
  highlightActiveReplay(null);

  const body = buildRequestBody();
  state.streamAbort = new AbortController();
  state.followLive = true;
  state.pinnedToken = null;
  state.hoveredToken = null;
  state.revisedCursor = -1;
  updateHardwarePill(true);

  try {
    const res = await fetch("/api/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: state.streamAbort.signal,
    });

    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const j = await res.json();
        if (j.detail) detail = j.detail;
      } catch (_) {}
      setRailMessage(detail);
      updateHardwarePill(false);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let lastRenderTs = 0;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replaceAll("\r\n", "\n");

      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const rawBlock = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        let evName = "message";
        let dataStr = "";
        for (const line of rawBlock.split("\n")) {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);

        if (evName === "init") {
          setMode(payload.meta.mode);
          $("pane-left-title").textContent = formatPaneTitle("Left", payload.meta.left);
          $("pane-right-title").textContent = formatPaneTitle("Right", payload.meta.right);
          state.run = {
            sourceLabel: `Live GPU (${payload.meta.model})`,
            replayId: null,
            meta: payload.meta,
            fixedSet: new Set(payload.fixed_positions || []),
            initialMap: new Map(payload.initial_tokens || []),
            frames: [],
            finalInfo: null,
            streaming: true,
          };
          initPaneCanvas("left", payload.meta.length);
          if (payload.meta.mode === "compare") {
            initPaneCanvas("right", payload.meta.length);
          }
          renderViewAt(0);
        } else if (evName === "step" && state.run) {
          state.run.frames.push(payload);
          const now = performance.now();
          if (state.followLive && (now - lastRenderTs > 32 || payload.step === state.run.meta.steps)) {
            renderViewAt(state.run.frames.length);
            lastRenderTs = now;
          } else {
            $("scrubber-range").max = String(state.run.frames.length);
          }
        } else if (evName === "done" && state.run) {
          state.run.streaming = false;
          state.run.finalInfo = payload.final || null;
          const suffix = payload.cancelled ? " (stopped)" : ` (${payload.elapsed_s}s)`;
          state.run.sourceLabel = `Live GPU (${state.run.meta.model})${suffix}`;
          renderViewAt(state.followLive ? state.run.frames.length : state.viewIdx);
        } else if (evName === "error") {
          setRailMessage(`GPU error: ${payload.message}`);
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      setRailMessage(err.message || "Stream interrupted.");
    }
  } finally {
    if (state.run) state.run.streaming = false;
    state.streamAbort = null;
    updateHardwarePill(false);
  }
}

async function stopLiveGeneration() {
  try {
    await fetch("/api/stop", { method: "POST" });
  } catch (_) {}
}

/* ============================================================
 * Results Loading
 * ============================================================ */
async function loadResults() {
  try {
    const res = await fetch("/api/results");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.results = await res.json();
    $("results-source-badge").textContent =
      state.results.source === "live_runs" ? "Source: live runs/" : "Source: offline snapshot";
    renderTable1(state.results, state.table1Metric);
    renderMatchedEntropy(state.results, state.matchedMetric);
    renderDiagnostic(state.results);
    renderTinyStories(state.results);
  } catch (err) {
    $("results-source-badge").textContent = `Results unavailable (${err.message})`;
  }
}

/* ============================================================
 * Event Binding & Boot
 * ============================================================ */
function bindTokenInteractions(pane) {
  const canvas = $(`pane-${pane}-canvas`);
  canvas.addEventListener("mouseover", (ev) => {
    const tokEl = ev.target.closest(".tok");
    if (!tokEl || state.pinnedToken) return;
    const pos = Number(tokEl.dataset.pos);
    if (state.hoveredToken?.pane === pane && state.hoveredToken?.pos === pos) return;
    state.hoveredToken = { pane, pos };
    renderInspector();
  });
  canvas.addEventListener("mouseleave", () => {
    if (state.pinnedToken) return;
    state.hoveredToken = null;
    renderInspector();
  });
  canvas.addEventListener("click", (ev) => {
    const tokEl = ev.target.closest(".tok");
    if (!tokEl) return;
    const pos = Number(tokEl.dataset.pos);
    if (state.pinnedToken && state.pinnedToken.pane === pane && state.pinnedToken.pos === pos) {
      state.pinnedToken = null;
    } else {
      state.pinnedToken = { pane, pos };
    }
    updateCanvasSelectionVisuals();
  });
}

function bindControls() {
  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });
  $("ctrl-model").addEventListener("change", () => syncModelLengths());
  $("left-sampler").addEventListener("change", () => syncEtaControl("left"));
  $("right-sampler").addEventListener("change", () => syncEtaControl("right"));
  $("btn-clear-prompts").addEventListener("click", () => {
    $("ctrl-start").value = "";
    $("ctrl-end").value = "";
  });

  $("btn-generate").addEventListener("click", startLiveGeneration);
  $("btn-stop").addEventListener("click", stopLiveGeneration);

  $("btn-first").addEventListener("click", () => {
    stopPlayback();
    state.followLive = false;
    renderViewAt(0);
  });
  $("btn-prev").addEventListener("click", () => {
    stopPlayback();
    state.followLive = false;
    renderViewAt(state.viewIdx - 1);
  });
  $("btn-play").addEventListener("click", togglePlayback);
  $("btn-next").addEventListener("click", () => {
    stopPlayback();
    state.followLive = false;
    renderViewAt(state.viewIdx + 1);
  });
  $("btn-last").addEventListener("click", () => {
    stopPlayback();
    state.followLive = true;
    if (state.run) renderViewAt(state.run.frames.length);
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speed = Number(btn.dataset.speed);
      document.querySelectorAll(".speed-btn").forEach((b) => {
        b.classList.toggle("is-active", Number(b.dataset.speed) === state.speed);
      });
    });
  });

  $("scrubber-range").addEventListener("input", (ev) => {
    stopPlayback();
    const val = Number(ev.target.value);
    if (state.run) {
      state.followLive = val >= state.run.frames.length;
    }
    renderViewAt(val);
  });

  $("btn-next-revised").addEventListener("click", () => {
    const list = collectRevisedTokens();
    if (!list.length) return;
    state.revisedCursor = (state.revisedCursor + 1) % list.length;
    const item = list[state.revisedCursor];
    state.pinnedToken = { pane: item.pane, pos: item.pos };
    updateCanvasSelectionVisuals();
    const node = state.domCache[item.pane]?.nodes?.[item.pos];
    if (node) node.scrollIntoView({ block: "nearest", behavior: "smooth" });
  });

  bindTokenInteractions("left");
  bindTokenInteractions("right");

  window.addEventListener("keydown", (ev) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (!$("view-sampler").classList.contains("is-active")) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      togglePlayback();
    } else if (ev.code === "ArrowLeft") {
      ev.preventDefault();
      stopPlayback();
      renderViewAt(state.viewIdx - 1);
    } else if (ev.code === "ArrowRight") {
      ev.preventDefault();
      stopPlayback();
      renderViewAt(state.viewIdx + 1);
    } else if (ev.code === "Home") {
      ev.preventDefault();
      stopPlayback();
      renderViewAt(0);
    } else if (ev.code === "End" && state.run) {
      ev.preventDefault();
      stopPlayback();
      renderViewAt(state.run.frames.length);
    }
  });
}

async function boot() {
  initTabs();
  bindControls();
  syncEtaControl("left");
  syncEtaControl("right");

  try {
    const res = await fetch("/api/status");
    state.status = await res.json();
    updateHardwarePill(Boolean(state.status.busy));
    syncModelLengths();

    const listEl = $("replay-list");
    const replays = state.status.replays || [];
    if (!replays.length) {
      listEl.innerHTML = `<div class="canvas-empty">No saved replays found. Run <code>python demo.py --record-replays</code>.</div>`;
    } else {
      listEl.innerHTML = "";
      for (const rp of replays) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "replay-item";
        btn.dataset.replayId = rp.id;
        btn.innerHTML =
          `<span class="replay-title">${escHtml(rp.title)}</span>` +
          `<span class="replay-sub">${escHtml(rp.subtitle || "")}</span>`;
        btn.addEventListener("click", () => loadReplay(rp.id, false));
        listEl.appendChild(btn);
      }
      // Load the first saved replay so the stage opens with real data immediately.
      await loadReplay(replays[0].id, false);
    }
  } catch (err) {
    setRailMessage(`Could not connect to server: ${err.message}`);
  }

  // Preload results in the background so switching tabs is instant.
  loadResults();
}

boot();
