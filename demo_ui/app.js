import {
  renderDiagnostic,
  renderDynamicsChart,
  renderMatchedEntropy,
  renderTable1,
  renderTinyStories,
  renderTuning,
} from "./charts.js";

const ETA_SAMPLERS = new Set(["remdm-cap", "remdm-loop", "remdm-rescale", "remdm-repredict"]);
const SCHED_SAMPLERS = new Set(["remdm-loop", "remdm-rescale", "remdm-repredict"]);
const DEFAULT_ETA = {
  "remdm-cap": 0.04,
  "remdm-loop": 0.02,
  "remdm-rescale": 0.1,
  "remdm-repredict": 0.02,
};
const SAMPLER_LABELS = {
  mdlm: "MDLM",
  "remdm-cap": "ReMDM-cap",
  "remdm-loop": "ReMDM-loop",
  fb: "Forward-Backward (FB)",
  "remdm-conf": "ReMDM-conf",
  "remdm-rescale": "ReMDM-rescale",
  "remdm-repredict": "ReMDM-repredict",
  ar: "AR (left-to-right)",
};
const EOS_GLYPH = "\u00b6";

const PRESETS = {
  "mdlm-vs-loop": {
    mode: "compare",
    model: "mdlm-owt",
    rightModel: "",
    length: 256,
    steps: 256,
    seed: 42,
    start_text: "Researchers studying discrete diffusion models noticed that",
    end_text: "",
    left: { sampler: "mdlm", eta: 0.0, nucleus_p: 0.9, precision: "fp64" },
    right: {
      sampler: "remdm-loop",
      eta: 0.02,
      nucleus_p: 0.9,
      precision: "fp64",
      t_on: 0.55,
      t_off: 0.05,
      alpha_on: 0.9,
    },
  },
  "fp64-vs-bf16": {
    mode: "compare",
    model: "mdlm-owt",
    rightModel: "",
    length: 256,
    steps: 128,
    seed: 12,
    start_text: "",
    end_text: "",
    left: { sampler: "mdlm", eta: 0.0, nucleus_p: 0.9, precision: "fp64" },
    right: { sampler: "mdlm", eta: 0.0, nucleus_p: 0.9, precision: "bf16-official" },
  },
  "cont-vs-nocarry": {
    mode: "compare",
    model: "ts_cont",
    rightModel: "ts_disc_nocarry",
    length: 256,
    steps: 256,
    seed: 7,
    start_text: "Once upon a time, a curious little fox",
    end_text: "",
    left: { sampler: "remdm-cap", eta: 0.04, nucleus_p: 0.9, precision: "fp64" },
    right: { sampler: "remdm-cap", eta: 0.04, nucleus_p: 0.9, precision: "fp64" },
  },
  "middle-infill": {
    mode: "compare",
    model: "ts_cont",
    rightModel: "",
    length: 256,
    steps: 256,
    seed: 7,
    start_text: "Once upon a time, a curious little fox found a bright blue key beside the river.",
    end_text: "From that day on, the fox and the little bird shared every adventure in the woods.",
    left: { sampler: "mdlm", eta: 0.0, nucleus_p: 0.9, precision: "fp64" },
    right: { sampler: "remdm-cap", eta: 0.04, nucleus_p: 0.9, precision: "fp64" },
  },
  "owt-diff-vs-ar": {
    mode: "compare",
    model: "mdlm-owt",
    rightModel: "gpt2-ar",
    length: 256,
    steps: 128,
    seed: 42,
    start_text: "Researchers studying discrete diffusion models noticed that",
    end_text: "",
    left: {
      sampler: "remdm-loop",
      eta: 0.02,
      nucleus_p: 0.9,
      precision: "fp64",
      t_on: 0.55,
      t_off: 0.05,
      alpha_on: 0.9,
    },
    right: { sampler: "ar", eta: 0.0, nucleus_p: 0.9, precision: "fp64" },
  },
  "ts-diff-vs-ar": {
    mode: "compare",
    model: "ts_cont",
    rightModel: "ts-ar",
    length: 256,
    steps: 128,
    seed: 7,
    start_text: "Once upon a time, a curious little fox",
    end_text: "",
    left: { sampler: "remdm-cap", eta: 0.04, nucleus_p: 0.9, precision: "fp64" },
    right: { sampler: "ar", eta: 0.0, nucleus_p: 0.9, precision: "fp64" },
  },
};

const state = {
  status: null,
  results: null,
  table1Metric: "mauve",
  matchedMetric: "mauve",
  tuningMetric: "gen_ppl",
  tuningSort: { key: "gen_ppl_mean", dir: "asc" },
  mode: "compare",
  busy: false,
  budgetOk: true,
  budgetTimer: null,
  budgetSeq: 0,
  run: null,           // { sourceLabel, replayId, meta, fixedSet, initialMap, rightFixedSet, rightInitialMap, frames, finalInfo, streaming }
  viewIdx: 0,          // 0..frames.length
  followLive: true,
  playing: false,
  speed: 3,
  playTimer: null,
  streamAbort: null,
  busyPollTimer: null,
  stopForceTimer: null,
  stopping: false,
  hoveredToken: null,  // { pane, pos }
  pinnedToken: null,   // { pane, pos }
  revisedCursor: -1,
  lowestConfCursor: -1,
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
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function prefersReducedMotion() {
  return Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
}

function setRailMessage(msg = "") {
  $("rail-message").textContent = msg;
}

/* ============================================================
 * Navigation & ARIA Tablists
 * ============================================================ */
function activateMainTab(target, focusTab = false) {
  document.querySelectorAll(".nav-tab").forEach((b) => {
    const active = b.dataset.tab === target;
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-selected", String(active));
    b.setAttribute("tabindex", active ? "0" : "-1");
    if (active && focusTab) b.focus();
  });
  $("view-sampler").classList.toggle("is-active", target === "sampler");
  $("view-results").classList.toggle("is-active", target === "results");
  if (target === "results" && !state.results) {
    loadResults();
  }
}

function activateSubtab(target, focusTab = false) {
  document.querySelectorAll(".subtab-btn").forEach((b) => {
    const active = b.dataset.subtab === target;
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-selected", String(active));
    b.setAttribute("tabindex", active ? "0" : "-1");
    if (active && focusTab) b.focus();
  });
  document.querySelectorAll(".subtab-panel").forEach((panel) => {
    panel.classList.toggle("is-active", panel.id === `subtab-${target}`);
  });
}

function bindTablistKeyboard(containerSelector, tabSelector, onActivate) {
  const nav = document.querySelector(containerSelector);
  if (!nav) return;
  nav.addEventListener("keydown", (ev) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(ev.key)) return;
    const tabs = [...nav.querySelectorAll(tabSelector)].filter((b) => !b.hidden);
    if (!tabs.length) return;
    const cur = tabs.indexOf(document.activeElement);
    if (cur === -1) return;
    ev.preventDefault();
    let next = cur;
    if (ev.key === "ArrowRight") next = (cur + 1) % tabs.length;
    else if (ev.key === "ArrowLeft") next = (cur - 1 + tabs.length) % tabs.length;
    else if (ev.key === "Home") next = 0;
    else if (ev.key === "End") next = tabs.length - 1;
    onActivate(tabs[next]);
  });
}

function syncPressedGroup(container, matchFn) {
  if (!container) return;
  container.querySelectorAll("button").forEach((b) => {
    const active = Boolean(matchFn(b));
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-pressed", String(active));
  });
}

function renderTuningTab() {
  if (!state.results?.tuning) return;
  renderTuning(state.results, state.tuningMetric, state.tuningSort, (nextSort) => {
    state.tuningSort = nextSort;
    renderTuningTab();
  });
}

function initTabs() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => activateMainTab(btn.dataset.tab, false));
  });
  bindTablistKeyboard(".topbar-nav", ".nav-tab", (btn) => activateMainTab(btn.dataset.tab, true));

  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateSubtab(btn.dataset.subtab, false));
  });
  bindTablistKeyboard(".subtab-nav", ".subtab-btn", (btn) => activateSubtab(btn.dataset.subtab, true));

  const t1Group = $("table1-metric-toggle");
  t1Group?.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.table1Metric = btn.dataset.metric;
      syncPressedGroup(t1Group, (b) => b.dataset.metric === state.table1Metric);
      if (state.results) renderTable1(state.results, state.table1Metric);
    });
  });

  const matchedGroup = $("matched-metric-toggle");
  matchedGroup?.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.matchedMetric = btn.dataset.metric;
      syncPressedGroup(matchedGroup, (b) => b.dataset.metric === state.matchedMetric);
      if (state.results) renderMatchedEntropy(state.results, state.matchedMetric);
    });
  });

  const tuningGroup = $("tuning-metric-toggle");
  tuningGroup?.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.tuningMetric = btn.dataset.metric;
      syncPressedGroup(tuningGroup, (b) => b.dataset.metric === state.tuningMetric);
      renderTuningTab();
    });
  });
}

/* ============================================================
 * Controls, Checkpoints, Presets & Tokenizer Budget
 * ============================================================ */
function getEffectiveModelId(side) {
  if (side === "right" && state.mode === "compare") {
    return $("right-model")?.value || $("ctrl-model")?.value || "";
  }
  return $("ctrl-model")?.value || "";
}

function isArModel(modelId) {
  return state.status?.models?.[modelId]?.paradigm === "ar";
}

function specParadigm(spec) {
  if (spec?.paradigm === "ar") return "ar";
  if (spec?.paradigm === "diffusion") return "diffusion";
  return "";
}

function paradigmBadgeHtml(spec) {
  const paradigm = specParadigm(spec);
  if (!paradigm) return "";
  const cls = paradigm === "ar" ? "is-ar" : "is-diffusion";
  const label = paradigm === "ar" ? "AR" : "Diffusion";
  const title =
    paradigm === "ar"
      ? "Autoregressive: left-to-right decoding, no remasking"
      : "Diffusion: iterative unmasking with remasking";
  return `<span class="paradigm-badge ${cls}" title="${escHtml(title)}">${label}</span>`;
}

function populateSelectorsFromStatus() {
  if (!state.status) return;
  const models = state.status.models || {};
  const entries = Object.entries(models);

  if (entries.length) {
    const leftSel = $("ctrl-model");
    const rightSel = $("right-model");
    const prevLeft = leftSel.value;
    const prevRight = rightSel.value;

    const optionHtml = ([id, spec]) => {
      const suffix = spec.available === false ? " (unavailable)" : "";
      return `<option value="${escHtml(id)}">${escHtml((spec.label || id) + suffix)}</option>`;
    };
    const modelGroups = [
      { label: "Diffusion (MDLM)", items: entries.filter(([, spec]) => spec?.paradigm !== "ar") },
      { label: "Autoregressive (AR)", items: entries.filter(([, spec]) => spec?.paradigm === "ar") },
    ].filter((g) => g.items.length > 0);
    const groupedHtml = modelGroups
      .map((g) => `<optgroup label="${escHtml(g.label)}">${g.items.map(optionHtml).join("")}</optgroup>`)
      .join("");

    leftSel.innerHTML = groupedHtml;
    if (models[prevLeft]) {
      leftSel.value = prevLeft;
    } else {
      const firstAvail = entries.find(([, s]) => s.available !== false);
      leftSel.value = firstAvail ? firstAvail[0] : entries[0][0];
    }

    rightSel.innerHTML = `<option value="">Same as left</option>` + groupedHtml;
    rightSel.value = prevRight && models[prevRight] ? prevRight : "";
  }

  const samplers = Array.isArray(state.status.samplers) ? state.status.samplers : null;
  if (samplers && samplers.length) {
    // "ar" is not a free sampler choice: syncPaneParadigm() injects it only for AR checkpoints.
    const baseSamplers = samplers.filter((s) => s !== "ar");
    for (const side of ["left", "right"]) {
      const sel = $(`${side}-sampler`);
      const prev = sel.value;
      sel.innerHTML = baseSamplers
        .map((s) => `<option value="${escHtml(s)}">${escHtml(SAMPLER_LABELS[s] || s)}</option>`)
        .join("");
      if (baseSamplers.includes(prev)) sel.value = prev;
    }
  }

  const precisions = Array.isArray(state.status.precisions) ? state.status.precisions : null;
  if (precisions && precisions.length) {
    for (const side of ["left", "right"]) {
      const sel = $(`${side}-precision`);
      const prev = sel.value;
      sel.innerHTML = precisions
        .map((p) => `<option value="${escHtml(p)}">${escHtml(p)}</option>`)
        .join("");
      if (precisions.includes(prev)) sel.value = prev;
    }
  }

  syncPresetAvailability();
  syncPaneParadigm("left");
  syncPaneParadigm("right");
  updateModelMeta();
  syncArSuffixNotice();
}

function syncPresetAvailability() {
  const models = state.status?.models || {};
  document.querySelectorAll("#preset-list .preset-btn").forEach((btn) => {
    const preset = PRESETS[btn.dataset.preset];
    if (!preset) return;
    const needed = [preset.model, preset.rightModel].filter(Boolean);
    const missing = needed.filter((id) => !models[id] || models[id].available === false);
    btn.disabled = missing.length > 0;
    btn.title = missing.length > 0 ? `Requires checkpoint: ${missing.join(", ")}` : "";
  });
}

function formatSpecLine(id, spec) {
  if (!spec) return id;
  const parts = [];
  if (spec.params) parts.push(spec.params);
  if (spec.objective) parts.push(spec.objective);
  if (Number.isFinite(spec.step)) parts.push(`step ${Number(spec.step).toLocaleString()}`);
  else if (spec.cached) parts.push("cached");
  return parts.join(" · ");
}

function updateModelMeta() {
  const el = $("model-meta");
  if (!el) return;
  const models = state.status?.models || {};
  const leftId = $("ctrl-model").value;
  const leftSpec = models[leftId];
  const rightId = state.mode === "compare" ? $("right-model").value : "";
  const rightSpec = rightId ? models[rightId] : null;

  if (!leftSpec) {
    el.textContent = "";
    updateGenerateButton();
    return;
  }

  let html = `${paradigmBadgeHtml(leftSpec)}${escHtml(formatSpecLine(leftId, leftSpec))}`;
  if (leftSpec.available === false) {
    const reason = leftSpec.unavailable_reason || "checkpoint missing";
    html += ` <span class="meta-unavailable">(${escHtml(reason)})</span>`;
  }
  if (rightSpec && rightId !== leftId) {
    html += `<br>Right: ${paradigmBadgeHtml(rightSpec)}${escHtml(formatSpecLine(rightId, rightSpec))}`;
    if (rightSpec.available === false) {
      const reason = rightSpec.unavailable_reason || "checkpoint missing";
      html += ` <span class="meta-unavailable">(${escHtml(reason)})</span>`;
    }
  }
  el.innerHTML = html;
  updateGenerateButton();
}

function setMode(mode, opts = {}) {
  const skipBudgetCheck = Boolean(opts.skipBudgetCheck);
  state.mode = mode;
  document.querySelectorAll("[data-mode]").forEach((b) => {
    const active = b.dataset.mode === mode;
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-pressed", String(active));
  });
  $("pane-ctrl-right").hidden = mode !== "compare";
  $("panes-grid").classList.toggle("is-compare", mode === "compare");
  syncPaneParadigm("left");
  syncPaneParadigm("right");
  syncModelLengths();
  updateModelMeta();
  syncArSuffixNotice();
  if (!skipBudgetCheck) {
    scheduleBudgetCheck();
  }
}

function syncModelLengths(preserveLength = null) {
  const models = state.status?.models || {};
  const leftId = $("ctrl-model").value;
  const leftSpec = models[leftId];
  let lengths = leftSpec?.lengths ? [...leftSpec.lengths] : leftId.startsWith("ts_") ? [256] : [256, 512, 1024];

  if (state.mode === "compare") {
    const rightId = $("right-model")?.value;
    const rightSpec = rightId ? models[rightId] : null;
    if (rightSpec?.lengths) {
      const common = lengths.filter((L) => rightSpec.lengths.includes(L));
      if (common.length) lengths = common;
    }
  }

  const sel = $("ctrl-length");
  const cur = preserveLength ?? Number(sel.value);
  sel.innerHTML = lengths.map((L) => {
    const n = Number(L);
    return `<option value="${escHtml(n)}">${escHtml(n)}</option>`;
  }).join("");
  if (lengths.includes(cur)) {
    sel.value = String(cur);
  } else {
    sel.value = String(lengths[0]);
  }
}

function syncEtaControl(side) {
  const sel = $(`${side}-sampler`);
  const sampler = sel ? sel.value : "";
  const prevSampler = sel?.dataset.prevSampler || "";
  if (sel) sel.dataset.prevSampler = sampler;

  const isAr = sampler === "ar";
  const etaInput = $(`${side}-eta`);
  const usesEta = !isAr && ETA_SAMPLERS.has(sampler);
  etaInput.disabled = !usesEta;
  if (!usesEta) {
    etaInput.value = "0.00";
  } else {
    const cur = Number(etaInput.value);
    const prevDefault = prevSampler ? DEFAULT_ETA[prevSampler] : undefined;
    const isPrevDefault = prevDefault !== undefined && Math.abs(cur - prevDefault) < 1e-6;
    if (!Number.isFinite(cur) || cur <= 0 || cur > 1 || (prevSampler && prevSampler !== sampler && isPrevDefault)) {
      etaInput.value = (DEFAULT_ETA[sampler] ?? 0.04).toFixed(2);
    }
  }

  const schedEl = $(`${side}-sched`);
  if (schedEl) {
    const usesSched = !isAr && SCHED_SAMPLERS.has(sampler);
    schedEl.hidden = !usesSched;
    if (!usesSched) schedEl.open = false;
  }
  const repRow = $(`${side}-repredict-row`);
  if (repRow) {
    repRow.hidden = isAr || sampler !== "remdm-repredict";
  }

  // AR still uses nucleus sampling and a numeric precision, so those stay editable.
  const pInput = $(`${side}-p`);
  if (pInput) pInput.disabled = false;
  const precSel = $(`${side}-precision`);
  if (precSel) precSel.disabled = false;
}

function syncPaneParadigm(side) {
  const sel = $(`${side}-sampler`);
  if (!sel) return;
  const ar = isArModel(getEffectiveModelId(side));
  let arOpt = [...sel.options].find((o) => o.value === "ar") || null;

  if (ar) {
    if (!arOpt) {
      arOpt = document.createElement("option");
      arOpt.value = "ar";
      arOpt.textContent = "Autoregressive (left-to-right)";
      sel.appendChild(arOpt);
    }
    if (sel.value !== "ar") {
      if (sel.value) sel.dataset.lastDiffSampler = sel.value;
      sel.value = "ar";
    }
    sel.disabled = true;
    sel.title = "Autoregressive models decode left-to-right (no diffusion remasking)";
  } else {
    if (arOpt) arOpt.remove();
    sel.disabled = false;
    sel.removeAttribute("title");
    if (!sel.value || sel.value === "ar") {
      const fallback = side === "right" ? "remdm-cap" : "mdlm";
      const want = sel.dataset.lastDiffSampler || fallback;
      const has = [...sel.options].some((o) => o.value === want);
      sel.value = has ? want : sel.options[0]?.value || "";
    }
  }
  syncEtaControl(side);
}

function syncArSuffixNotice() {
  const note = $("ar-suffix-note");
  if (!note) return;
  const endText = ($("ctrl-end")?.value || "").trim();
  const compare = state.mode === "compare";
  const leftAr = isArModel(getEffectiveModelId("left"));
  const rightAr = compare ? isArModel(getEffectiveModelId("right")) : false;
  const anyAr = leftAr || rightAr;
  const allAr = leftAr && (!compare || rightAr);

  let msg = "";
  if (endText && anyAr) {
    msg = allAr
      ? "Autoregressive models generate left-to-right only \u2014 ending text is ignored."
      : "Ending text pins the Diffusion pane for middle infilling; the AR pane generates left-to-right from Start text only.";
  }
  note.textContent = msg;
  note.hidden = !msg;
}

function syncPaneControls(side, paneMeta) {
  if (!paneMeta) return;
  const sel = $(`${side}-sampler`);
  if (paneMeta.sampler && [...sel.options].some((o) => o.value === paneMeta.sampler)) {
    sel.value = paneMeta.sampler;
    sel.dataset.prevSampler = paneMeta.sampler;
  }
  $(`${side}-eta`).value = Number(paneMeta.eta ?? 0).toFixed(2);
  $(`${side}-p`).value = Number(paneMeta.nucleus_p ?? 0.9).toFixed(2);
  const precSel = $(`${side}-precision`);
  if (paneMeta.precision && [...precSel.options].some((o) => o.value === paneMeta.precision)) {
    precSel.value = paneMeta.precision;
  }
  if (paneMeta.t_on !== undefined) $(`${side}-t-on`).value = Number(paneMeta.t_on).toFixed(2);
  if (paneMeta.t_off !== undefined) $(`${side}-t-off`).value = Number(paneMeta.t_off).toFixed(2);
  if (paneMeta.alpha_on !== undefined) $(`${side}-alpha-on`).value = Number(paneMeta.alpha_on).toFixed(2);
  if (paneMeta.repredict_every !== undefined) $(`${side}-repredict-every`).value = String(paneMeta.repredict_every);
  if (paneMeta.repredict_frac !== undefined) $(`${side}-repredict-frac`).value = Number(paneMeta.repredict_frac).toFixed(2);
  if (paneMeta.repredict_temp !== undefined) $(`${side}-repredict-temp`).value = Number(paneMeta.repredict_temp).toFixed(2);
  syncEtaControl(side);
}

function syncRailFromMeta(meta) {
  if (!meta) return;
  setMode(meta.mode || "compare");
  const leftModel = meta.left?.model || meta.model;
  const rightModel = meta.right?.model || "";
  if (leftModel && [...$("ctrl-model").options].some((o) => o.value === leftModel)) {
    $("ctrl-model").value = leftModel;
  }
  if ($("right-model")) {
    if (rightModel && rightModel !== leftModel && [...$("right-model").options].some((o) => o.value === rightModel)) {
      $("right-model").value = rightModel;
    } else {
      $("right-model").value = "";
    }
  }
  syncModelLengths(meta.length);
  if (meta.steps) $("ctrl-steps").value = String(meta.steps);
  if (meta.seed !== undefined) $("ctrl-seed").value = String(meta.seed);
  $("ctrl-start").value = meta.start_text || "";
  $("ctrl-end").value = meta.end_text || "";
  syncPaneControls("left", meta.left);
  syncPaneControls("right", meta.right);
  syncPaneParadigm("left");
  syncPaneParadigm("right");
  updateModelMeta();
  syncArSuffixNotice();
  scheduleBudgetCheck();
}

function applyPreset(presetId) {
  const preset = PRESETS[presetId];
  if (!preset) return;
  highlightActiveReplay(null);
  setRailMessage("");
  syncRailFromMeta({
    mode: preset.mode,
    model: preset.model,
    length: preset.length,
    steps: preset.steps,
    seed: preset.seed,
    start_text: preset.start_text,
    end_text: preset.end_text,
    left: { ...preset.left, model: preset.model },
    right: { ...preset.right, model: preset.rightModel || preset.model },
  });
}

function scheduleBudgetCheck() {
  if (state.budgetTimer) clearTimeout(state.budgetTimer);
  const startText = $("ctrl-start").value.trim();
  const endText = $("ctrl-end").value.trim();
  const lineEl = $("budget-line");
  if (!startText && !endText) {
    state.budgetSeq += 1;
    state.budgetOk = true;
    if (lineEl) {
      lineEl.textContent = "";
      lineEl.classList.remove("is-over");
    }
    updateGenerateButton();
    return;
  }
  state.budgetTimer = setTimeout(() => checkTokenBudget(), 180);
}

async function checkTokenBudget() {
  const lineEl = $("budget-line");
  const startText = $("ctrl-start").value;
  const endText = $("ctrl-end").value;
  if (!startText.trim() && !endText.trim()) {
    state.budgetOk = true;
    if (lineEl) {
      lineEl.textContent = "";
      lineEl.classList.remove("is-over");
    }
    updateGenerateButton();
    return;
  }

  const seq = ++state.budgetSeq;
  const leftModel = $("ctrl-model").value;
  const rightModel = state.mode === "compare" ? $("right-model").value : "";
  const length = Number($("ctrl-length").value) || 256;
  const modelsToCheck = rightModel && rightModel !== leftModel ? [leftModel, rightModel] : [leftModel];

  try {
    const responses = await Promise.all(
      modelsToCheck.map(async (model) => {
        const res = await fetch("/api/tokenize_budget", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model, length, start_text: startText, end_text: endText }),
        });
        if (!res.ok) {
          let detail = `Budget check failed (${res.status})`;
          try {
            const j = await res.json();
            if (j.detail) detail = j.detail;
          } catch (_) {}
          return { ok: true, unavailable: true, model, message: detail };
        }
        return res.json();
      })
    );
    if (seq !== state.budgetSeq) return;

    const failed = responses.find((r) => r.ok === false);
    const chosen = failed || responses.reduce((a, b) => ((b.used ?? 0) > (a.used ?? 0) ? b : a), responses[0]);
    state.budgetOk = !failed;
    if (lineEl) {
      lineEl.classList.toggle("is-over", Boolean(failed));
      if (chosen.unavailable) {
        lineEl.textContent = "";
      } else if (failed) {
        lineEl.textContent = chosen.message;
      } else {
        const prefix = modelsToCheck.length > 1 ? `${chosen.model}: ` : "";
        const arNote = responses.some((r) => r.ar_suffix_ignored) ? " · end ignored (AR)" : "";
        lineEl.textContent = `${prefix}${chosen.used} / ${chosen.max_allowed} prompt tokens (${chosen.start_tokens} start, ${chosen.end_tokens} end)${arNote}`;
      }
    }
    updateGenerateButton();
  } catch (_) {
    if (seq !== state.budgetSeq) return;
    state.budgetOk = true;
    updateGenerateButton();
  }
}

function paneParadigm(paneMeta) {
  if (!paneMeta) return "";
  if (paneMeta.paradigm === "ar" || paneMeta.sampler === "ar") return "ar";
  if (paneMeta.paradigm === "diffusion") return "diffusion";
  if (paneMeta.model && isArModel(paneMeta.model)) return "ar";
  return paneMeta.sampler ? "diffusion" : "";
}

function formatPaneTitle(sideLabel, paneMeta, meta = null) {
  if (!paneMeta) return sideLabel;
  const parts = [];
  const leftModel = meta?.left?.model || meta?.model;
  const rightModel = meta?.right?.model || meta?.model;
  if (meta?.mode === "compare" && leftModel && rightModel && leftModel !== rightModel && paneMeta.model) {
    parts.push(paneMeta.model);
  }
  if (paneParadigm(paneMeta) === "ar") {
    // AR has no sampler choice and no eta: show the paradigm instead of a raw sampler id.
    parts.push("AR");
  } else {
    if (paneMeta.sampler) parts.push(paneMeta.sampler);
    if (ETA_SAMPLERS.has(paneMeta.sampler)) {
      parts.push(`η=${Number(paneMeta.eta)}`);
    }
  }
  const p = Number(paneMeta.nucleus_p);
  if (Number.isFinite(p)) parts.push(`p=${p}`);
  if (paneMeta.precision) {
    parts.push(paneMeta.precision === "bf16-official" ? "bf16" : paneMeta.precision);
  }
  return `${sideLabel}: ${parts.join(" · ")}`;
}

function updatePaneHeaders(meta) {
  if (!meta) return;
  for (const [side, label] of [["left", "Left"], ["right", "Right"]]) {
    const paneMeta = meta[side];
    const titleEl = $(`pane-${side}-title`);
    if (titleEl) titleEl.textContent = formatPaneTitle(label, paneMeta, meta);

    const badge = $(`pane-${side}-paradigm`);
    if (badge) {
      const paradigm = paneParadigm(paneMeta);
      if (paradigm) {
        badge.textContent = paradigm === "ar" ? "AR" : "Diffusion";
        badge.className = `paradigm-badge ${paradigm === "ar" ? "is-ar" : "is-diffusion"}`;
        badge.title =
          paradigm === "ar"
            ? "Autoregressive: left-to-right decoding, no remasking"
            : "Diffusion: iterative unmasking with remasking";
        badge.hidden = false;
      } else {
        badge.textContent = "";
        badge.hidden = true;
      }
    }

    const tag = $(`pane-${side}-prefix-tag`);
    if (tag) tag.hidden = !(paneMeta && paneMeta.ar_suffix_ignored);
  }
}

function updateGenerateButton() {
  const genBtn = $("btn-generate");
  const stopBtn = $("btn-stop");
  const isRunning = state.busy || Boolean(state.streamAbort);
  if (stopBtn) stopBtn.disabled = !isRunning;
  if (!genBtn) return;
  if (!state.status) {
    genBtn.disabled = true;
    return;
  }
  const models = state.status.models || {};
  const leftModel = $("ctrl-model")?.value;
  const rightModel = state.mode === "compare" ? $("right-model")?.value || leftModel : null;
  const leftAvail = models[leftModel]?.available !== false;
  const rightAvail = rightModel ? models[rightModel]?.available !== false : true;

  if (!state.status.gpu_mode) {
    genBtn.disabled = true;
    genBtn.title = "Live GPU sampling is disabled (--no-gpu or no CUDA). Load a Saved Replay instead.";
  } else if (isRunning) {
    genBtn.disabled = true;
    genBtn.title = "Generation in progress.";
  } else if (!state.budgetOk) {
    genBtn.disabled = true;
    genBtn.title = "Prompt exceeds the token budget for the chosen sequence length.";
  } else if (!leftAvail || !rightAvail) {
    genBtn.disabled = true;
    const bad = !leftAvail ? leftModel : rightModel;
    genBtn.title = `Selected checkpoint '${bad}' is unavailable.`;
  } else {
    genBtn.disabled = false;
    genBtn.title = "";
  }
}

function stopBusyPoll() {
  if (state.busyPollTimer) {
    clearTimeout(state.busyPollTimer);
    state.busyPollTimer = null;
  }
}

function startBusyPoll(intervalMs = 1500) {
  stopBusyPoll();
  state.busyPollTimer = setTimeout(async () => {
    state.busyPollTimer = null;
    if (!state.busy || state.streamAbort) return;
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      if (res.ok) {
        const st = await res.json();
        if (state.status) state.status.busy = Boolean(st.busy);
        if (!st.busy) {
          const curMsg = $("rail-message")?.textContent || "";
          if (curMsg.includes("already running") || curMsg.startsWith("Stopping")) {
            setRailMessage("");
          }
          updateHardwarePill(false);
          return;
        }
      }
    } catch (_) {}
    if (state.busy && !state.streamAbort) {
      startBusyPoll(Math.min(intervalMs, 1500));
    }
  }, intervalMs);
}

function updateHardwarePill(busy = false) {
  state.busy = Boolean(busy);
  if (!state.busy) {
    stopBusyPoll();
  } else if (!state.streamAbort) {
    startBusyPoll(1500);
  }
  const pill = $("hw-pill");
  const text = $("hw-pill-text");
  if (state.status && pill && text) {
    pill.classList.toggle("is-live", Boolean(state.status.gpu_mode));
    pill.classList.toggle("is-busy", state.busy);

    if (state.busy) {
      const gpu = state.status.gpu_name ? state.status.gpu_name.replace("NVIDIA GeForce ", "") : "GPU";
      text.textContent = `${gpu} | generating`;
    } else if (state.status.gpu_mode) {
      const gpu = state.status.gpu_name ? state.status.gpu_name.replace("NVIDIA GeForce ", "") : "CUDA GPU";
      text.textContent = `${gpu} | live`;
    } else {
      text.textContent = "CPU | replay mode";
    }
  }

  updateGenerateButton();
  updateExportButton();
}

function updateExportButton() {
  const btn = $("btn-export");
  if (!btn) return;
  btn.disabled = !state.run || Boolean(state.run.streaming);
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

function paneFixedData(run, pane) {
  if (pane === "right" && run.rightFixedSet) {
    return { fixedSet: run.rightFixedSet, initialMap: run.rightInitialMap || new Map() };
  }
  return { fixedSet: run.fixedSet, initialMap: run.initialMap };
}

function reconstructPane(run, pane, upToIdx) {
  const L = run.meta.length;
  const { fixedSet, initialMap } = paneFixedData(run, pane);
  const tokens = new Array(L).fill(null);
  const lastUnmaskedText = new Array(L).fill(null);
  const lastHistText = new Array(L).fill(null);
  const lastConf = new Array(L).fill(null);
  const wordChanges = new Uint16Array(L);
  const history = Array.from({ length: L }, () => []);

  for (const pos of fixedSet) {
    const piece = initialMap.get(pos) ?? "";
    tokens[pos] = piece;
    lastUnmaskedText[pos] = piece;
    lastHistText[pos] = piece;
    history[pos].push({ step: 0, kind: "pinned", text: piece, conf: null });
  }

  let freshSet = new Set();
  let remaskingSet = new Set();
  let totalRemasks = 0;
  let nfe = 0;
  let masked = L - fixedSet.size;

  const limit = Math.min(upToIdx, run.frames.length);
  for (let fi = 0; fi < run.frames.length; fi++) {
    const frame = run.frames[fi];
    const pData = frame.panes?.[pane];
    if (!pData) continue;

    const withinView = fi < limit;
    const isCurrent = fi === limit - 1;
    const confs = Array.isArray(pData.confs) ? pData.confs : null;

    const changes = Array.isArray(pData.changes) ? pData.changes : [];
    const remasked = Array.isArray(pData.remasked) ? pData.remasked : [];
    for (let ci = 0; ci < changes.length; ci++) {
      const [pos, piece] = changes[ci];
      const rawConf = confs && ci < confs.length ? Number(confs[ci]) : NaN;
      const conf = Number.isFinite(rawConf) ? rawConf : null;
      const prevHistText = lastHistText[pos];
      lastHistText[pos] = piece;
      let kind;
      if (prevHistText === null) kind = "unmask";
      else if (prevHistText === piece) kind = "kept";
      else kind = "revise";
      history[pos].push({ step: frame.step, kind, text: piece, conf });

      if (withinView) {
        if (lastUnmaskedText[pos] !== null && lastUnmaskedText[pos] !== piece) {
          wordChanges[pos] += 1;
        }
        tokens[pos] = piece;
        lastUnmaskedText[pos] = piece;
        lastConf[pos] = conf;
        if (isCurrent) freshSet.add(pos);
      }
    }

    for (const pos of remasked) {
      history[pos].push({ step: frame.step, kind: "remask", text: null, conf: null });
      if (withinView) {
        tokens[pos] = null;
        lastConf[pos] = null;
        totalRemasks += 1;
        if (isCurrent) remaskingSet.add(pos);
      }
    }

    if (withinView) {
      if (Number.isFinite(pData.nfe)) nfe = pData.nfe;
      if (Number.isFinite(pData.masked)) masked = pData.masked;
    }
  }

  // Use exact token-id entropy from backend on final completed step when available.
  const finalEntropy = !run.streaming && limit === run.frames.length ? run.finalInfo?.[pane]?.entropy : null;
  const entropy = Number.isFinite(finalEntropy) ? finalEntropy : computeTextEntropy(tokens);

  return {
    tokens,
    lastConf,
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
  const { fixedSet } = paneFixedData(run, pane);
  const activeSel = state.pinnedToken || state.hoveredToken;

  for (let i = 0; i < run.meta.length; i++) {
    const isPinned = fixedSet.has(i);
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

    const focusable = isPinned || changes >= 1 || isSel;
    const sig = `${kind}|${changes}|${isSel ? 1 : 0}|${focusable ? 1 : 0}|${tok ?? ""}`;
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
    if (focusable) {
      node.setAttribute("tabindex", "0");
    } else {
      node.removeAttribute("tabindex");
    }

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

  const L = Math.max(1, run.meta.length);
  const maskedCount = Number.isFinite(snap.masked) ? snap.masked : 0;
  const maskedPct = ((maskedCount / L) * 100).toFixed(0);
  const nfe = Number.isFinite(snap.nfe) ? snap.nfe : 0;
  const remasks = Number.isFinite(snap.totalRemasks) ? snap.totalRemasks : 0;
  const entropy = Number.isFinite(snap.entropy) ? snap.entropy : 0;
  $(`pane-${pane}-stats`).innerHTML =
    `<span>NFE <b>${nfe}</b></span>` +
    `<span>Masked <b>${maskedPct}%</b></span>` +
    `<span>Remasks <b>${remasks}</b></span>` +
    `<span>Ent <b>${entropy.toFixed(2)}</b></span>`;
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

function collectLowestConfTokens() {
  const out = [];
  if (!state.run) return out;
  const panes = state.run.meta.mode === "compare" ? ["right", "left"] : ["left"];
  for (const pane of panes) {
    const snap = state.lastReconstructed[pane];
    if (!snap) continue;
    const { fixedSet } = paneFixedData(state.run, pane);
    for (let i = 0; i < snap.lastConf.length; i++) {
      const c = snap.lastConf[i];
      if (c !== null && !fixedSet.has(i) && snap.tokens[i] !== null) {
        out.push({ pane, pos: i, conf: c });
      }
    }
  }
  out.sort((a, b) => a.conf - b.conf || a.pos - b.pos);
  return out;
}

function renderInspector() {
  const box = $("inspector-content");
  const run = state.run;
  const target = state.pinnedToken || state.hoveredToken;
  const nextBtn = $("btn-next-revised");
  const lowConfBtn = $("btn-lowest-conf");

  const revisedList = collectRevisedTokens();
  nextBtn.hidden = revisedList.length === 0;

  const lowConfList = collectLowestConfTokens();
  if (lowConfBtn) lowConfBtn.hidden = lowConfList.length === 0;

  if (!run || !target) {
    box.textContent = "Hover or click any token to inspect its unmask and remask history.";
    return;
  }
  const snap = state.lastReconstructed[target.pane];
  if (!snap) return;
  const events = snap.history[target.pos] || [];
  const sideName = target.pane === "left" ? "Left" : "Right";
  const curStep = state.viewIdx > 0 && run.frames[state.viewIdx - 1] ? run.frames[state.viewIdx - 1].step : 0;

  const paradigm = paneParadigm(run.meta?.[target.pane]);
  const paradigmChip =
    paradigm === "ar"
      ? '<span class="paradigm-badge is-ar" title="Autoregressive: left-to-right decoding, no remasking">AR</span>'
      : paradigm === "diffusion"
        ? '<span class="paradigm-badge is-diffusion" title="Diffusion: iterative unmasking with remasking">Diffusion</span>'
        : "";
  let html = `<span class="insp-head">${sideName} | pos ${target.pos}</span>${paradigmChip}`;
  if (!events.length) {
    html += `<span>masked throughout</span>`;
  } else {
    events.forEach((ev, idx) => {
      if (idx > 0) html += `<span class="insp-arrow">-&gt;</span>`;
      const dim = ev.step > curStep ? ' style="opacity:0.45"' : "";
      const txt = ev.text !== null ? ` "${escHtml(ev.text.replaceAll("\n", "\\n"))}"` : "";
      const confTag = ev.conf !== null && ev.conf !== undefined
        ? `<span class="insp-conf">p=${ev.conf.toFixed(2)}</span>`
        : "";
      if (ev.kind === "pinned") {
        html += `<span class="insp-chip insp-pin"${dim}>pinned${txt}</span>`;
      } else if (ev.kind === "unmask") {
        html += `<span class="insp-chip insp-unmask"${dim}>s${ev.step} unmasked${txt}${confTag}</span>`;
      } else if (ev.kind === "remask") {
        html += `<span class="insp-chip insp-remask"${dim}>s${ev.step} remasked</span>`;
      } else if (ev.kind === "kept") {
        html += `<span class="insp-chip insp-kept"${dim}>s${ev.step} kept${txt}${confTag}</span>`;
      } else {
        html += `<span class="insp-chip insp-revise"${dim}>s${ev.step} revised${txt}${confTag}</span>`;
      }
    });
  }
  if (state.pinnedToken) {
    html += `<span style="margin-left:8px;color:var(--ink-muted)">(pinned; click again to release)</span>`;
  }
  box.innerHTML = html;
}

function renderViewAt(idx) {
  const run = state.run;
  if (!run) return;
  const maxIdx = run.frames.length;
  state.viewIdx = Math.max(0, Math.min(maxIdx, idx));

  const curFrame = state.viewIdx > 0 ? run.frames[state.viewIdx - 1] : null;
  const totalT = run.meta.steps;
  const stepNum = curFrame && Number.isFinite(curFrame.step) ? curFrame.step : 0;
  const tVal = curFrame && Number.isFinite(curFrame.t) ? curFrame.t : 1.0;
  const isFinalFill = totalT > 0 && stepNum > totalT;

  $("tele-step").textContent = isFinalFill ? `${totalT} / ${totalT} + fill` : `${stepNum} / ${totalT}`;
  $("tele-t").textContent = tVal.toFixed(3);
  $("tele-source").textContent = run.sourceLabel;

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

  const leftMasked = Number.isFinite(leftSnap.masked) ? leftSnap.masked : 0;
  const maskedPct = ((leftMasked / Math.max(1, run.meta.length)) * 100).toFixed(0);
  const slider = $("scrubber-range");
  slider.max = String(maxIdx);
  slider.value = String(state.viewIdx);
  slider.setAttribute("aria-valuetext", `Step ${Math.min(stepNum, totalT)} of ${totalT}, ${maskedPct}% masked`);
  $("scrubber-readout").textContent = isFinalFill ? `${totalT} / ${totalT}+` : `${stepNum} / ${totalT}`;

  renderDynamicsChart("dynamics-host", {
    run,
    viewIdx: state.viewIdx,
    onScrub: (targetIdx) => {
      stopPlayback();
      state.followLive = targetIdx >= run.frames.length;
      renderViewAt(targetIdx);
    },
  });

  renderInspector();
  updateExportButton();
}

function updateCanvasSelectionVisuals() {
  if (!state.run) return;
  renderViewAt(state.viewIdx);
}

/* ============================================================
 * Playback & Export
 * ============================================================ */
function stopPlayback() {
  state.playing = false;
  if (state.playTimer) {
    clearTimeout(state.playTimer);
    state.playTimer = null;
  }
  const btn = $("btn-play");
  btn.textContent = "Play";
  btn.setAttribute("aria-label", "Play");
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
  const btn = $("btn-play");
  btn.textContent = "Pause";
  btn.setAttribute("aria-label", "Pause");
  scheduleNextPlaybackTick();
}

function exportCurrentRun() {
  const run = state.run;
  if (!run || run.streaming) return;
  const meta = run.meta || {};
  const payload = {
    id: run.replayId || `trace_${meta.model || "model"}_T${meta.steps || 0}_seed${meta.seed ?? 0}`,
    title: run.sourceLabel || "ReMDM Trace",
    subtitle: `${meta.model || ""}, L=${meta.length || 0}, T=${meta.steps || 0}, seed=${meta.seed ?? 0}`,
    meta,
    fixed_positions: [...run.fixedSet],
    initial_tokens: [...run.initialMap.entries()],
    frames: run.frames || [],
    final: run.finalInfo || null,
  };
  if (run.rightFixedSet) {
    payload.right_fixed_positions = [...run.rightFixedSet];
    payload.right_initial_tokens = [...(run.rightInitialMap || new Map()).entries()];
  }
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const safeModel = String(meta.model || "remdm").replaceAll(/[^A-Za-z0-9_-]/g, "_");
  a.href = url;
  a.download = `remdm-trace-${safeModel}-T${meta.steps || 0}-seed${meta.seed ?? 0}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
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
    state.lowestConfCursor = -1;

    syncRailFromMeta(data.meta);
    highlightActiveReplay(replayId);

    updatePaneHeaders(data.meta);

    state.run = {
      sourceLabel: `Replay: ${data.title}`,
      replayId,
      meta: data.meta,
      fixedSet: new Set(data.fixed_positions || []),
      initialMap: new Map(data.initial_tokens || []),
      rightFixedSet: data.right_fixed_positions ? new Set(data.right_fixed_positions) : null,
      rightInitialMap: data.right_initial_tokens ? new Map(data.right_initial_tokens) : null,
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

function collectPaneConfig(side, modelName = null) {
  const sel = $(`${side}-sampler`);
  const selVal = sel?.value ?? "";
  const modelId = modelName || getEffectiveModelId(side);
  const isAr = isArModel(modelId) || selVal === "ar";
  const readClamped = (id, fallback, min, max) => {
    const el = $(id);
    const raw = el ? el.value.trim() : "";
    const n = raw === "" ? NaN : Number(raw);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  };

  const sampler = isAr ? "ar" : selVal;
  const defaultEta = DEFAULT_ETA[sampler] ?? 0;
  const eta = isAr || !ETA_SAMPLERS.has(sampler) ? 0 : readClamped(`${side}-eta`, defaultEta, 0, 1);

  const pane = {
    sampler,
    eta,
    nucleus_p: readClamped(`${side}-p`, 0.9, 0.01, 1.0),
    precision: $(`${side}-precision`).value,
  };
  if (modelName) pane.model = modelName;

  // AR decodes left-to-right: diffusion schedule and repredict knobs do not apply.
  if (!isAr) {
    if (SCHED_SAMPLERS.has(sampler)) {
      let tOff = readClamped(`${side}-t-off`, 0.05, 0.001, 0.94);
      let tOn = readClamped(`${side}-t-on`, 0.55, 0.02, 0.99);
      if (tOff >= tOn) {
        tOff = 0.05;
        tOn = 0.55;
      }
      pane.t_on = tOn;
      pane.t_off = tOff;
      pane.alpha_on = readClamped(`${side}-alpha-on`, 0.9, 0.1, 0.99);
    }
    if (sampler === "remdm-repredict") {
      pane.repredict_every = Math.round(readClamped(`${side}-repredict-every`, 16, 1, 1024));
      pane.repredict_frac = readClamped(`${side}-repredict-frac`, 0.05, 0.01, 1.0);
      pane.repredict_temp = readClamped(`${side}-repredict-temp`, 1.0, 0.05, 5.0);
    }
  }
  return pane;
}

function buildRequestBody() {
  const mode = state.mode;
  const leftModel = $("ctrl-model").value;
  const rightModel = mode === "compare" ? $("right-model").value : "";
  const rawSteps = Number($("ctrl-steps").value);
  const steps = Number.isFinite(rawSteps) ? Math.min(1024, Math.max(32, Math.round(rawSteps))) : 256;
  const rawSeed = Number($("ctrl-seed").value);
  const seed = Number.isFinite(rawSeed) ? Math.max(0, Math.round(rawSeed)) : 42;
  const body = {
    mode,
    model: leftModel,
    length: Number($("ctrl-length").value) || 256,
    steps,
    seed,
    start_text: $("ctrl-start").value,
    end_text: $("ctrl-end").value,
    left: collectPaneConfig("left", leftModel),
  };
  if (mode === "compare") {
    body.right = collectPaneConfig("right", rightModel || leftModel);
  }
  return body;
}

function formatRunModelTag(meta) {
  const l = meta?.left?.model || meta?.model || "";
  const r = meta?.mode === "compare" ? meta?.right?.model || l : l;
  return r && r !== l ? `${l} vs ${r}` : l;
}

const STREAM_IDLE_MS = 45000;

function readChunkWithTimeout(reader, abortCtrl, ms = STREAM_IDLE_MS) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      const err = new Error("Stream stalled (no data received from server).");
      err.name = "StreamTimeoutError";
      try {
        reader.cancel().catch(() => {});
      } catch (_) {}
      try {
        abortCtrl.abort();
      } catch (_) {}
      reject(err);
    }, ms);
    reader.read().then(
      (res) => {
        clearTimeout(timer);
        resolve(res);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

async function startLiveGeneration() {
  if (state.streamAbort) return;
  stopPlayback();
  stopBusyPoll();
  setRailMessage("");
  highlightActiveReplay(null);

  const body = buildRequestBody();
  const abortCtrl = new AbortController();
  state.streamAbort = abortCtrl;
  state.stopping = false;
  state.followLive = true;
  state.pinnedToken = null;
  state.hoveredToken = null;
  state.revisedCursor = -1;
  state.lowestConfCursor = -1;
  updateHardwarePill(true);

  let serverStillBusy = false;
  let forceAborted = false;
  let gotDone = false;
  let gotError = false;

  try {
    const res = await fetch("/api/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: abortCtrl.signal,
    });

    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const j = await res.json();
        if (j.detail) detail = j.detail;
      } catch (_) {}
      setRailMessage(detail);
      if (res.status === 409) {
        serverStillBusy = true;
      }
      return;
    }

    if (!res.body) {
      throw new Error("Server returned an empty stream body.");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let lastRenderTs = 0;

    while (true) {
      const { value, done } = await readChunkWithTimeout(reader, abortCtrl, STREAM_IDLE_MS);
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
        let payload;
        try {
          payload = JSON.parse(dataStr);
        } catch (_) {
          continue;
        }

        if (evName === "init") {
          setMode(payload.meta.mode, { skipBudgetCheck: true });
          updatePaneHeaders(payload.meta);
          state.run = {
            sourceLabel: `Live GPU (${formatRunModelTag(payload.meta)})`,
            replayId: null,
            meta: payload.meta,
            fixedSet: new Set(payload.fixed_positions || []),
            initialMap: new Map(payload.initial_tokens || []),
            rightFixedSet: payload.right_fixed_positions ? new Set(payload.right_fixed_positions) : null,
            rightInitialMap: payload.right_initial_tokens ? new Map(payload.right_initial_tokens) : null,
            frames: [],
            finalInfo: null,
            streaming: true,
          };
          initPaneCanvas("left", payload.meta.length);
          if (payload.meta.mode === "compare") {
            initPaneCanvas("right", payload.meta.length);
          }
          renderViewAt(0);
        } else if (evName === "progress" && state.run) {
          if (payload.phase === "loading") {
            const sideTag = payload.side ? `${payload.side} ` : "";
            const msg = `Loading ${sideTag}checkpoint (${payload.model})...`;
            $("tele-source").textContent = msg;
            setRailMessage(msg);
          } else if (payload.phase === "left") {
            const msg = `Running left checkpoint (${payload.model}): ${payload.step} / ${payload.steps}`;
            $("tele-source").textContent = msg;
            setRailMessage(msg);
          } else if (payload.phase === "done") {
            setRailMessage("");
          }
        } else if (evName === "step" && state.run) {
          const curMsg = $("rail-message").textContent;
          if (curMsg.startsWith("Running left checkpoint") || curMsg.startsWith("Loading ")) {
            setRailMessage("");
          }
          state.run.frames.push(payload);
          const now = performance.now();
          if (state.followLive && (now - lastRenderTs > 32 || payload.step >= state.run.meta.steps)) {
            renderViewAt(state.run.frames.length);
            lastRenderTs = now;
          } else {
            $("scrubber-range").max = String(state.run.frames.length);
          }
        } else if (evName === "done" && state.run) {
          gotDone = true;
          state.run.streaming = false;
          state.run.finalInfo = payload.final || null;
          const suffix = payload.cancelled ? " (stopped)" : ` (${payload.elapsed_s}s)`;
          state.run.sourceLabel = `Live GPU (${formatRunModelTag(state.run.meta)})${suffix}`;
          setRailMessage("");
          renderViewAt(state.followLive ? state.run.frames.length : state.viewIdx);
        } else if (evName === "error") {
          gotError = true;
          setRailMessage(`GPU error: ${payload.message}`);
        }
      }
    }

    if (!gotDone && !gotError && !state.stopping && state.run) {
      forceAborted = true;
      state.run.streaming = false;
      state.run.sourceLabel = `Live GPU (${formatRunModelTag(state.run.meta)}) (interrupted)`;
      setRailMessage("Stream ended unexpectedly before completion.");
      renderViewAt(state.followLive ? state.run.frames.length : state.viewIdx);
    }
  } catch (err) {
    if (err.name === "AbortError") {
      if (!gotDone && !gotError) forceAborted = true;
      if (state.stopping) {
        if (state.run) {
          state.run.streaming = false;
          state.run.sourceLabel = `Live GPU (${formatRunModelTag(state.run.meta)}) (stopped)`;
          renderViewAt(state.followLive ? state.run.frames.length : state.viewIdx);
        }
        setRailMessage("Generation stopped.");
      }
    } else {
      if (err.name === "StreamTimeoutError" || (!gotDone && !gotError)) {
        forceAborted = true;
      }
      setRailMessage(err.message || "Stream interrupted.");
      if (state.run) {
        state.run.streaming = false;
        renderViewAt(state.followLive ? state.run.frames.length : state.viewIdx);
      }
    }
  } finally {
    if (state.stopForceTimer) {
      clearTimeout(state.stopForceTimer);
      state.stopForceTimer = null;
    }
    if (state.run) state.run.streaming = false;
    state.streamAbort = null;
    state.stopping = false;
    const stillBusy = serverStillBusy || forceAborted;
    updateHardwarePill(stillBusy);
    if (stillBusy) {
      startBusyPoll(400);
    }
    scheduleBudgetCheck();
  }
}

async function stopLiveGeneration() {
  setRailMessage("Stopping generation...");
  if (state.streamAbort) {
    const abortCtrl = state.streamAbort;
    if (state.stopping) {
      abortCtrl.abort();
      return;
    }
    state.stopping = true;
    if (state.stopForceTimer) clearTimeout(state.stopForceTimer);
    state.stopForceTimer = setTimeout(() => {
      if (state.streamAbort === abortCtrl) {
        abortCtrl.abort();
      }
    }, 1800);
    try {
      await fetch("/api/stop", { method: "POST" });
    } catch (_) {
      abortCtrl.abort();
    }
    return;
  }

  try {
    await fetch("/api/stop", { method: "POST" });
  } catch (_) {}
  startBusyPoll(400);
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

    const tuningBtn = $("subtab-btn-tuning");
    const hasTuning = Boolean(
      state.results.tuning &&
      Array.isArray(state.results.tuning.results) &&
      state.results.tuning.results.length > 0
    );
    if (tuningBtn) tuningBtn.hidden = !hasTuning;
    if (hasTuning) renderTuningTab();
  } catch (err) {
    $("results-source-badge").textContent = `Results unavailable (${err.message})`;
  }
}

/* ============================================================
 * Event Binding & Boot
 * ============================================================ */
function togglePinToken(pane, pos) {
  if (state.pinnedToken && state.pinnedToken.pane === pane && state.pinnedToken.pos === pos) {
    state.pinnedToken = null;
  } else {
    state.pinnedToken = { pane, pos };
  }
  updateCanvasSelectionVisuals();
}

function focusTokenNode(pane, pos) {
  const node = state.domCache[pane]?.nodes?.[pos];
  if (!node) return;
  node.scrollIntoView({
    block: "nearest",
    behavior: prefersReducedMotion() ? "auto" : "smooth",
  });
}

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
    togglePinToken(pane, Number(tokEl.dataset.pos));
  });
  canvas.addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    const tokEl = ev.target.closest(".tok");
    if (!tokEl) return;
    ev.preventDefault();
    togglePinToken(pane, Number(tokEl.dataset.pos));
  });
}

function bindControls() {
  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  document.querySelectorAll("#preset-list .preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  $("ctrl-model").addEventListener("change", () => {
    syncPaneParadigm("left");
    syncPaneParadigm("right");
    syncModelLengths();
    updateModelMeta();
    syncArSuffixNotice();
    scheduleBudgetCheck();
  });
  $("right-model")?.addEventListener("change", () => {
    syncPaneParadigm("left");
    syncPaneParadigm("right");
    syncModelLengths();
    updateModelMeta();
    syncArSuffixNotice();
    scheduleBudgetCheck();
  });
  $("ctrl-length").addEventListener("change", () => scheduleBudgetCheck());
  $("ctrl-start").addEventListener("input", () => scheduleBudgetCheck());
  $("ctrl-end").addEventListener("input", () => {
    syncArSuffixNotice();
    scheduleBudgetCheck();
  });

  $("left-sampler").addEventListener("change", () => syncEtaControl("left"));
  $("right-sampler").addEventListener("change", () => syncEtaControl("right"));
  $("btn-clear-prompts").addEventListener("click", () => {
    $("ctrl-start").value = "";
    $("ctrl-end").value = "";
    syncArSuffixNotice();
    scheduleBudgetCheck();
  });

  $("btn-generate").addEventListener("click", startLiveGeneration);
  $("btn-stop").addEventListener("click", stopLiveGeneration);
  $("btn-export")?.addEventListener("click", exportCurrentRun);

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

  const speedGroup = document.querySelector(".speed-group");
  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speed = Number(btn.dataset.speed);
      syncPressedGroup(speedGroup, (b) => Number(b.dataset.speed) === state.speed);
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
    focusTokenNode(item.pane, item.pos);
  });

  $("btn-lowest-conf")?.addEventListener("click", () => {
    const list = collectLowestConfTokens();
    if (!list.length) return;
    state.lowestConfCursor = (state.lowestConfCursor + 1) % list.length;
    const item = list[state.lowestConfCursor];
    state.pinnedToken = { pane: item.pane, pos: item.pos };
    updateCanvasSelectionVisuals();
    focusTokenNode(item.pane, item.pos);
  });

  bindTokenInteractions("left");
  bindTokenInteractions("right");

  window.addEventListener("keydown", (ev) => {
    const active = document.activeElement;
    const tag = active?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (!$("view-sampler").classList.contains("is-active")) return;
    if (ev.code === "Space") {
      if (tag === "BUTTON" || tag === "A" || tag === "SUMMARY" || active?.classList?.contains("tok")) return;
      ev.preventDefault();
      togglePlayback();
    } else if (ev.code === "ArrowLeft") {
      if (active?.getAttribute?.("role") === "tab") return;
      ev.preventDefault();
      stopPlayback();
      renderViewAt(state.viewIdx - 1);
    } else if (ev.code === "ArrowRight") {
      if (active?.getAttribute?.("role") === "tab") return;
      ev.preventDefault();
      stopPlayback();
      renderViewAt(state.viewIdx + 1);
    } else if (ev.code === "Home") {
      if (active?.getAttribute?.("role") === "tab") return;
      ev.preventDefault();
      stopPlayback();
      renderViewAt(0);
    } else if (ev.code === "End" && state.run) {
      if (active?.getAttribute?.("role") === "tab") return;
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
    populateSelectorsFromStatus();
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
