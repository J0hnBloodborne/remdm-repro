const SVG_NS = "http://www.w3.org/2000/svg";

export const SERIES_COLOR = {
  mdlm: "#64748B",
  fb: "#0F766E",
  remdm: "#1D4ED8",
  ar: "#BE123C",
  human: "#0F172A",
  ts_cont: "#1D4ED8",
  ts_disc: "#64748B",
  ts_disc_nocarry: "#0F766E",
};

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function escHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmt(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  return Number(v).toFixed(digits);
}

function resolveContainer(node) {
  if (!node) return null;
  if (typeof node === "string") return document.getElementById(node);
  return node;
}

const NFE_METRICS = {
  mauve: { label: "MAUVE", hint: "higher is better", digits: 3 },
  gen_ppl: { label: "Gen PPL", hint: "lower is better", digits: 1 },
  entropy: { label: "Entropy (nats)", hint: "closer to human is better", digits: 3 },
};

function nfePanelTitle(items, fallback) {
  const n = items.length && Number.isFinite(items[0].n) ? items[0].n : null;
  const head = n ? `n = ${n.toLocaleString()}` : "Matched compute";
  const remdm = items.find((it) => it.family === "remdm" && /T=512/.test(it.label || ""));
  const mdlm = items.find((it) => it.family === "mdlm" && /T=1024/.test(it.label || ""));
  if (remdm && mdlm && mdlm.nfe > 0 && remdm.nfe < mdlm.nfe) {
    const pct = Math.round((1 - remdm.nfe / mdlm.nfe) * 100);
    return `${head} (${remdm.label} beats ${mdlm.label} with ${pct}% fewer passes)`;
  }
  return `${head} (${fallback})`;
}

const tooltipEl = document.getElementById("chart-tooltip");

function showTooltip(ev, title, lines) {
  if (!tooltipEl) return;
  tooltipEl.innerHTML =
    `<strong>${escHtml(title)}</strong>` +
    lines.map((l) => `<div>${escHtml(l)}</div>`).join("");
  tooltipEl.hidden = false;
  moveTooltip(ev);
}

function moveTooltip(ev) {
  if (!tooltipEl || tooltipEl.hidden) return;
  const pad = 14;
  const rect = tooltipEl.getBoundingClientRect();
  let x = ev.clientX + pad;
  let y = ev.clientY + pad;
  if (x + rect.width + 8 > window.innerWidth) x = ev.clientX - rect.width - pad;
  if (y + rect.height + 8 > window.innerHeight) y = ev.clientY - rect.height - pad;
  tooltipEl.style.left = `${Math.max(8, x)}px`;
  tooltipEl.style.top = `${Math.max(8, y)}px`;
}

function hideTooltip() {
  if (tooltipEl) tooltipEl.hidden = true;
}

function bindTip(node, title, lines) {
  node.style.cursor = "pointer";
  node.addEventListener("mouseenter", (e) => showTooltip(e, title, lines));
  node.addEventListener("mousemove", moveTooltip);
  node.addEventListener("mouseleave", hideTooltip);
}

/* ============================================================
 * Sub-tab 1: Table 1 & Precision (n = 5,000)
 * ============================================================ */
export function renderTable1(data, metric = "mauve") {
  const host = document.getElementById("chart-table1");
  const tableEl = document.getElementById("table-table1");
  if (!host || !tableEl) return;
  host.innerHTML = "";

  const rows = data.table1 || [];
  const cfg = {
    mauve: { label: "MAUVE (higher is better)", min: 0, max: 1.05, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1.0], digits: 3 },
    gen_ppl: { label: "Gen PPL under GPT-2 Large (lower is better)", min: 0, max: 66, ticks: [0, 15, 30, 45, 60], digits: 1 },
    entropy: { label: "Unigram Entropy, nats (target: 5.44 human)", min: 4.95, max: 5.58, ticks: [5.0, 5.15, 5.3, 5.45, 5.55], digits: 3 },
  }[metric];

  const W = 580;
  const rowH = 38;
  const margin = { top: 38, right: 48, bottom: 38, left: 174 };
  const innerW = W - margin.left - margin.right;
  const innerH = rows.length * rowH;
  const H = margin.top + innerH + margin.bottom;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Table 1 ${metric} comparison` });

  const sx = (v) => margin.left + ((Math.max(cfg.min, Math.min(cfg.max, v)) - cfg.min) / (cfg.max - cfg.min)) * innerW;

  // Legend at top
  const legG = el("g", { transform: `translate(${margin.left}, 14)` });
  const legItems = [
    { label: "Paper Table 1", type: "paper" },
    { label: "Ours bf16", type: "bf16" },
    { label: "Ours fp64", type: "fp64" },
  ];
  if (metric === "mauve") {
    legItems.push({ label: "Seed 1-2 range", type: "whisker" });
  }
  let lx = 0;
  for (const item of legItems) {
    if (item.type === "paper") {
      legG.appendChild(el("rect", { x: lx, y: -8, width: 12, height: 8, fill: "#ffffff", stroke: "#475569", "stroke-width": 1.4 }));
    } else if (item.type === "bf16") {
      legG.appendChild(el("rect", { x: lx, y: -8, width: 12, height: 8, fill: "#1D4ED8", "fill-opacity": 0.45 }));
    } else if (item.type === "fp64") {
      legG.appendChild(el("rect", { x: lx, y: -8, width: 12, height: 8, fill: "#1D4ED8" }));
    } else {
      legG.appendChild(el("line", { x1: lx, y1: -4, x2: lx + 12, y2: -4, stroke: "#0F172A", "stroke-width": 1.6 }));
      legG.appendChild(el("line", { x1: lx, y1: -7, x2: lx, y2: -1, stroke: "#0F172A", "stroke-width": 1.4 }));
      legG.appendChild(el("line", { x1: lx + 12, y1: -7, x2: lx + 12, y2: -1, stroke: "#0F172A", "stroke-width": 1.4 }));
    }
    legG.appendChild(el("text", { x: lx + 16, y: -1, "font-size": 10.5, fill: "#475569" }, item.label));
    lx += item.label.length * 5.8 + 26;
  }
  svg.appendChild(legG);

  // Grid & x-axis
  for (const tk of cfg.ticks) {
    const x = sx(tk);
    svg.appendChild(el("line", { x1: x, y1: margin.top, x2: x, y2: margin.top + innerH, stroke: "#DCE2EA", "stroke-width": 1 }));
    svg.appendChild(
      el("text", { x, y: margin.top + innerH + 16, "text-anchor": "middle", "font-size": 10.5, fill: "#475569", "font-family": "var(--font-mono)" }, fmt(tk, metric === "gen_ppl" ? 0 : 2))
    );
  }
  svg.appendChild(
    el("text", { x: margin.left + innerW / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, fill: "#475569" }, cfg.label)
  );

  // Human reference dashed line for entropy / gen_ppl
  const humanRow = rows.find((r) => r.id === "human_owt");
  if (humanRow && humanRow.fp64 && (metric === "entropy" || metric === "gen_ppl")) {
    const hx = sx(humanRow.fp64[metric]);
    svg.appendChild(
      el("line", {
        x1: hx,
        y1: margin.top,
        x2: hx,
        y2: margin.top + innerH,
        stroke: "#0F172A",
        "stroke-width": 1,
        "stroke-dasharray": "3 3",
        "stroke-opacity": 0.45,
      })
    );
  }

  // Rows
  rows.forEach((row, idx) => {
    const y0 = margin.top + idx * rowH;
    const color = SERIES_COLOR[row.family] || "#475569";

    // Group separator line between Human/AR, T=128, T=512, T=1024
    if (idx === 2 || idx === 5 || idx === 8) {
      svg.appendChild(el("line", { x1: 8, y1: y0, x2: W - 12, y2: y0, stroke: "#DCE2EA", "stroke-width": 1 }));
    }

    // Row label
    const shortLabel = row.label.replace(", eta=", " η=");
    svg.appendChild(
      el("text", { x: margin.left - 10, y: y0 + rowH / 2 + 4, "text-anchor": "end", "font-size": 11.5, fill: "#0F172A" }, shortLabel)
    );

    const paperVal = row.paper ? row.paper[metric] : null;
    const bf16Val = row.bf16 ? row.bf16[metric] : null;
    const fp64Val = row.fp64 ? row.fp64[metric] : null;
    const s2Val = row.seed2 ? row.seed2[metric] : null;

    const bars = [];
    if (paperVal !== null && paperVal !== undefined) bars.push({ kind: "paper", val: paperVal });
    if (bf16Val !== null && bf16Val !== undefined) bars.push({ kind: "bf16", val: bf16Val });
    if (fp64Val !== null && fp64Val !== undefined) bars.push({ kind: "fp64", val: fp64Val });

    const bh = bars.length === 3 ? 7 : 9;
    const gap = 2;
    const totalH = bars.length * bh + (bars.length - 1) * gap;
    const startY = y0 + (rowH - totalH) / 2;

    const tipLines = [];
    if (paperVal != null) tipLines.push(`Paper Table 1: ${fmt(paperVal, cfg.digits)}`);
    if (bf16Val != null) tipLines.push(`Ours bf16-official: ${fmt(bf16Val, cfg.digits)}`);
    if (fp64Val != null) tipLines.push(`Ours fp64 (Seed 1): ${fmt(fp64Val, cfg.digits)}`);
    if (s2Val != null) tipLines.push(`Ours fp64 (Seed 2): ${fmt(s2Val, cfg.digits)}`);
    if (row.seed_summary && metric === "mauve") {
      tipLines.push(`Mean +/- half-range: ${fmt(row.seed_summary.mauve_mean, 3)} +/- ${fmt(row.seed_summary.mauve_half_range, 3)}`);
    }

    const rowHit = el("rect", { x: margin.left, y: y0 + 1, width: innerW, height: rowH - 2, fill: "transparent" });
    bindTip(rowHit, row.label, tipLines);
    svg.appendChild(rowHit);

    let maxX = margin.left;
    bars.forEach((b, bi) => {
      const by = startY + bi * (bh + gap);
      const bx = sx(b.val);
      const bw = Math.max(2, bx - margin.left);
      if (bx > maxX) maxX = bx;
      const attrs = { x: margin.left, y: by, width: bw, height: bh, rx: 1 };
      if (b.kind === "paper") {
        attrs.fill = "#ffffff";
        attrs.stroke = color;
        attrs["stroke-width"] = 1.4;
      } else if (b.kind === "bf16") {
        attrs.fill = color;
        attrs["fill-opacity"] = 0.45;
      } else {
        attrs.fill = color;
      }
      const rect = el("rect", attrs);
      bindTip(rect, row.label, tipLines);
      svg.appendChild(rect);

      // Seed 1 / Seed 2 range whisker on fp64 bar
      if (b.kind === "fp64" && s2Val != null) {
        const xMin = sx(Math.min(fp64Val, s2Val));
        const xMax = sx(Math.max(fp64Val, s2Val));
        const wy = by + bh / 2;
        svg.appendChild(el("line", { x1: xMin, y1: wy, x2: xMax, y2: wy, stroke: "#0F172A", "stroke-width": 1.6 }));
        svg.appendChild(el("line", { x1: xMin, y1: wy - 3.5, x2: xMin, y2: wy + 3.5, stroke: "#0F172A", "stroke-width": 1.4 }));
        svg.appendChild(el("line", { x1: xMax, y1: wy - 3.5, x2: xMax, y2: wy + 3.5, stroke: "#0F172A", "stroke-width": 1.4 }));
        if (xMax > maxX) maxX = xMax;
      }
    });

    const primaryVal = fp64Val ?? bf16Val ?? paperVal;
    if (primaryVal != null) {
      svg.appendChild(
        el(
          "text",
          {
            x: Math.min(W - 4, maxX + 6),
            y: y0 + rowH / 2 + 4,
            "font-size": 10.5,
            "font-family": "var(--font-mono)",
            fill: "#0F172A",
          },
          fmt(primaryVal, cfg.digits)
        )
      );
    }
  });

  host.appendChild(svg);

  // Booktabs table
  tableEl.className = "booktabs table1-compact";
  let html = `
    <thead>
      <tr class="superhead">
        <th rowspan="2">Method (n = 5,000)</th>
        <th colspan="3">Paper Table 1</th>
        <th colspan="3">Our bf16</th>
        <th colspan="3">Our fp64</th>
        <th rowspan="2">Seed 1-2</th>
      </tr>
      <tr class="subhead">
        <th>MAUVE</th><th>PPL</th><th>Ent</th>
        <th>MAUVE</th><th>PPL</th><th>Ent</th>
        <th>MAUVE</th><th>PPL</th><th>Ent</th>
      </tr>
    </thead>
    <tbody>
  `;
  rows.forEach((r, idx) => {
    const color = SERIES_COLOR[r.family] || "#475569";
    const cls = [];
    if (idx === 2 || idx === 5 || idx === 8) cls.push("group-break");
    if (r.family === "remdm") cls.push("row-highlight");
    const s12 = r.seed_summary
      ? `${fmt(r.seed_summary.mauve_mean, 3)} ± ${fmt(r.seed_summary.mauve_half_range, 3)}`
      : "-";
    const shortRow = r.label
      .replace("Data (human OWT)", "Human OWT")
      .replace(", eta=", " η=");
    html += `<tr class="${cls.join(" ")}">
      <td><span class="series-dot" style="background:${color}"></span>${escHtml(shortRow)}</td>
      <td class="num">${fmt(r.paper?.mauve, 3)}</td>
      <td class="num">${fmt(r.paper?.gen_ppl, 1)}</td>
      <td class="num">${fmt(r.paper?.entropy, 2)}</td>
      <td class="num ${r.bf16 ? "" : "muted"}">${fmt(r.bf16?.mauve, 3)}</td>
      <td class="num ${r.bf16 ? "" : "muted"}">${fmt(r.bf16?.gen_ppl, 1)}</td>
      <td class="num ${r.bf16 ? "" : "muted"}">${fmt(r.bf16?.entropy, 3)}</td>
      <td class="num">${fmt(r.fp64?.mauve, 3)}</td>
      <td class="num">${fmt(r.fp64?.gen_ppl, 1)}</td>
      <td class="num">${fmt(r.fp64?.entropy, 3)}</td>
      <td class="num ${r.seed_summary ? "" : "muted"}">${s12}</td>
    </tr>`;
  });
  html += "</tbody>";
  tableEl.innerHTML = html;
}

/* ============================================================
 * Sub-tab 2: Matched Entropy & NFE
 * ============================================================ */
export function renderMatchedEntropy(data, metric = "mauve") {
  const me = data.matched_entropy;
  if (!me) return;
  renderMatchedScatter(me, metric);
  renderNfeChart("chart-nfe", { data: me, metric });
}

function renderMatchedScatter(me, metric) {
  const host = document.getElementById("chart-matched");
  if (!host) return;
  host.innerHTML = "";

  const W = 600;
  const H = 410;
  const m = { top: 28, right: 26, bottom: 48, left: 56 };
  const iw = W - m.left - m.right;
  const ih = H - m.top - m.bottom;

  const xMin = 4.98;
  const xMax = 5.42;
  const yMin = metric === "mauve" ? 0.0 : 12.0;
  const yMax = metric === "mauve" ? 0.64 : 45.0;

  const sx = (v) => m.left + ((v - xMin) / (xMax - xMin)) * iw;
  const sy = (v) => m.top + ih - ((v - yMin) / (yMax - yMin)) * ih;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Matched entropy ${metric}` });
  svg.appendChild(el("rect", { x: m.left, y: m.top, width: iw, height: ih, fill: "#ffffff", stroke: "#DCE2EA" }));

  // Grid lines
  const xTicks = [5.0, 5.1, 5.2, 5.3, 5.4];
  for (const xt of xTicks) {
    const x = sx(xt);
    svg.appendChild(el("line", { x1: x, y1: m.top, x2: x, y2: m.top + ih, stroke: "#EEF2F6" }));
    svg.appendChild(el("text", { x, y: m.top + ih + 17, "text-anchor": "middle", "font-size": 10.5, fill: "#475569", "font-family": "var(--font-mono)" }, xt.toFixed(1)));
  }
  const yTicks = metric === "mauve" ? [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6] : [15, 20, 25, 30, 35, 40, 45];
  for (const yt of yTicks) {
    const y = sy(yt);
    svg.appendChild(el("line", { x1: m.left, y1: y, x2: m.left + iw, y2: y, stroke: "#EEF2F6" }));
    svg.appendChild(el("text", { x: m.left - 8, y: y + 4, "text-anchor": "end", "font-size": 10.5, fill: "#475569", "font-family": "var(--font-mono)" }, metric === "mauve" ? yt.toFixed(1) : String(yt)));
  }

  svg.appendChild(el("text", { x: m.left + iw / 2, y: H - 10, "text-anchor": "middle", "font-size": 11.5, fill: "#475569" }, "Unigram Entropy (nats)"));
  svg.appendChild(
    el("text", {
      x: 16,
      y: m.top + ih / 2,
      "text-anchor": "middle",
      "font-size": 11.5,
      fill: "#475569",
      transform: `rotate(-90 16 ${m.top + ih / 2})`,
    }, metric === "mauve" ? "MAUVE (higher is better)" : "Gen PPL (lower is better)")
  );

  // MDLM curves for T = 128, 512, 1024
  const dashByT = { "128": "2 3", "512": "6 3", "1024": null };
  for (const tKey of ["128", "512", "1024"]) {
    const pts = me.mdlm_curves[tKey] || [];
    if (!pts.length) continue;
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.entropy).toFixed(1)} ${sy(p[metric]).toFixed(1)}`).join(" ");
    svg.appendChild(
      el("path", {
        d,
        fill: "none",
        stroke: SERIES_COLOR.mdlm,
        "stroke-width": tKey === "1024" ? 2.2 : 1.7,
        "stroke-dasharray": dashByT[tKey],
      })
    );
    pts.forEach((pt) => {
      const c = el("circle", { cx: sx(pt.entropy), cy: sy(pt[metric]), r: 4, fill: "#ffffff", stroke: SERIES_COLOR.mdlm, "stroke-width": 1.8 });
      bindTip(c, `MDLM T=${pt.T} (p=${pt.p})`, [
        `Entropy: ${fmt(pt.entropy, 3)} nats`,
        `MAUVE: ${fmt(pt.mauve, 3)} +/- ${fmt(pt.mauve_std, 3)}`,
        `Gen PPL: ${fmt(pt.gen_ppl, 1)}`,
        `NFE: ${Math.round(pt.nfe)}`,
      ]);
      svg.appendChild(c);
    });
  }

  // Clean in-plot legend box in top-left empty region (avoids overlapping curve labels in both modes)
  const lgX = m.left + 10;
  const lgY = m.top + 10;
  svg.appendChild(el("rect", { x: lgX, y: lgY, width: 146, height: 60, rx: 3, fill: "#ffffff", "fill-opacity": 0.92, stroke: "#DCE2EA" }));
  [
    { label: "MDLM T=1024", dash: null, w: 2.2, y: lgY + 15 },
    { label: "MDLM T=512", dash: "6 3", w: 1.7, y: lgY + 33 },
    { label: "MDLM T=128", dash: "2 3", w: 1.7, y: lgY + 51 },
  ].forEach((it) => {
    svg.appendChild(el("line", { x1: lgX + 10, y1: it.y - 3, x2: lgX + 34, y2: it.y - 3, stroke: SERIES_COLOR.mdlm, "stroke-width": it.w, "stroke-dasharray": it.dash }));
    svg.appendChild(el("text", { x: lgX + 42, y: it.y, "font-size": 10.5, fill: "#475569" }, it.label));
  });

  // ReMDM-cap T=512 curve connecting eta 0.04..0.01
  const t512Pts = me.remdm_points.filter((p) => p.T === 512).sort((a, b) => a.entropy - b.entropy);
  if (t512Pts.length > 1) {
    const d = t512Pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.entropy).toFixed(1)} ${sy(p[metric]).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d, fill: "none", stroke: SERIES_COLOR.remdm, "stroke-width": 2.2 }));
  }

  // Vertical matched-entropy callouts for peak T=512 (eta=0.02) and T=1024 (loop)
  for (const pt of me.remdm_points) {
    const x = sx(pt.entropy);
    const y = sy(pt[metric]);
    const interpVal = metric === "mauve" ? pt.mdlm_interp_mauve : pt.mdlm_interp_ppl;

    if (interpVal != null && (pt.job === "remdm-loop_T1024_eta0.02" || pt.job === "remdm-cap_T512_eta0.02")) {
      const yBase = sy(interpVal);
      svg.appendChild(
        el("line", {
          x1: x,
          y1: y,
          x2: x,
          y2: yBase,
          stroke: SERIES_COLOR.remdm,
          "stroke-width": 1.2,
          "stroke-dasharray": "3 3",
          "stroke-opacity": 0.6,
        })
      );
      if (metric === "mauve" && pt.mauve_ratio) {
        svg.appendChild(
          el("text", {
            x: x + 6,
            y: (y + yBase) / 2 + 3,
            "font-size": 10.5,
            "font-weight": 600,
            "font-family": "var(--font-mono)",
            fill: SERIES_COLOR.remdm,
          }, `${pt.mauve_ratio.toFixed(2)}x`)
        );
      }
    }

    let marker;
    if (pt.T === 1024) {
      marker = el("polygon", {
        points: `${x},${y - 6.5} ${x + 6.5},${y} ${x},${y + 6.5} ${x - 6.5},${y}`,
        fill: SERIES_COLOR.remdm,
        stroke: "#ffffff",
        "stroke-width": 1.2,
      });
    } else if (pt.T === 128) {
      marker = el("polygon", {
        points: `${x},${y - 6} ${x + 5.5},${y + 5} ${x - 5.5},${y + 5}`,
        fill: SERIES_COLOR.remdm,
        stroke: "#ffffff",
        "stroke-width": 1.2,
      });
    } else {
      marker = el("circle", { cx: x, cy: y, r: 5, fill: SERIES_COLOR.remdm, stroke: "#ffffff", "stroke-width": 1.2 });
    }
    bindTip(marker, pt.label, [
      `Entropy: ${fmt(pt.entropy, 3)} nats`,
      `MAUVE: ${fmt(pt.mauve, 3)} (MDLM interp: ${fmt(pt.mdlm_interp_mauve, 3)}, ${pt.mauve_ratio ? pt.mauve_ratio.toFixed(2) + "x" : "-"})`,
      `Gen PPL: ${fmt(pt.gen_ppl, 1)} (MDLM interp: ${fmt(pt.mdlm_interp_ppl, 1)})`,
      `NFE: ${Math.round(pt.nfe)}`,
    ]);
    svg.appendChild(marker);

    // Non-overlapping direct labels for ReMDM series
    if (pt.job === "remdm-loop_T1024_eta0.02") {
      svg.appendChild(
        el("text", {
          x: x + 10,
          y: metric === "mauve" ? y + 4 : y + 14,
          "font-size": 11,
          "font-weight": 600,
          fill: SERIES_COLOR.remdm,
        }, "ReMDM-loop T=1024")
      );
    } else if (pt.job === "remdm-cap_T512_eta0.02" && metric === "mauve") {
      svg.appendChild(
        el("text", { x: x - 4, y: y - 12, "text-anchor": "middle", "font-size": 10.5, "font-weight": 600, fill: SERIES_COLOR.remdm }, "ReMDM-cap T=512 (eta=0.01..0.04)")
      );
    } else if (pt.job === "remdm-cap_T512_eta0.03" && metric === "gen_ppl") {
      svg.appendChild(
        el("text", { x: x + 10, y: y + 20, "text-anchor": "start", "font-size": 10.5, "font-weight": 600, fill: SERIES_COLOR.remdm }, "ReMDM-cap T=512")
      );
    } else if (pt.job === "remdm-cap_T128_eta0.04") {
      svg.appendChild(
        el("text", {
          x: x + 9,
          y: metric === "mauve" ? y - 6 : y + 14,
          "font-size": 10.5,
          fill: SERIES_COLOR.remdm,
        }, "ReMDM-cap T=128")
      );
    }
  }

  // Compact top legend
  svg.appendChild(el("circle", { cx: m.left + 8, cy: 14, r: 4, fill: SERIES_COLOR.remdm }));
  svg.appendChild(el("text", { x: m.left + 16, y: 18, "font-size": 10.5, fill: "#0F172A" }, "ReMDM (T=128 triangle, T=512 circles, T=1024 diamond)"));
  svg.appendChild(el("line", { x1: m.left + 324, y1: 14, x2: m.left + 344, y2: 14, stroke: SERIES_COLOR.mdlm, "stroke-width": 2 }));
  svg.appendChild(el("text", { x: m.left + 350, y: 18, "font-size": 10.5, fill: "#475569" }, "MDLM p-sweep (0.8 / 0.85 / 0.9)"));

  host.appendChild(svg);
}

export function renderNfeChart(container, opts = {}) {
  const host = resolveContainer(container);
  if (!host) return;
  host.innerHTML = "";

  const me = opts.data || opts.matchedEntropy || null;
  if (!me) return;

  const g1 = me.nfe_2000 || [];
  const g2 = me.nfe_1000 || [];
  const allItems = [...g1, ...g2];
  const hasMetric = (k) => allItems.some((it) => typeof it[k] === "number" && Number.isFinite(it[k]));
  let metric = opts.metric || "mauve";
  if (!hasMetric(metric)) metric = ["mauve", "gen_ppl", "entropy"].find(hasMetric) || "mauve";
  const meta = NFE_METRICS[metric] || NFE_METRICS.mauve;
  const W = 520;
  const barH = 22;
  const rowGap = 9;
  const leftM = 178;
  const rightM = 108;
  const innerW = W - leftM - rightM;
  const h1 = 26 + g1.length * (barH + rowGap);
  const h2 = 26 + g2.length * (barH + rowGap);
  const headH = 22;
  const H = headH + 8 + h1 + 24 + h2 + 12;

  const svg = el("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": `Matched compute NFE comparison, bars show ${meta.label}`,
  });

  svg.appendChild(
    el("text", { x: 8, y: 12, "font-size": 11, "font-weight": 600, fill: "#0F172A" }, `Bars: ${meta.label} (${meta.hint})`)
  );
  let fx = W - 8;
  for (const item of [
    { label: "MDLM", color: SERIES_COLOR.mdlm },
    { label: "ReMDM", color: SERIES_COLOR.remdm },
  ]) {
    fx -= item.label.length * 6 + 24;
    svg.appendChild(el("rect", { x: fx, y: 5, width: 10, height: 8, rx: 1, fill: item.color }));
    svg.appendChild(el("text", { x: fx + 14, y: 12, "font-size": 10.5, fill: "#475569" }, item.label));
  }

  function drawPanel(items, title, yStart, maxVal) {
    svg.appendChild(el("text", { x: 8, y: yStart + 14, "font-size": 11.5, "font-weight": 600, fill: "#0F172A" }, title));
    svg.appendChild(el("line", { x1: leftM, y1: yStart + 20, x2: leftM, y2: yStart + 20 + items.length * (barH + rowGap) - rowGap, stroke: "#DCE2EA" }));
    items.forEach((it, i) => {
      const y = yStart + 24 + i * (barH + rowGap);
      const raw = it[metric];
      const val = Number.isFinite(raw) ? raw : 0;
      const bw = Math.max(2, (val / maxVal) * innerW);
      const color = SERIES_COLOR[it.family] || "#475569";

      svg.appendChild(el("text", { x: leftM - 8, y: y + barH / 2 + 4, "text-anchor": "end", "font-size": 11, fill: "#0F172A" }, it.label));
      const rect = el("rect", { x: leftM, y, width: bw, height: barH, rx: 2, fill: color });
      bindTip(rect, it.label, [
        `Sample size: n = ${it.n}`,
        `NFE: ${Number.isFinite(it.nfe) ? Math.round(it.nfe) : "-"} network passes`,
        `MAUVE: ${fmt(it.mauve, 3)}`,
        `Gen PPL: ${fmt(it.gen_ppl, 1)}`,
        `Entropy: ${fmt(it.entropy, 3)} nats`,
      ]);
      svg.appendChild(rect);
      svg.appendChild(
        el("text", {
          x: leftM + bw + 7,
          y: y + barH / 2 + 4,
          "font-size": 10.5,
          "font-family": "var(--font-mono)",
          fill: "#0F172A",
        }, `${fmt(raw, meta.digits)} (${Number.isFinite(it.nfe) ? Math.round(it.nfe) : "-"} NFE)`)
      );
    });
  }

  const maxOf = (items) =>
    Math.max(0.0001, ...items.map((it) => (Number.isFinite(it[metric]) ? it[metric] : 0))) * 1.06;
  const y1 = headH + 4;
  drawPanel(g1, nfePanelTitle(g1, "ReMDM-cap T=512 beats MDLM T=1024 with fewer passes"), y1, maxOf(g1));
  svg.appendChild(el("line", { x1: 8, y1: y1 + h1 + 8, x2: W - 8, y2: y1 + h1 + 8, stroke: "#DCE2EA" }));
  drawPanel(g2, nfePanelTitle(g2, "MDLM T=2048 saturation vs ReMDM-loop"), y1 + h1 + 18, maxOf(g2));

  host.appendChild(svg);
}

/* ============================================================
 * Sub-tab 3: Corruption Diagnostic (dynamic from /api/results)
 * ============================================================ */
export function renderDiagnosticProse(data) {
  const diag = data?.diagnostic;
  if (!diag) return;
  const byId = Object.fromEntries((diag.signals || []).map((s) => [s.id, s]));
  const raw = byId.raw;
  const placed = byId.placed;
  const repredict = byId.repredict;

  const capEl = document.getElementById("diag-caption");
  if (capEl) {
    const blocks = Number.isFinite(diag.blocks) ? diag.blocks.toLocaleString() : "-";
    const pct = Number.isFinite(diag.corrupt_frac) ? `${Math.round(diag.corrupt_frac * 100)}%` : "5%";
    const toks = Number.isFinite(diag.n_tokens) ? diag.n_tokens.toLocaleString() : "-";
    capEl.textContent =
      `Corrupting ${pct} of tokens across ${blocks} OpenWebText validation blocks (${toks} scored tokens) ` +
      `with unigram replacements tests how accurately MDLM can identify errors for remasking.`;
  }

  const rawEl = document.getElementById("diag-prose-raw");
  if (rawEl && raw) {
    rawEl.innerHTML =
      `<strong>Raw logits (${fmt(raw.auroc, 3)} AUROC, ${(raw.coverage * 100).toFixed(1)}% coverage):</strong> ` +
      `${escHtml(raw.note || "Direct denoiser logits on unmasked tokens lag because SUBS carry-over never trains unmasked positions.")}`;
  }

  const placedEl = document.getElementById("diag-prose-placed");
  if (placedEl && placed) {
    placedEl.innerHTML =
      `<strong>Placed confidence (${fmt(placed.auroc, 3)} AUROC, ${(placed.coverage * 100).toFixed(2)}% coverage):</strong> ` +
      `${escHtml(placed.note || "ReMDM-conf caches unmask-time confidence from a partial context, improving error detection substantially.")}`;
  }

  const repEl = document.getElementById("diag-prose-repredict");
  if (repEl && repredict) {
    const gap = placed ? (repredict.auroc - placed.auroc).toFixed(3) : null;
    const extra = gap !== null ? ` (+${gap} AUROC over placed confidence).` : "";
    repEl.innerHTML =
      `<strong>Re-prediction (${fmt(repredict.auroc, 3)} AUROC, ${(repredict.coverage * 100).toFixed(1)}% coverage):</strong> ` +
      `${escHtml(repredict.note || "Re-masking a small probe lets the bidirectional model score tokens with near-full context.")}${escHtml(extra)}`;
  }
}

export function renderDiagnostic(data) {
  renderDiagnosticProse(data);
  const host = document.getElementById("chart-diagnostic");
  const tableEl = document.getElementById("table-diagnostic");
  if (!host || !tableEl) return;
  host.innerHTML = "";

  const diag = data.diagnostic;
  const signals = diag.signals || [];
  const colors = { repredict: "#1D4ED8", placed: "#0F766E", raw: "#64748B" };

  const W = 580;
  const H = 250;
  const m = { top: 24, right: 64, bottom: 42, left: 196 };
  const iw = W - m.left - m.right;
  const ih = H - m.top - m.bottom;

  const minV = 0.5;
  const maxV = 1.0;
  const sx = (v) => m.left + ((v - minV) / (maxV - minV)) * iw;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Corruption diagnostic AUROC" });
  svg.appendChild(el("rect", { x: m.left, y: m.top, width: iw, height: ih, fill: "#ffffff", stroke: "#DCE2EA" }));

  for (const tk of [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) {
    const x = sx(tk);
    svg.appendChild(el("line", { x1: x, y1: m.top, x2: x, y2: m.top + ih, stroke: tk === 0.5 ? "#94A3B8" : "#EEF2F6", "stroke-dasharray": tk === 0.5 ? "3 3" : null }));
    svg.appendChild(el("text", { x, y: m.top + ih + 17, "text-anchor": "middle", "font-size": 10.5, fill: "#475569", "font-family": "var(--font-mono)" }, tk.toFixed(2)));
  }
  svg.appendChild(el("text", { x: m.left + iw / 2, y: H - 6, "text-anchor": "middle", "font-size": 11.5, fill: "#475569" }, "ROC AUC (0.50 = random chance, 1.00 = perfect detection)"));

  const slotH = ih / signals.length;
  const barH = 32;
  signals.forEach((sig, i) => {
    const cy = m.top + i * slotH + slotH / 2;
    const by = cy - barH / 2;
    const bw = Math.max(2, sx(sig.auroc) - m.left);
    const fill = colors[sig.id] || "#475569";

    svg.appendChild(el("text", { x: m.left - 10, y: cy + 4, "text-anchor": "end", "font-size": 12, fill: "#0F172A" }, sig.label));
    const rect = el("rect", { x: m.left, y: by, width: bw, height: barH, rx: 2, fill });
    bindTip(rect, sig.label, [
      `AUROC: ${fmt(sig.auroc, 4)}`,
      `Scored coverage: ${(sig.coverage * 100).toFixed(2)}%`,
      sig.note,
    ]);
    svg.appendChild(rect);
    svg.appendChild(
      el("text", {
        x: m.left + bw + 8,
        y: cy + 4,
        "font-size": 12,
        "font-weight": 600,
        "font-family": "var(--font-mono)",
        fill: "#0F172A",
      }, fmt(sig.auroc, 3))
    );
  });

  host.appendChild(svg);

  let html = `
    <thead>
      <tr>
        <th>Signal</th>
        <th>AUROC</th>
        <th>Coverage</th>
      </tr>
    </thead>
    <tbody>
  `;
  for (const sig of signals) {
    html += `<tr>
      <td><span class="series-dot" style="background:${colors[sig.id]}"></span>${escHtml(sig.label)}</td>
      <td class="num">${fmt(sig.auroc, 4)}</td>
      <td class="num">${(sig.coverage * 100).toFixed(2)}%</td>
    </tr>`;
  }
  html += "</tbody>";
  tableEl.innerHTML = html;
}

/* ============================================================
 * Sub-tab 4: TinyStories Ablation (45,000 steps)
 * ============================================================ */
export function renderTinyStories(data) {
  const host = document.getElementById("chart-tinystories");
  const tableEl = document.getElementById("table-tinystories");
  if (!host || !tableEl) return;
  host.innerHTML = "";

  const ts = data.tinystories;
  const curves = ts.curves || {};
  const runs = [
    { id: "ts_cont", label: "ts_cont (Continuous SUBS)", color: SERIES_COLOR.ts_cont, dash: null },
    { id: "ts_disc", label: "ts_disc (Discrete SUBS)", color: SERIES_COLOR.ts_disc, dash: "5 3" },
    { id: "ts_disc_nocarry", label: "ts_disc_nocarry (No carry-over)", color: SERIES_COLOR.ts_disc_nocarry, dash: "2 2" },
  ];

  const W = 600;
  const H = 370;
  const m = { top: 34, right: 24, bottom: 44, left: 52 };
  const iw = W - m.left - m.right;
  const ih = H - m.top - m.bottom;

  const xMin = 0;
  const xMax = 46000;
  const yMin = 5.4;
  const yMax = 16.6;
  const sx = (v) => m.left + ((v - xMin) / (xMax - xMin)) * iw;
  const sy = (v) => m.top + ih - ((v - yMin) / (yMax - yMin)) * ih;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "TinyStories validation perplexity curves" });
  svg.appendChild(el("rect", { x: m.left, y: m.top, width: iw, height: ih, fill: "#ffffff", stroke: "#DCE2EA" }));

  // Legend
  let lx = m.left;
  for (const r of runs) {
    svg.appendChild(el("line", { x1: lx, y1: 15, x2: lx + 18, y2: 15, stroke: r.color, "stroke-width": 2.2, "stroke-dasharray": r.dash }));
    svg.appendChild(el("text", { x: lx + 23, y: 19, "font-size": 10.5, fill: "#0F172A" }, r.label));
    lx += r.label.length * 5.6 + 38;
  }

  for (const xt of [0, 10000, 20000, 30000, 40000, 45000]) {
    const x = sx(xt);
    svg.appendChild(el("line", { x1: x, y1: m.top, x2: x, y2: m.top + ih, stroke: "#EEF2F6" }));
    svg.appendChild(el("text", { x, y: m.top + ih + 17, "text-anchor": "middle", "font-size": 10.5, fill: "#475569", "font-family": "var(--font-mono)" }, xt === 0 ? "0" : `${xt / 1000}k`));
  }
  for (const yt of [6, 8, 10, 12, 14, 16]) {
    const y = sy(yt);
    svg.appendChild(el("line", { x1: m.left, y1: y, x2: m.left + iw, y2: y, stroke: "#EEF2F6" }));
    svg.appendChild(el("text", { x: m.left - 8, y: y + 4, "text-anchor": "end", "font-size": 10.5, fill: "#475569", "font-family": "var(--font-mono)" }, String(yt)));
  }

  svg.appendChild(el("text", { x: m.left + iw / 2, y: H - 8, "text-anchor": "middle", "font-size": 11.5, fill: "#475569" }, "Training steps (batch 64, length 256)"));
  svg.appendChild(
    el("text", {
      x: 15,
      y: m.top + ih / 2,
      "text-anchor": "middle",
      "font-size": 11.5,
      fill: "#475569",
      transform: `rotate(-90 15 ${m.top + ih / 2})`,
    }, "Validation Perplexity")
  );

  for (const r of runs) {
    const pts = curves[r.id] || [];
    if (!pts.length) continue;
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.step).toFixed(1)} ${sy(p.val_ppl).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d, fill: "none", stroke: r.color, "stroke-width": 2.1, "stroke-dasharray": r.dash }));
    const last = pts[pts.length - 1];
    svg.appendChild(el("circle", { cx: sx(last.step), cy: sy(last.val_ppl), r: 3.5, fill: r.color }));
  }

  // Interactive vertical step crosshair
  const steps = (curves.ts_cont || []).map((p) => p.step);
  const byRunStep = {};
  for (const r of runs) {
    byRunStep[r.id] = new Map((curves[r.id] || []).map((p) => [p.step, p]));
  }
  const hoverLine = el("line", { x1: m.left, y1: m.top, x2: m.left, y2: m.top + ih, stroke: "#94A3B8", "stroke-dasharray": "3 3", visibility: "hidden" });
  svg.appendChild(hoverLine);

  const overlay = el("rect", { x: m.left, y: m.top, width: iw, height: ih, fill: "transparent", style: "cursor: crosshair" });
  overlay.addEventListener("mousemove", (ev) => {
    const rect = svg.getBoundingClientRect();
    const svgX = ((ev.clientX - rect.left) / rect.width) * W;
    const stepEst = xMin + ((svgX - m.left) / iw) * (xMax - xMin);
    if (!steps.length) return;
    let nearest = steps[0];
    let bestD = Math.abs(stepEst - nearest);
    for (const st of steps) {
      const dist = Math.abs(stepEst - st);
      if (dist < bestD) {
        bestD = dist;
        nearest = st;
      }
    }
    const nx = sx(nearest);
    hoverLine.setAttribute("x1", String(nx));
    hoverLine.setAttribute("x2", String(nx));
    hoverLine.setAttribute("visibility", "visible");
    const lines = runs.map((r) => {
      const pt = byRunStep[r.id].get(nearest);
      return `${r.id}: ${pt ? pt.val_ppl.toFixed(3) : "-"} PPL`;
    });
    showTooltip(ev, `Step ${nearest.toLocaleString()}`, lines);
  });
  overlay.addEventListener("mouseleave", () => {
    hoverLine.setAttribute("visibility", "hidden");
    hideTooltip();
  });
  svg.appendChild(overlay);

  host.appendChild(svg);

  let html = `
    <thead>
      <tr>
        <th>Run (45k steps)</th>
        <th>T4 hrs</th>
        <th>Cont. PPL</th>
        <th>Disc. PPL</th>
        <th>t=0 NLL</th>
      </tr>
    </thead>
    <tbody>
  `;
  for (const row of ts.eval_table || []) {
    const color = SERIES_COLOR[row.id] || "#475569";
    html += `<tr>
      <td><span class="series-dot" style="background:${color}"></span>${escHtml(row.id)}</td>
      <td class="num">${fmt(row.hours, 2)}</td>
      <td class="num">${fmt(row.cont_subs_ppl, 3)}</td>
      <td class="num">${fmt(row.disc_subs_ppl, 3)}</td>
      <td class="num">${fmt(row.t0_recon_nll, 4)}</td>
    </tr>`;
  }
  html += "</tbody>";
  tableEl.innerHTML = html;
}

/* ============================================================
 * Sampler View: Live Diffusion Dynamics Chart (scrubbable SVG)
 * ============================================================ */
export function renderDynamicsChart(container, opts = {}) {
  const host = resolveContainer(container);
  if (!host) return;
  const summaryEl = document.getElementById("dynamics-summary");
  const run = opts.run;
  const viewIdx = Number(opts.viewIdx ?? 0);
  const onScrub = typeof opts.onScrub === "function" ? opts.onScrub : null;

  if (!run || !run.meta) {
    host.innerHTML = "";
    if (summaryEl) summaryEl.textContent = "No trace loaded";
    return;
  }

  const L = Math.max(1, Number(run.meta.length || 1));
  const isCompare = run.meta.mode === "compare";
  const frames = run.frames || [];
  const totalSlots = run.streaming
    ? Math.max(1, Number(run.meta.steps || 0), frames.length)
    : Math.max(1, frames.length);
  const fixedL = run.fixedSet ? run.fixedSet.size : 0;
  const fixedR = run.rightFixedSet ? run.rightFixedSet.size : fixedL;

  const leftMask = [((L - fixedL) / L) * 100];
  const rightMask = isCompare ? [((L - fixedR) / L) * 100] : [];
  const remaskBars = [0];
  const unmaskedCounts = [0];

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const lp = f.panes?.left;
    const rp = f.panes?.right;
    leftMask.push(lp ? (Number(lp.masked) / L) * 100 : leftMask[leftMask.length - 1]);
    if (isCompare) {
      rightMask.push(rp ? (Number(rp.masked) / L) * 100 : rightMask[rightMask.length - 1]);
    }
    const rLeft = lp ? (lp.remask_count ?? lp.remasked?.length ?? 0) : 0;
    const rRight = isCompare && rp ? (rp.remask_count ?? rp.remasked?.length ?? 0) : 0;
    remaskBars.push(Math.max(rLeft, rRight));
    const uLeft = lp ? (lp.changes?.length ?? 0) : 0;
    const uRight = isCompare && rp ? (rp.changes?.length ?? 0) : 0;
    unmaskedCounts.push(isCompare ? Math.max(uLeft, uRight) : uLeft);
  }

  const clampedIdx = Math.max(0, Math.min(frames.length, viewIdx));
  const curStep = clampedIdx > 0 ? frames[clampedIdx - 1].step : 0;
  if (summaryEl) {
    const lp = clampedIdx > 0 ? frames[clampedIdx - 1].panes?.left : null;
    const rp = isCompare && clampedIdx > 0 ? frames[clampedIdx - 1].panes?.right : null;
    const curMaskL = leftMask[clampedIdx] ?? 100;
    const curUnmask = (lp?.changes?.length ?? 0) + (rp?.changes?.length ?? 0);
    const curRemask = (lp ? (lp.remask_count ?? lp.remasked?.length ?? 0) : 0) + (rp ? (rp.remask_count ?? rp.remasked?.length ?? 0) : 0);
    if (isCompare) {
      const curMaskR = rightMask[clampedIdx] ?? 100;
      summaryEl.textContent =
        `Step ${curStep}: L ${curMaskL.toFixed(0)}% · R ${curMaskR.toFixed(0)}% masked · ${curUnmask} unmasked · ${curRemask} remasked`;
    } else {
      summaryEl.textContent =
        `Step ${curStep}: ${curMaskL.toFixed(0)}% masked · ${curUnmask} unmasked · ${curRemask} remasked`;
    }
  }

  const W = 920;
  const H = 104;
  const m = { top: 18, right: 16, bottom: 20, left: 42 };
  const iw = W - m.left - m.right;
  const ih = H - m.top - m.bottom;

  const sx = (idx) => m.left + (idx / totalSlots) * iw;
  const syMask = (pct) => m.top + ih - (Math.max(0, Math.min(100, pct)) / 100) * ih;
  const maxRemask = remaskBars.reduce((acc, v) => (v > acc ? v : acc), 1);
  const barMaxH = ih * 0.42;

  const svg = el("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "Diffusion masked percentage and remasking events across steps",
  });
  svg.appendChild(el("rect", { x: m.left, y: m.top, width: iw, height: ih, fill: "#ffffff", stroke: "#DCE2EA" }));

  for (const pct of [0, 50, 100]) {
    const y = syMask(pct);
    svg.appendChild(el("line", { x1: m.left, y1: y, x2: m.left + iw, y2: y, stroke: "#EEF2F6" }));
    svg.appendChild(
      el("text", { x: m.left - 6, y: y + 3.5, "text-anchor": "end", "font-size": 9.5, "font-family": "var(--font-mono)", fill: "#64748B" }, `${pct}%`)
    );
  }

  // Inline legend along top
  let lx = m.left;
  svg.appendChild(el("line", { x1: lx, y1: 9, x2: lx + 14, y2: 9, stroke: SERIES_COLOR.mdlm, "stroke-width": 2 }));
  svg.appendChild(el("text", { x: lx + 18, y: 12.5, "font-size": 10, fill: "#475569" }, isCompare ? "Left masked %" : "Masked %"));
  lx += isCompare ? 102 : 82;
  if (isCompare) {
    svg.appendChild(el("line", { x1: lx, y1: 9, x2: lx + 14, y2: 9, stroke: SERIES_COLOR.remdm, "stroke-width": 2 }));
    svg.appendChild(el("text", { x: lx + 18, y: 12.5, "font-size": 10, fill: "#475569" }, "Right masked %"));
    lx += 108;
  }
  svg.appendChild(el("rect", { x: lx, y: 5, width: 10, height: 8, rx: 1, fill: "#D97706", "fill-opacity": 0.6 }));
  svg.appendChild(el("text", { x: lx + 14, y: 12.5, "font-size": 10, fill: "#475569" }, "Remasks / step"));

  // Remask bars along bottom
  const barW = Math.max(1.5, Math.min(6, iw / Math.max(1, totalSlots) - 0.5));
  for (let i = 1; i < remaskBars.length; i++) {
    const c = remaskBars[i];
    if (c <= 0) continue;
    const bh = Math.max(2, (c / maxRemask) * barMaxH);
    svg.appendChild(
      el("rect", {
        x: (sx(i) - barW / 2).toFixed(1),
        y: (m.top + ih - bh).toFixed(1),
        width: barW.toFixed(1),
        height: bh.toFixed(1),
        fill: "#D97706",
        "fill-opacity": 0.55,
      })
    );
  }

  // Masked % curves
  const buildPath = (arr) =>
    arr.map((v, i) => `${i === 0 ? "M" : "L"} ${sx(i).toFixed(1)} ${syMask(v).toFixed(1)}`).join(" ");
  if (leftMask.length > 1) {
    svg.appendChild(el("path", { d: buildPath(leftMask), fill: "none", stroke: SERIES_COLOR.mdlm, "stroke-width": 1.8 }));
  }
  if (isCompare && rightMask.length > 1) {
    svg.appendChild(el("path", { d: buildPath(rightMask), fill: "none", stroke: SERIES_COLOR.remdm, "stroke-width": 1.8 }));
  }

  // X-axis step labels
  const totalT = Number(run.meta.steps || frames.length || 0);
  svg.appendChild(el("text", { x: m.left, y: H - 5, "font-size": 9.5, "font-family": "var(--font-mono)", fill: "#64748B" }, "0"));
  if (totalT > 0) {
    svg.appendChild(el("text", { x: m.left + iw / 2, y: H - 5, "text-anchor": "middle", "font-size": 9.5, "font-family": "var(--font-mono)", fill: "#64748B" }, `step ${Math.round(totalT / 2)}`));
    svg.appendChild(el("text", { x: m.left + iw, y: H - 5, "text-anchor": "end", "font-size": 9.5, "font-family": "var(--font-mono)", fill: "#64748B" }, `T=${totalT}`));
  }

  // Live playhead line
  const px = sx(clampedIdx);
  svg.appendChild(el("line", { x1: px, y1: m.top, x2: px, y2: m.top + ih, stroke: "#0F172A", "stroke-width": 1.5, "stroke-dasharray": "3 2" }));
  svg.appendChild(el("circle", { cx: px, cy: syMask(leftMask[clampedIdx] ?? 100), r: 3.2, fill: SERIES_COLOR.mdlm, stroke: "#ffffff", "stroke-width": 1 }));
  if (isCompare) {
    svg.appendChild(el("circle", { cx: px, cy: syMask(rightMask[clampedIdx] ?? 100), r: 3.2, fill: SERIES_COLOR.remdm, stroke: "#ffffff", "stroke-width": 1 }));
  }

  // Interactive click + drag scrub overlay
  const hit = el("rect", {
    x: m.left,
    y: m.top,
    width: iw,
    height: ih,
    fill: "transparent",
    style: onScrub ? "cursor: ew-resize" : "cursor: default",
  });
  if (onScrub && frames.length > 0) {
    let dragging = false;
    const idxFromEvent = (ev) => {
      const rect = svg.getBoundingClientRect();
      const svgX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W;
      const frac = Math.max(0, Math.min(1, (svgX - m.left) / iw));
      return Math.min(frames.length, Math.round(frac * totalSlots));
    };
    hit.addEventListener("pointerdown", (ev) => {
      dragging = true;
      hit.setPointerCapture?.(ev.pointerId);
      onScrub(idxFromEvent(ev));
    });
    hit.addEventListener("pointermove", (ev) => {
      const i = idxFromEvent(ev);
      const st = i > 0 ? frames[i - 1].step : 0;
      const lines = [`Left masked: ${(leftMask[i] ?? 0).toFixed(1)}%`];
      if (isCompare) lines.push(`Right masked: ${(rightMask[i] ?? 0).toFixed(1)}%`);
      lines.push(`Remasks this step: ${remaskBars[i] ?? 0}`);
      showTooltip(ev, `Step ${st}`, lines);
      if (dragging) onScrub(i);
    });
    hit.addEventListener("pointerup", () => {
      dragging = false;
    });
    hit.addEventListener("pointercancel", () => {
      dragging = false;
    });
    hit.addEventListener("pointerleave", () => {
      dragging = false;
      hideTooltip();
    });
  }
  svg.appendChild(hit);

  host.innerHTML = "";
  host.appendChild(svg);
}

/* ============================================================
 * Sub-tab 5: Tuning Sweep (Entropy vs Gen-PPL / Mean NFE)
 * ============================================================ */
const TUNING_SAMPLER_COLOR = {
  "remdm-repredict": "#1D4ED8",
  "remdm-loop": "#0F766E",
  "remdm-cap": "#0369A1",
  "remdm-conf": "#D97706",
  "remdm-rescale": "#7C3AED",
  mdlm: "#64748B",
  fb: "#BE123C",
};

export function renderTuning(data, metric = "gen_ppl", sortState = { key: "gen_ppl_mean", dir: "asc" }, onSort = null) {
  const tuning = data?.tuning;
  const host = document.getElementById("chart-tuning");
  const tableEl = document.getElementById("table-tuning");
  const capEl = document.getElementById("tuning-caption");
  if (!tuning || !host || !tableEl) return;

  const rows = Array.isArray(tuning.results) ? tuning.results : [];
  const hasPpl = rows.some((r) => typeof r.gen_ppl_mean === "number" && Number.isFinite(r.gen_ppl_mean));
  const effMetric = metric === "gen_ppl" && hasPpl ? "gen_ppl" : "nfe";
  const yField = effMetric === "gen_ppl" ? "gen_ppl_mean" : "nfe_mean";

  if (capEl) {
    const cm = tuning.checkpoint_meta || {};
    const parts = [];
    if (cm.source) parts.push(`Checkpoint: ${cm.source}`);
    if (tuning.steps) parts.push(`T = ${tuning.steps}`);
    if (tuning.n_samples) parts.push(`n = ${tuning.n_samples}`);
    if (tuning.eval_model && hasPpl) parts.push(`eval = ${tuning.eval_model}`);
    if (tuning.diagnostic?.repredict?.auroc) {
      parts.push(
        `diagnostic AUROC: raw ${fmt(tuning.diagnostic.raw?.auroc, 3)} / placed ${fmt(tuning.diagnostic.placed?.auroc, 3)} / repredict ${fmt(tuning.diagnostic.repredict?.auroc, 3)}`
      );
    }
    capEl.textContent = parts.join(" · ") || "Inference-time sampler tuning sweep.";
  }

  host.innerHTML = "";
  const validPts = rows.filter(
    (r) => Number.isFinite(r.entropy_mean) && Number.isFinite(r[yField])
  );
  if (validPts.length) {
    const W = 580;
    const H = 370;
    const m = { top: 30, right: 24, bottom: 46, left: 58 };
    const iw = W - m.left - m.right;
    const ih = H - m.top - m.bottom;

    const xs = validPts.map((r) => r.entropy_mean);
    const ys = validPts.map((r) => r[yField]);
    const xPad = Math.max(0.03, (Math.max(...xs) - Math.min(...xs)) * 0.14);
    const yPad = Math.max(effMetric === "gen_ppl" ? 2.5 : 2.0, (Math.max(...ys) - Math.min(...ys)) * 0.14);
    const xMin = Math.min(...xs) - xPad;
    const xMax = Math.max(...xs) + xPad;
    const yMin = Math.max(0, Math.min(...ys) - yPad);
    const yMax = Math.max(...ys) + yPad;

    const sx = (v) => m.left + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * iw;
    const sy = (v) => m.top + ih - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ih;

    const svg = el("svg", {
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": `Tuning sweep entropy vs ${effMetric === "gen_ppl" ? "Gen PPL" : "Mean NFE"}`,
    });
    svg.appendChild(el("rect", { x: m.left, y: m.top, width: iw, height: ih, fill: "#ffffff", stroke: "#DCE2EA" }));

    for (let i = 0; i <= 4; i++) {
      const xv = xMin + (i / 4) * (xMax - xMin);
      const x = sx(xv);
      svg.appendChild(el("line", { x1: x, y1: m.top, x2: x, y2: m.top + ih, stroke: "#EEF2F6" }));
      svg.appendChild(el("text", { x, y: m.top + ih + 17, "text-anchor": "middle", "font-size": 10.5, "font-family": "var(--font-mono)", fill: "#475569" }, xv.toFixed(2)));
    }
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + (i / 4) * (yMax - yMin);
      const y = sy(yv);
      svg.appendChild(el("line", { x1: m.left, y1: y, x2: m.left + iw, y2: y, stroke: "#EEF2F6" }));
      svg.appendChild(el("text", { x: m.left - 8, y: y + 4, "text-anchor": "end", "font-size": 10.5, "font-family": "var(--font-mono)", fill: "#475569" }, yv.toFixed(effMetric === "gen_ppl" ? 1 : 0)));
    }

    svg.appendChild(el("text", { x: m.left + iw / 2, y: H - 8, "text-anchor": "middle", "font-size": 11.5, fill: "#475569" }, "Unigram Entropy (nats, higher is more diverse)"));
    svg.appendChild(
      el("text", {
        x: 16,
        y: m.top + ih / 2,
        "text-anchor": "middle",
        "font-size": 11.5,
        fill: "#475569",
        transform: `rotate(-90 16 ${m.top + ih / 2})`,
      }, effMetric === "gen_ppl" ? "Gen PPL (lower is better)" : "Mean NFE (lower is faster)")
    );

    // Pareto frontier envelope
    const paretoPts = validPts
      .filter((r) => r.pareto)
      .sort((a, b) => a.entropy_mean - b.entropy_mean);
    if (paretoPts.length >= 2) {
      const d = paretoPts
        .map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.entropy_mean).toFixed(1)} ${sy(p[yField]).toFixed(1)}`)
        .join(" ");
      svg.appendChild(el("path", { d, fill: "none", stroke: "#0F172A", "stroke-width": 1.3, "stroke-dasharray": "4 3", "stroke-opacity": 0.7 }));
    }

    // Legend for samplers present
    const seenSamplers = [...new Set(validPts.map((r) => r.sampler))];
    let lx = m.left;
    for (const s of seenSamplers) {
      const col = TUNING_SAMPLER_COLOR[s] || "#475569";
      svg.appendChild(el("circle", { cx: lx + 4, cy: 14, r: 4, fill: col }));
      svg.appendChild(el("text", { x: lx + 12, y: 18, "font-size": 10, fill: "#0F172A" }, s));
      lx += s.length * 5.8 + 24;
    }

    // Scatter points
    for (const r of validPts) {
      const cx = sx(r.entropy_mean);
      const cy = sy(r[yField]);
      const col = TUNING_SAMPLER_COLOR[r.sampler] || "#475569";
      if (r.pareto) {
        svg.appendChild(el("circle", { cx, cy, r: 8, fill: "none", stroke: "#0F172A", "stroke-width": 1.4 }));
      }
      const pt = el("circle", { cx, cy, r: r.pareto ? 5 : 4.2, fill: col, stroke: "#ffffff", "stroke-width": 1.1 });
      const lines = [
        `Sampler: ${r.sampler} (p=${fmt(r.nucleus_p, 2)}, eta=${fmt(r.eta, 2)})`,
        `Entropy: ${fmt(r.entropy_mean, 3)} nats`,
      ];
      if (Number.isFinite(r.gen_ppl_mean)) {
        lines.push(`Gen PPL: ${fmt(r.gen_ppl_mean, 2)} (median ${fmt(r.gen_ppl_median, 2)})`);
      }
      lines.push(`Mean NFE: ${fmt(r.nfe_mean, 1)} (${fmt(r.sec_per_sample, 2)} s/sample)`);
      if (r.pareto) lines.push("Pareto frontier");
      bindTip(pt, r.config_id, lines);
      svg.appendChild(pt);

      if (r.pareto) {
        const anchor = cx > m.left + iw * 0.72 ? "end" : "start";
        const dx = anchor === "end" ? -10 : 10;
        svg.appendChild(
          el("text", { x: cx + dx, y: cy - 8, "text-anchor": anchor, "font-size": 9.8, "font-weight": 600, fill: "#0F172A" }, r.config_id)
        );
      }
    }
    host.appendChild(svg);
  }

  // Sortable booktabs table
  const cols = [
    { key: "config_id", label: "Config", num: false },
    { key: "entropy_mean", label: "Entropy", num: true },
    ...(hasPpl ? [{ key: "gen_ppl_mean", label: "Gen PPL", num: true }] : []),
    { key: "nfe_mean", label: "NFE", num: true },
    { key: "sec_per_sample", label: "s/samp", num: true },
    { key: "pareto", label: "Pareto", num: false },
  ];

  const activeKey = cols.some((c) => c.key === sortState?.key)
    ? sortState.key
    : hasPpl
      ? "gen_ppl_mean"
      : "nfe_mean";
  const dir = sortState?.dir === "desc" ? "desc" : "asc";

  const sorted = [...rows].sort((a, b) => {
    const av = a[activeKey];
    const bv = b[activeKey];
    if (typeof av === "string" || typeof bv === "string") {
      const cmp = String(av ?? "").localeCompare(String(bv ?? ""));
      return dir === "asc" ? cmp : -cmp;
    }
    const na = Number(av);
    const nb = Number(bv);
    const aOk = Number.isFinite(na);
    const bOk = Number.isFinite(nb);
    if (!aOk && !bOk) return 0;
    if (!aOk) return 1;
    if (!bOk) return -1;
    return dir === "asc" ? na - nb : nb - na;
  });

  let html = "<thead><tr>";
  for (const col of cols) {
    const isCur = col.key === activeKey;
    const ind = isCur ? (dir === "asc" ? "▲" : "▼") : "";
    html += `<th class="sortable" data-sort-key="${col.key}" aria-sort="${isCur ? (dir === "asc" ? "ascending" : "descending") : "none"}">${escHtml(col.label)}<span class="sort-ind">${ind}</span></th>`;
  }
  html += "</tr></thead><tbody>";

  for (const r of sorted) {
    const col = TUNING_SAMPLER_COLOR[r.sampler] || "#475569";
    const rowCls = r.pareto ? ' class="row-highlight"' : "";
    html += `<tr${rowCls}>
      <td><span class="series-dot" style="background:${col}"></span>${escHtml(r.config_id)}</td>
      <td class="num">${fmt(r.entropy_mean, 3)}</td>
      ${hasPpl ? `<td class="num">${fmt(r.gen_ppl_mean, 2)}</td>` : ""}
      <td class="num">${fmt(r.nfe_mean, 1)}</td>
      <td class="num">${fmt(r.sec_per_sample, 2)}</td>
      <td class="num">${r.pareto ? "*" : ""}</td>
    </tr>`;
  }
  html += "</tbody>";
  tableEl.innerHTML = html;

  if (typeof onSort === "function") {
    tableEl.querySelectorAll("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sortKey;
        const nextDir = key === activeKey ? (dir === "asc" ? "desc" : "asc") : key === "entropy_mean" || key === "pareto" ? "desc" : "asc";
        onSort({ key, dir: nextDir });
      });
    });
  }
}
