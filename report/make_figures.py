"""Generate vector PDF (and preview PNG) figures for the ReMDM final report.

Reads directly from demo_ui/results_snapshot.json and demo_ui/tuning_snapshot.json
plus docs/tuning_results.md values so every plotted point matches measured artifacts.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Shared academic palette matching the interactive workbench
C_MDLM = "#64748B"
C_FB = "#0F766E"
C_REMDM = "#1D4ED8"
C_AR = "#BE123C"
C_HUMAN = "#0F172A"
C_ACCENT = "#D97706"
C_GRID = "#E2E8F0"
C_INK = "#0F172A"
C_SUB = "#475569"


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.3,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.labelcolor": C_INK,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "xtick.color": C_SUB,
            "ytick.color": C_SUB,
            "legend.fontsize": 7.1,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.96,
            "grid.color": C_GRID,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def save_fig(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=200)
    plt.close(fig)


def make_fig1_table1(res: dict):
    """Figure 1: (a) Table 1 MAUVE + Seed 1/2 range; (b) bf16 vs fp64 shift."""
    by_id = {r["id"]: r for r in res["table1"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.35), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): MAUVE grouped bars ---
    order = [
        ("mdlm_T128", "MDLM"),
        ("fb_T128", "FB"),
        ("remdm-cap_T128_eta0.04", "Cap"),
        ("mdlm_T512", "MDLM"),
        ("fb_T512", "FB"),
        ("remdm-cap_T512_eta0.04", "Cap"),
        ("mdlm_T1024", "MDLM"),
        ("fb_T1024", "FB"),
        ("remdm-loop_T1024_eta0.02", "Loop"),
        ("ar", "AR"),
    ]
    fam_color = {"mdlm": C_MDLM, "fb": C_FB, "remdm": C_REMDM, "ar": C_AR}
    x = np.array([0, 1, 2, 3.4, 4.4, 5.4, 6.8, 7.8, 8.8, 10.1])
    w = 0.27

    for i, (rid, _) in enumerate(order):
        r = by_id[rid]
        c = fam_color[r["family"]]
        p_val = r["paper"]["mauve"]
        b_val = r["bf16"]["mauve"] if r["bf16"] else None
        f_val = r["fp64"]["mauve"]
        s2_val = r["seed2"]["mauve"] if r["seed2"] else None

        if b_val is not None:
            ax1.bar(x[i] - w, p_val, width=w, facecolor="#FFFFFF", edgecolor=c, linewidth=1.1, zorder=3)
            ax1.bar(x[i], b_val, width=w, facecolor=c, alpha=0.45, edgecolor=c, linewidth=0.5, zorder=3)
            ax1.bar(x[i] + w, f_val, width=w, facecolor=c, edgecolor=c, linewidth=0.5, zorder=3)
            fx = x[i] + w
        else:
            ax1.bar(x[i] - w / 2, p_val, width=w, facecolor="#FFFFFF", edgecolor=c, linewidth=1.1, zorder=3)
            ax1.bar(x[i] + w / 2, f_val, width=w, facecolor=c, edgecolor=c, linewidth=0.5, zorder=3)
            fx = x[i] + w / 2

        if s2_val is not None:
            lo, hi = min(f_val, s2_val), max(f_val, s2_val)
            mid = 0.5 * (lo + hi)
            ax1.errorbar(
                fx,
                mid,
                yerr=[[mid - lo], [hi - mid]],
                fmt="none",
                ecolor=C_INK,
                elinewidth=1.2,
                capsize=2.6,
                capthick=1.1,
                zorder=5,
            )

    for sep in (2.7, 6.1, 9.45):
        ax1.axvline(sep, color="#CBD5E1", linewidth=0.75, linestyle="--", zorder=1)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=6.9)
    # Group tier labels cleanly below x-axis ticks
    for gx, glbl in ((1.0, "T = 128"), (4.4, "T = 512"), (7.8, "T = 1,024"), (10.1, "Base")):
        ax1.text(gx, -0.145, glbl, transform=ax1.get_xaxis_transform(), ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_SUB)

    ax1.set_ylabel("MAUVE (n = 5,000)")
    ax1.set_ylim(0, 0.84)
    ax1.set_xlim(-0.6, 10.7)
    ax1.yaxis.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Table 1 MAUVE & Seed 1–2 Range", loc="left", pad=7)

    h_paper = mpl.patches.Patch(facecolor="#FFFFFF", edgecolor=C_SUB, linewidth=1.1, label="Paper Table 1")
    h_bf16 = mpl.patches.Patch(facecolor=C_REMDM, alpha=0.45, edgecolor=C_REMDM, label="Ours bf16-official")
    h_fp64 = mpl.patches.Patch(facecolor=C_REMDM, label="Ours fp64")
    h_seed = mpl.lines.Line2D([0], [0], color=C_INK, linewidth=1.2, marker="_", markersize=5, label="Seed 1–2 range")
    ax1.legend(handles=[h_paper, h_bf16, h_fp64, h_seed], loc="upper left", ncol=1, borderpad=0.38, handlelength=1.4)

    # --- Panel (b): Entropy vs Gen PPL shift (bf16 vs fp64 vs Paper) ---
    bf16_rows = [
        ("mdlm_T128", "MDLM 128", (-6, 6), "right"),
        ("mdlm_T1024", "MDLM 1024", (-6, 5), "right"),
        ("fb_T128", "FB 128", (-7, 4), "right"),
        ("remdm-cap_T128_eta0.04", "Cap 128", (-7, -10), "right"),
        ("remdm-loop_T1024_eta0.02", "Loop 1024", (-2, 8), "center"),
    ]
    for rid, short_lbl, off_f, ha in bf16_rows:
        r = by_id[rid]
        c = fam_color[r["family"]]
        pe, pp = r["paper"]["entropy"], r["paper"]["gen_ppl"]
        be, bp = r["bf16"]["entropy"], r["bf16"]["gen_ppl"]
        fe, fp = r["fp64"]["entropy"], r["fp64"]["gen_ppl"]

        ax2.scatter([pe], [pp], marker="o", s=34, facecolor="#FFFFFF", edgecolor=c, linewidth=1.2, zorder=4)
        ax2.scatter([be], [bp], marker="s", s=28, facecolor=c, alpha=0.55, edgecolor=c, linewidth=0.6, zorder=4)
        ax2.scatter([fe], [fp], marker="o", s=34, facecolor=c, edgecolor="#FFFFFF", linewidth=0.6, zorder=5)
        ax2.annotate(
            "",
            xy=(fe, fp),
            xytext=(be, bp),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.0, alpha=0.8, shrinkA=4, shrinkB=4),
            zorder=3,
        )
        ax2.annotate(
            short_lbl,
            (fe, fp),
            xytext=off_f,
            textcoords="offset points",
            fontsize=6.8,
            color=c,
            fontweight="bold",
            ha=ha,
        )

    hum = by_id["human_owt"]["fp64"]
    ar = by_id["ar"]["fp64"]
    ax2.scatter([hum["entropy"]], [hum["gen_ppl"]], marker="*", s=85, color=C_HUMAN, zorder=6)
    ax2.annotate("Human OWT\n(5.44, 14.7)", (hum["entropy"], hum["gen_ppl"]), xytext=(-8, 3), textcoords="offset points", fontsize=6.7, color=C_HUMAN, ha="right")
    ax2.scatter([ar["entropy"]], [ar["gen_ppl"]], marker="D", s=32, color=C_AR, zorder=6)
    ax2.annotate("AR (5.21, 12.0)", (ar["entropy"], ar["gen_ppl"]), xytext=(6, -3), textcoords="offset points", fontsize=6.7, color=C_AR)

    ax2.set_xlabel("Unigram Entropy (nats)")
    ax2.set_ylabel("Gen PPL (GPT-2 Large, lower is better)")
    ax2.set_xlim(5.16, 5.56)
    ax2.set_ylim(8, 66)
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) bf16-official vs. fp64 Top-p Shift", loc="left", pad=7)

    p_m = mpl.lines.Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor=C_SUB, markersize=5, label="Paper Table 1")
    b_m = mpl.lines.Line2D([0], [0], marker="s", linestyle="none", markerfacecolor=C_SUB, alpha=0.55, markersize=5, label="Ours bf16-official")
    f_m = mpl.lines.Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=C_SUB, markersize=5, label="Ours fp64 (arrow)")
    ax2.legend(handles=[p_m, b_m, f_m], loc="upper left", borderpad=0.38, handletextpad=0.3)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig1_table1")


def make_fig2_matched_nfe(res: dict):
    """Figure 2: (a) Matched-entropy frontier (n=2000); (b) NFE compute check."""
    me = res["matched_entropy"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel (a): MAUVE vs Entropy ---
    styles = {"128": (":", 1.2, "MDLM T=128"), "512": ("--", 1.3, "MDLM T=512"), "1024": ("-", 1.6, "MDLM T=1024")}
    for t_key in ("1024", "512", "128"):
        pts = me["mdlm_curves"][t_key]
        ls, lw, lbl = styles[t_key]
        xs = [p["entropy"] for p in pts]
        ys = [p["mauve"] for p in pts]
        ax1.plot(xs, ys, linestyle=ls, linewidth=lw, color=C_MDLM, marker="o", markersize=4.0, markerfacecolor="#FFFFFF", markeredgewidth=1.2, label=lbl, zorder=3)

    t512 = sorted([p for p in me["remdm_points"] if p["T"] == 512], key=lambda d: d["entropy"])
    ax1.plot([p["entropy"] for p in t512], [p["mauve"] for p in t512], "-", color=C_REMDM, linewidth=1.7, marker="o", markersize=4.6, markeredgecolor="#FFFFFF", markeredgewidth=0.6, label="ReMDM-cap T=512", zorder=5)

    p128 = next(p for p in me["remdm_points"] if p["T"] == 128)
    ax1.scatter([p128["entropy"]], [p128["mauve"]], marker="^", s=42, color=C_REMDM, edgecolor="#FFFFFF", linewidth=0.6, zorder=5, label="ReMDM-cap T=128")
    ax1.annotate("Cap T=128\n(1.66x)", (p128["entropy"], p128["mauve"]), xytext=(6, 0), textcoords="offset points", fontsize=6.7, color=C_REMDM)

    p1024 = next(p for p in me["remdm_points"] if p["T"] == 1024)
    ax1.scatter([p1024["entropy"]], [p1024["mauve"]], marker="D", s=42, color=C_REMDM, edgecolor="#FFFFFF", linewidth=0.6, zorder=6, label="ReMDM-loop T=1024")
    ax1.annotate("ReMDM-loop\nT=1024", (p1024["entropy"], p1024["mauve"]), xytext=(7, -6), textcoords="offset points", fontsize=6.8, fontweight="bold", color=C_REMDM)

    peak512 = next(p for p in t512 if "eta0.02" in p["job"])
    for pt, dx_lbl, dy_lbl in ((peak512, 4, -2), (p1024, 5, -4)):
        ax1.plot([pt["entropy"], pt["entropy"]], [pt["mdlm_interp_mauve"], pt["mauve"]], linestyle=":", color=C_REMDM, linewidth=1.1, alpha=0.85, zorder=2)
        ymid = 0.5 * (pt["mdlm_interp_mauve"] + pt["mauve"])
        ax1.annotate(f"{pt['mauve_ratio']:.2f}x", (pt["entropy"], ymid), xytext=(dx_lbl, dy_lbl), textcoords="offset points", fontsize=7.1, fontweight="bold", color=C_REMDM)

    ax1.annotate("eta=0.02", (peak512["entropy"], peak512["mauve"]), xytext=(-4, 7), textcoords="offset points", fontsize=6.7, color=C_REMDM, ha="center")

    ax1.set_xlabel("Unigram Entropy (nats)")
    ax1.set_ylabel("MAUVE (n = 2,000, fp64)")
    ax1.set_xlim(4.99, 5.42)
    ax1.set_ylim(0.0, 0.77)
    ax1.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.2, borderpad=0.32, columnspacing=0.75, handlelength=1.5, handletextpad=0.35)
    ax1.set_title("(a) Matched-Entropy Frontier (n = 2,000)", loc="left", pad=7)

    # --- Panel (b): NFE comparison ---
    g2000 = [
        ("Cap T=512 (eta=0.02)", 508, 0.444, C_REMDM),
        ("MDLM T=1024 (p=0.85)", 647, 0.278, C_MDLM),
        ("MDLM T=1024 (p=0.90)", 647, 0.133, C_MDLM),
        ("Loop T=1024 (eta=0.02)", 955, 0.584, C_REMDM),
    ]
    g1000 = [
        ("MDLM T=1024 (p=0.90)", 647, 0.186, C_MDLM),
        ("MDLM T=2048 (p=0.90)", 806, 0.167, C_MDLM),
        ("MDLM T=2048 (p=0.85)", 806, 0.283, C_MDLM),
        ("Loop T=1024 (eta=0.02)", 955, 0.657, C_REMDM),
        ("Loop T=2048 (eta=0.02)", 1671, 0.596, C_REMDM),
    ]
    y_pos = [9.5, 8.5, 7.5, 6.5, 4.5, 3.5, 2.5, 1.5, 0.5]
    items = g2000 + g1000
    for y, (lbl, nfe, mv, col) in zip(y_pos, items):
        ax2.barh(y, mv, height=0.62, color=col, alpha=0.92, zorder=3)
        ax2.text(mv + 0.015, y, f"{mv:.3f} ({nfe} NFE)", va="center", ha="left", fontsize=6.5, color=C_INK)

    ax2.axhline(5.6, color="#CBD5E1", linewidth=0.9)
    ax2.text(0.01, 10.22, "n = 2,000 (fp64)", fontsize=6.9, fontweight="bold", color=C_SUB)
    ax2.text(0.01, 5.15, "n = 1,000 (T = 2,048 check, fp64)", fontsize=6.9, fontweight="bold", color=C_SUB)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=6.7)
    ax2.set_xlim(0, 1.04)
    ax2.set_ylim(-0.15, 10.75)
    ax2.set_xlabel("MAUVE (compare only within same n)")
    ax2.xaxis.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Matched-Compute (NFE) Check", loc="left", pad=7)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_matched_nfe")


def make_fig3_diag_repredict(res: dict, tuning: dict):
    """Figure 3: (a) 500-block corruption diagnostic; (b) remdm-repredict frontier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95), gridspec_kw={"width_ratios": [0.92, 1.18]})

    # --- Panel (a): 500-block corruption diagnostic ---
    sigs = res["diagnostic"]["signals"]
    labels = ["Re-predict\n(2% probe)", "Placed conf.\n(ReMDM-conf)", "Raw logits\n(0% masked)"]
    vals = [s["auroc"] for s in sigs]
    cols = [C_REMDM, C_FB, C_MDLM]
    y = np.arange(len(vals))[::-1]

    ax1.barh(y, vals, height=0.50, color=cols, zorder=3)
    ax1.axvline(0.5, color="#94A3B8", linestyle="--", linewidth=0.9, zorder=2)
    ax1.text(0.508, -0.44, "random (0.50)", fontsize=6.5, color=C_SUB)
    for yi, v in zip(y, vals):
        ax1.text(v + 0.009, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.9, fontweight="bold", color=C_INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.4)
    ax1.set_xlim(0.48, 1.08)
    ax1.set_ylim(-0.55, 2.55)
    ax1.set_xlabel("ROC AUC (500 OWT blocks, 511k tokens)")
    ax1.xaxis.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Corruption Detection AUROC", loc="left", pad=7)

    # --- Panel (b): OWT T=128 tuning Pareto frontier ---
    rows = tuning["results"]
    sampler_style = {
        "remdm-repredict": (C_REMDM, "D", 42, "remdm-repredict"),
        "remdm-cap": (C_FB, "o", 34, "remdm-cap"),
        "remdm-loop": (C_ACCENT, "s", 32, "remdm-loop"),
        "remdm-conf": ("#7C3AED", "^", 34, "remdm-conf"),
        "mdlm": (C_MDLM, "o", 34, "mdlm"),
    }
    seen = set()
    for r in rows:
        col, mk, sz, lbl = sampler_style[r["sampler"]]
        ax2.scatter(
            [r["entropy_mean"]],
            [r["gen_ppl_mean"]],
            color=col,
            marker=mk,
            s=sz,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            label=lbl if lbl not in seen else None,
            zorder=5,
        )
        seen.add(lbl)

    pareto = sorted([r for r in rows if r["pareto"]], key=lambda d: d["entropy_mean"])
    ax2.plot(
        [r["entropy_mean"] for r in pareto],
        [r["gen_ppl_mean"] for r in pareto],
        linestyle="--",
        color=C_INK,
        linewidth=1.0,
        alpha=0.55,
        label="Pareto frontier",
        zorder=3,
    )

    ann_map = {
        "remdm-repredict_p0.9_eta0.04": ("repredict eta=0.04 (22.6)", (8, -11), "left", C_REMDM),
        "remdm-repredict_p0.9_eta0.02": ("repredict eta=0.02 (25.4)", (8, 3), "left", C_REMDM),
        "mdlm_p0.85": ("MDLM p=0.85", (-7, 6), "right", C_MDLM),
        "mdlm_p0.9": ("MDLM p=0.90", (-8, 2), "right", C_MDLM),
        "remdm-cap_p0.9_eta0.02": ("cap eta=0.02", (7, -3), "left", C_FB),
        "remdm-loop_p0.9_eta0.04": ("loop eta=0.04", (6, -9), "left", C_ACCENT),
    }
    for r in rows:
        cid = r["config_id"]
        if cid in ann_map:
            txt, off, ha, col = ann_map[cid]
            ax2.annotate(
                txt,
                (r["entropy_mean"], r["gen_ppl_mean"]),
                xytext=off,
                textcoords="offset points",
                fontsize=6.5,
                color=col,
                ha=ha,
                fontweight="bold" if "repredict" in cid else "normal",
            )

    ax2.set_xlabel("Unigram Entropy (nats, higher is better)")
    ax2.set_ylabel("GPT-2 Gen PPL (lower is better)")
    ax2.set_xlim(5.19, 5.54)
    ax2.set_ylim(18.5, 53.5)
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=6.2, ncol=2, borderpad=0.3, columnspacing=0.75, handletextpad=0.3)
    ax2.set_title("(b) OWT T=128 Frontier (n = 8, RTX 3060)", loc="left", pad=7)

    fig.tight_layout(w_pad=2.1)
    save_fig(fig, "fig3_diag_repredict")


def make_fig4_tinystories(res: dict):
    """Figure 4: (a) 45k-step validation PPL curves; (b) 3-way decoded-text tuning."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.08, 1.0]})

    curves = res["tinystories"]["curves"]
    meta = [
        ("ts_cont", "ts_cont (Cont. SUBS)", C_REMDM, "-", 1.7),
        ("ts_disc", "ts_disc (Disc. SUBS)", C_MDLM, "--", 1.5),
        ("ts_disc_nocarry", "ts_disc_nocarry (No carry)", C_FB, ":", 1.6),
    ]
    for cid, lbl, col, ls, lw in meta:
        pts = curves[cid]
        xs = [p["step"] / 1000.0 for p in pts]
        ys = [p["val_ppl"] for p in pts]
        ax1.plot(xs, ys, linestyle=ls, linewidth=lw, color=col, label=lbl, zorder=4)

    ax1.set_xlabel("Training Steps (thousands, batch 64, L = 256)")
    ax1.set_ylabel("Validation Perplexity")
    ax1.set_xlim(0, 46.5)
    ax1.set_ylim(5.4, 16.6)
    ax1.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=6.5, borderpad=0.34)
    ax1.set_title("(a) 36.9M TinyStories Training Curves", loc="left", pad=7)

    ax_in = ax1.inset_axes([0.36, 0.29, 0.59, 0.37])
    for cid, _, col, ls, lw in meta:
        pts = [p for p in curves[cid] if p["step"] >= 20000]
        ax_in.plot([p["step"] / 1000.0 for p in pts], [p["val_ppl"] for p in pts], linestyle=ls, linewidth=lw * 0.9, color=col)
    ax_in.set_xlim(20, 45.8)
    ax_in.set_ylim(5.82, 6.72)
    ax_in.set_xticks([20, 30, 45])
    ax_in.set_yticks([5.9, 6.3, 6.7])
    ax_in.tick_params(labelsize=6.3)
    ax_in.grid(True, linewidth=0.45)
    ax_in.set_title("Steps 20k–45k zoom", fontsize=6.4, pad=2, color=C_SUB)

    ckpts = ["ts_cont\n(Cont. SUBS)", "ts_disc\n(Disc. SUBS)", "ts_disc_nocarry\n(No carry)"]
    data = {
        "MDLM p=0.90": ([18.71, 18.34, 19.47], C_MDLM, 0.55),
        "MDLM p=0.85": ([16.99, 16.71, 18.11], C_MDLM, 1.0),
        "ReMDM-cap": ([17.20, 17.76, 18.42], C_FB, 0.92),
        "ReMDM-repredict": ([15.82, 15.86, 16.43], C_REMDM, 0.96),
    }
    x = np.arange(len(ckpts))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for off, (lbl, (vals, col, alpha)) in zip(offsets, data.items()):
        bars = ax2.bar(x + off, vals, width=w, color=col, alpha=alpha, label=lbl, zorder=3)
        if lbl == "ReMDM-repredict":
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.16, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_REMDM)

    ax2.set_xticks(x)
    ax2.set_xticklabels(ckpts, fontsize=7.2)
    ax2.set_ylabel("Decoded GPT-2 Gen PPL (lower is better)")
    ax2.set_ylim(13.5, 21.0)
    ax2.yaxis.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=6.3, ncol=2, borderpad=0.32, columnspacing=0.7)
    ax2.set_title("(b) TinyStories Sampler Sweep (T=128, n=16)", loc="left", pad=7)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig4_tinystories")


def main():
    configure_style()
    res = json.loads((ROOT / "demo_ui" / "results_snapshot.json").read_text(encoding="utf-8"))
    tuning = json.loads((ROOT / "demo_ui" / "tuning_snapshot.json").read_text(encoding="utf-8"))
    make_fig1_table1(res)
    make_fig2_matched_nfe(res)
    make_fig3_diag_repredict(res, tuning)
    make_fig4_tinystories(res)
    for p in sorted(OUT_DIR.glob("*.pdf")):
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
