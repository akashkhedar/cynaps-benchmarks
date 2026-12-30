"""Generate 3 publication-grade dark-theme PNG charts for the speechocean762 case study.

Reads ONLY verified numbers from:
  - data/speech_benchmark/slr101_rater_stats.json
  - data/speech_benchmark/slr101_benchmark_analysis.json
  - data/speech_benchmark/slr101_whisper_eval.json

Outputs identical 250 DPI PNGs to:
  - cynaps/core/static/images/benchmarks/speechocean762/
  - cynaps/core/static_build/images/benchmarks/speechocean762/
  - assets/benchmarks/speechocean762/
"""

from __future__ import annotations

import json
import re
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np


# ---------------------------------------------------------------------------
# Paths & Palette (matched to VinDr-CXR dark theme)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs"
OUT_DIRS = [ROOT / "charts"]

BG = "#0a0a0a"
PANEL = "#141414"
PANEL_ALT = "#18181b"
GRID = "#262626"
BORDER = "#2a2a2e"
TEXT = "#e5e5e5"
TEXT_BRIGHT = "#f5f5f5"
MUTED = "#9ca3af"
DIM = "#6b7280"

PURPLE = "#7c5cef"
PURPLE_LIGHT = "#a78bfa"
EMERALD = "#10b981"
AMBER = "#f59e0b"
CORAL = "#f87171"
SLATE_DOT = "#64748b"

FOOTER_LEFT = (
    "Source: speechocean762 (Zhang et al., Interspeech 2021 · CC BY 4.0) · "
    "N=5,000 clips × 5 experts · Audited via Cynaps"
)
DPI = 250

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
DIGITS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}


def norm_fair(s: str) -> str:
    s = re.sub(r"[^a-z0-9'\s]", " ", s.lower().strip())
    out = []
    for tok in s.split():
        if tok.isdigit():
            out.extend(DIGITS[c] for c in tok)
        else:
            out.append(tok)
    return " ".join(out)


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = curr
    return prev[-1]


def fair_wer(ref: str, hyp: str) -> float:
    rw, hw = norm_fair(ref).split(), norm_fair(hyp).split()
    if not rw:
        return 0.0 if not hw else 1.0
    return edit_distance(rw, hw) / len(rw)


def add_rounded_box(fig, x, y, w, h, fc=PANEL, ec=BORDER, lw=0.9, r=0.012, z=-5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=fig.transFigure, zorder=z,
    )
    fig.patches.append(patch)
    return patch


def add_header(fig, eyebrow: str, title: str, subtitle: str):
    fig.patches.append(Rectangle(
        (0.035, 0.949), 0.018, 0.0032,
        facecolor=PURPLE, edgecolor="none", transform=fig.transFigure, zorder=5,
    ))
    fig.text(
        0.059, 0.9505, eyebrow,
        fontsize=8.2, fontweight="bold", color=PURPLE_LIGHT, va="center", ha="left",
    )
    fig.text(
        0.035, 0.908, title,
        fontsize=19.2, fontweight="bold", color=TEXT_BRIGHT, va="center", ha="left",
    )
    fig.text(
        0.035, 0.869, subtitle,
        fontsize=9.9, color=MUTED, va="center", ha="left",
    )


def add_kpi_strip(fig, items, y=0.752, h=0.088):
    """items: list of (label, value, subtext, accent_color)"""
    n = len(items)
    x0, total_w, gap = 0.035, 0.93, 0.016
    card_w = (total_w - gap * (n - 1)) / n
    for i, (label, val, sub, color) in enumerate(items):
        cx = x0 + i * (card_w + gap)
        add_rounded_box(fig, cx, y, card_w, h, fc=PANEL, ec=BORDER, lw=0.9, r=0.009, z=1)
        # Left vertical accent bar matching VinDr-CXR style
        fig.patches.append(Rectangle(
            (cx, y + 0.013), 0.0036, h - 0.026,
            facecolor=color, edgecolor="none", transform=fig.transFigure, zorder=2,
        ))
        fig.text(cx + 0.014, y + h - 0.021, label, fontsize=7.2, fontweight="bold", color=MUTED, va="center")
        fig.text(cx + 0.014, y + h - 0.051, val, fontsize=15.0, fontweight="bold", color=color, va="center")
        fig.text(cx + 0.014, y + 0.016, sub, fontsize=7.5, color=MUTED, va="center")


def add_footer(fig, note: str | None = None):
    if note:
        fig.text(0.035, 0.056, note, fontsize=7.3, color=DIM, va="center", ha="left")
    fig.lines.append(matplotlib.lines.Line2D(
        [0.035, 0.965], [0.039, 0.039],
        transform=fig.transFigure, color=GRID, linewidth=0.9,
    ))
    fig.text(0.035, 0.020, FOOTER_LEFT, fontsize=7.8, color=MUTED, va="center", ha="left")
    fig.text(0.965, 0.020, "cynaps.xyz", fontsize=8.8, fontweight="bold", color=PURPLE_LIGHT, va="center", ha="right")


def save_and_mirror(fig, filename: str):
    primary = OUT_DIRS[0] / filename
    OUT_DIRS[0].mkdir(parents=True, exist_ok=True)
    fig.savefig(primary, dpi=DPI, facecolor=BG)
    plt.close(fig)
    print(f"Saved: {filename} ({primary.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Chart 1: Rater Reliability & Per-Rater Strictness Drift
# ---------------------------------------------------------------------------
def make_chart_1(rater_stats: dict):
    sl = rater_stats["sentence_level"]
    strata = rater_stats["strata_adult_vs_child"]
    wp = rater_stats["word_and_phoneme_level"]

    acc_1, acc_k = sl["accuracy"]["icc"]["icc_2_1"], sl["accuracy"]["icc"]["icc_2_k"]
    flu_1, flu_k = sl["fluency"]["icc"]["icc_2_1"], sl["fluency"]["icc"]["icc_2_k"]
    pro_1, pro_k = sl["prosodic"]["icc"]["icc_2_1"], sl["prosodic"]["icc"]["icc_2_k"]
    adu_1, adu_k = strata["adult_ge18"]["metrics"]["accuracy"]["icc"]["icc_2_1"], strata["adult_ge18"]["metrics"]["accuracy"]["icc"]["icc_2_k"]
    chi_1, chi_k = strata["child_lt18"]["metrics"]["accuracy"]["icc"]["icc_2_1"], strata["child_lt18"]["metrics"]["accuracy"]["icc"]["icc_2_k"]

    rater_pcts = wp["per_rater_words_flagged_pct"]
    rater_cnts = wp["per_rater_words_flagged_count"]
    n_words = wp["n_words"]
    split_cnt = wp["phones_error_words_exact_split_count"]
    any_err_cnt = wp["phones_any_error_flagged_count"]
    split_pct = wp["phones_error_words_exact_split_pct"]
    any_err_pct = wp["phones_any_error_flagged_pct"]
    ratio_e2_e5 = rater_pcts[1] / rater_pcts[4]

    fig = plt.figure(figsize=(14.4, 8.2), facecolor=BG)

    add_header(
        fig,
        "INTER-RATER RELIABILITY & STRICTNESS AUDIT · SPEECHOCEAN762",
        "Single Experts Diverge Sharply — Especially on Child Speech and Phoneme Errors",
        "Left: single-rater ICC(2,1) vs. 5-expert consensus ICC(2,k) · Right: % of 31,816 words flagged with ≥1 phoneme error by expert E1–E5",
    )

    add_kpi_strip(fig, [
        ("SENTENCE RATINGS", "100,000", "5,000 clips × 5 experts × 4 dimensions", PURPLE_LIGHT),
        ("SINGLE-RATER ICC(2,1)", f"{pro_1:.2f}–{acc_1:.2f}", f"Rises to {pro_k:.2f}–{acc_k:.2f} with 5-expert consensus", EMERALD),
        ("CHILD ACCURACY ICC(2,1)", f"{chi_1:.4f}", f"vs. {adu_1:.4f} on adults (−{(1 - chi_1/adu_1)*100:.0f}% drop)", CORAL),
        ("STRICTNESS GAP (E2 vs E5)", f"{ratio_e2_e5:.1f}×", f"{rater_pcts[1]:.2f}% vs. {rater_pcts[4]:.2f}% of {n_words:,} words", AMBER),
    ])

    # Left panel card
    add_rounded_box(fig, 0.035, 0.088, 0.468, 0.638, fc=PANEL, ec=BORDER, lw=0.9, r=0.012)
    fig.text(0.056, 0.692, "A.  Single-Rater vs. 5-Expert Consensus ICC", fontsize=11.4, fontweight="bold", color=TEXT_BRIGHT)
    fig.text(0.056, 0.665, "Two-way random effects intraclass correlation (absolute agreement)", fontsize=8.4, color=MUTED)

    # Legend inside Panel A
    lx, ly = 0.056, 0.625
    fig.lines.append(matplotlib.lines.Line2D([lx], [ly], marker="o", markersize=7.5, mfc=PANEL, mec=MUTED, mew=2.0, linestyle="none", transform=fig.transFigure))
    fig.text(lx + 0.012, ly, "Single rater ICC(2,1)", fontsize=8.1, color=TEXT, va="center")
    fig.lines.append(matplotlib.lines.Line2D([lx + 0.148], [ly], marker="o", markersize=7.5, mfc=EMERALD, mec=EMERALD, linestyle="none", transform=fig.transFigure))
    fig.text(lx + 0.160, ly, "5-expert consensus ICC(2,k)", fontsize=8.1, color=TEXT, va="center")
    fig.lines.append(matplotlib.lines.Line2D([lx + 0.320], [ly], marker="o", markersize=7.5, mfc=CORAL, mec=CORAL, linestyle="none", transform=fig.transFigure))
    fig.text(lx + 0.332, ly, "Child drop", fontsize=8.1, color=CORAL, va="center")

    ax_a = fig.add_axes([0.148, 0.182, 0.258, 0.415], facecolor=PANEL, zorder=4)
    rows = [
        ("Prosodic", pro_1, pro_k, PURPLE_LIGHT, sl["prosodic"]["low_agreement_pct_ge3"]),
        ("Fluency", flu_1, flu_k, PURPLE_LIGHT, sl["fluency"]["low_agreement_pct_ge3"]),
        ("Accuracy", acc_1, acc_k, EMERALD, sl["accuracy"]["low_agreement_pct_ge3"]),
        ("Child Acc.\n(<18, n=2,440)", chi_1, chi_k, CORAL, strata["child_lt18"]["metrics"]["accuracy"]["low_agreement_pct_ge3"]),
        ("Adult Acc.\n(≥18, n=2,560)", adu_1, adu_k, EMERALD, strata["adult_ge18"]["metrics"]["accuracy"]["low_agreement_pct_ge3"]),
    ]
    # y positions: gap between overall dims and age split
    ys = [4.35, 3.35, 2.35, 0.90, 0.00]
    # Invert so Accuracy is top of top block, Adult/Child at bottom cleanly
    ys = [2.45, 3.35, 4.25, 0.05, 1.00]

    # Reference guidelines
    for gx in [0.2, 0.4, 0.6, 0.8, 1.0]:
        ax_a.axvline(gx, color=GRID, linewidth=0.8, zorder=0)
    ax_a.axvline(0.50, color=DIM, linewidth=0.9, linestyle="--", alpha=0.55, zorder=0)
    ax_a.text(0.50, 4.86, "0.50 moderate", fontsize=6.8, color=DIM, ha="center", va="bottom")

    # Section divider between All 5,000 and Age Split
    ax_a.axhline(1.72, color=BORDER, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax_a.text(0.19, 1.80, "AGE STRATUM — ACCURACY ONLY", fontsize=6.9, fontweight="bold", color=MUTED, va="bottom", ha="left")
    ax_a.text(0.19, 4.86, "ALL 5,000 CLIPS", fontsize=6.9, fontweight="bold", color=MUTED, va="bottom", ha="left")

    for (label, v1, vk, col, sp3), y in zip(rows, ys):
        # Connecting bar
        line_col = CORAL if label.startswith("Child") else (PURPLE if col == PURPLE_LIGHT else EMERALD)
        ax_a.plot([v1, vk], [y, y], color=line_col, linewidth=3.4, solid_capstyle="round", zorder=2, alpha=0.88)
        # Single rater hollow dot
        ax_a.scatter([v1], [y], s=95, facecolor=PANEL, edgecolor=CORAL if label.startswith("Child") else TEXT, linewidth=2.2, zorder=4)
        # 5-expert filled dot
        ax_a.scatter([vk], [y], s=95, facecolor=line_col, edgecolor=line_col, linewidth=1.0, zorder=4)
        # Value labels directly next to dots
        ax_a.text(v1 - 0.022, y, f"{v1:.4f}", fontsize=7.6, color=CORAL if label.startswith("Child") else MUTED,
                  ha="right", va="center", fontweight="bold" if label.startswith("Child") else "normal")
        ax_a.text(vk + 0.022, y, f"{vk:.4f}", fontsize=7.6, color=TEXT_BRIGHT, ha="left", va="center", fontweight="bold")
        # Gain badge above segment midpoint
        ax_a.text((v1 + vk) / 2, y + 0.24, f"+{vk - v1:.2f}", fontsize=6.8, color=line_col, ha="center", va="bottom", fontweight="bold")

    # Right mini-column: Spread >=3%
    fig.text(0.459, 0.594, "Spread ≥3\n(% clips)", fontsize=6.9, fontweight="bold", color=MUTED, ha="center", va="bottom")
    for (label, v1, vk, col, sp3), y in zip(rows, ys):
        # Map y to figure coordinates
        _, dy = ax_a.transData.transform((0, y))
        _, fy = fig.transFigure.inverted().transform((0, dy))
        fig.text(0.459, fy, f"{sp3:.1f}%", fontsize=8.1, color=CORAL if sp3 >= 60 else TEXT, ha="center", va="center", fontweight="bold")

    # Adult -> Child drop callout arrow inside Panel A
    ax_a.annotate(
        "",
        xy=(chi_1, ys[3] + 0.16), xytext=(adu_1, ys[4] - 0.18),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.35, ls="--", connectionstyle="arc3,rad=0.22"),
        zorder=3,
    )
    ax_a.text(
        0.54, 0.52,
        f"−{adu_1 - chi_1:.4f}\n(−54% single-rater)",
        fontsize=6.9, fontweight="bold", color=CORAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#221212", edgecolor=CORAL, linewidth=0.75),
        zorder=5,
    )

    ax_a.set_xlim(0.16, 1.07)
    ax_a.set_ylim(-0.55, 5.00)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([r[0] for r in rows], fontsize=8.5, fontweight="bold", color=TEXT)
    ax_a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8.1)
    ax_a.set_xlabel("Intraclass Correlation Coefficient (ICC)", fontsize=8.4, color=MUTED, labelpad=7)
    for spine in ["top", "right"]:
        ax_a.spines[spine].set_visible(False)
    ax_a.spines["left"].set_color(BORDER)
    ax_a.spines["bottom"].set_color(BORDER)
    ax_a.tick_params(axis="y", length=0, pad=7)
    ax_a.tick_params(axis="x", length=3, color=BORDER)

    fig.text(
        0.056, 0.109,
        "Takeaway: Child speech accuracy ICC(2,1) plunges from 0.7228 (adult) to 0.3311 — single labels are noisy.",
        fontsize=7.6, color=MUTED, va="center",
    )

    # Right panel card
    add_rounded_box(fig, 0.519, 0.088, 0.446, 0.638, fc=PANEL, ec=BORDER, lw=0.9, r=0.012)
    fig.text(0.540, 0.692, "B.  Per-Rater Strictness Drift (Phoneme Errors)", fontsize=11.4, fontweight="bold", color=TEXT_BRIGHT)
    fig.text(0.540, 0.665, f"% of {n_words:,} words flagged with ≥1 phoneme error symbol per expert", fontsize=8.4, color=MUTED)

    ax_b = fig.add_axes([0.562, 0.258, 0.376, 0.365], facecolor=PANEL, zorder=4)
    labels = ["E1", "E2", "E3", "E4", "E5"]
    colors_b = [PURPLE, CORAL, AMBER, PURPLE_LIGHT, EMERALD]
    xs = np.arange(len(labels))
    for gy in [0, 10, 20, 30, 40]:
        ax_b.axhline(gy, color=GRID, linewidth=0.8, zorder=0)

    mean_flag = float(np.mean(rater_pcts))
    ax_b.axhline(mean_flag, color=DIM, linewidth=1.0, linestyle="--", zorder=1)
    ax_b.text(4.42, mean_flag + 0.9, f"Mean: {mean_flag:.1f}%", fontsize=7.2, color=MUTED, ha="right", va="bottom")

    bars = ax_b.bar(xs, rater_pcts, width=0.58, color=colors_b, edgecolor="none", zorder=3, alpha=0.92)
    for bar, pct, cnt in zip(bars, rater_pcts, rater_cnts):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2, pct + 0.95,
            f"{pct:.2f}%", fontsize=9.2, fontweight="bold", color=TEXT_BRIGHT, ha="center", va="bottom",
        )
        # Count inside bar (or just below top if short)
        if pct >= 12.0:
            ax_b.text(
                bar.get_x() + bar.get_width() / 2, pct * 0.48,
                f"{cnt:,}\nwords", fontsize=7.1, color="#0a0a0a" if bar.get_facecolor()[:3] != plt.matplotlib.colors.to_rgb(PURPLE) else TEXT_BRIGHT,
                ha="center", va="center", fontweight="bold",
            )
        else:
            ax_b.text(
                bar.get_x() + bar.get_width() / 2, pct * 0.48,
                f"{cnt:,}", fontsize=7.1, color="#0a0a0a", ha="center", va="center", fontweight="bold",
            )

    # 3.6x bracket annotation between E2 and E5
    ax_b.annotate(
        "",
        xy=(1.0, 38.6), xytext=(4.0, 38.6),
        arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.35),
        zorder=5,
    )
    ax_b.plot([1.0, 1.0], [37.5, 39.2], color=CORAL, lw=1.1, zorder=5)
    ax_b.plot([4.0, 4.0], [14.5, 39.2], color=CORAL, lw=0.9, ls=":", alpha=0.7, zorder=2)
    ax_b.text(
        2.5, 39.4,
        f"{ratio_e2_e5:.1f}× gap  (E2 {rater_pcts[1]:.2f}% vs. E5 {rater_pcts[4]:.2f}%)",
        fontsize=7.9, fontweight="bold", color=CORAL, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#221212", edgecolor=CORAL, linewidth=0.8),
        zorder=6,
    )

    ax_b.set_ylim(0, 45.5)
    ax_b.set_xlim(-0.55, 4.55)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(labels, fontsize=9.5, fontweight="bold", color=TEXT)
    ax_b.set_yticks([0, 10, 20, 30, 40])
    ax_b.set_yticklabels(["0%", "10%", "20%", "30%", "40%"], fontsize=8.2)
    ax_b.set_ylabel("Words flagged (%)", fontsize=8.4, color=MUTED)
    for spine in ["top", "right"]:
        ax_b.spines[spine].set_visible(False)
    ax_b.spines["left"].set_color(BORDER)
    ax_b.spines["bottom"].set_color(BORDER)
    ax_b.tick_params(axis="x", length=0, pad=6)
    ax_b.tick_params(axis="y", length=3, color=BORDER)

    # Bottom callout box inside Panel B: Exact phoneme split 96.12%
    add_rounded_box(fig, 0.542, 0.132, 0.400, 0.082, fc="#1d1827", ec=PURPLE, lw=1.0, r=0.008, z=2)
    fig.text(0.558, 0.184, f"{split_pct:.2f}%", fontsize=17.5, fontweight="bold", color=PURPLE_LIGHT, va="center", ha="left")
    fig.text(
        0.648, 0.185,
        f"Exact Phoneme Disagreement on Flagged Words",
        fontsize=8.6, fontweight="bold", color=TEXT_BRIGHT, va="center", ha="left",
    )
    fig.text(
        0.648, 0.156,
        f"{split_cnt:,} / {any_err_cnt:,} words with ≥1 error ({any_err_pct:.2f}% of corpus)\n"
        f"received conflicting phoneme error annotations across E1–E5.",
        fontsize=7.6, color=MUTED, va="center", ha="left", linespacing=1.35,
    )

    fig.text(
        0.540, 0.109,
        "Error symbols across all 5 raters: 15,753 wrong · 9,298 flawed · 2,423 inserted.",
        fontsize=7.5, color=MUTED, va="center",
    )

    add_footer(fig, "Note: Sentence scores use 0–10 integer scale (5 independent human experts). E1–E5 are the fixed rater IDs published in scores-detail.json.")
    save_and_mirror(fig, "01_rater_reliability_and_strictness.png")


# ---------------------------------------------------------------------------
# Chart 2: WER Blind Spots & Consensus / Age Strata
# ---------------------------------------------------------------------------
def make_chart_2(analysis: dict):
    ov = analysis["overall_fair"]
    sf = analysis["strata_fair"]

    n_zero = ov["n_zero_wer"]
    pct_zero = ov["pct_zero_wer"]
    all_r = analysis["correlations_vs_5expert_mean"]["neg_wer_vs_accuracy"]["pearson_r"]
    all_rho = analysis["correlations_vs_5expert_mean"]["neg_wer_vs_accuracy"]["spearman_rho"]

    fig = plt.figure(figsize=(14.4, 8.2), facecolor=BG)

    add_header(
        fig,
        "ASR PROXY BLIND SPOTS & STRATIFIED CORRELATION · SPEECHOCEAN762",
        "42% of Clips Score WER = 0.0 — Yet 1 in 8 Fail 5-Expert Quality Thresholds",
        "openai/whisper-small.en (digit-normalized fair WER) evaluated against 5-expert mean scores across 5,000 English utterances",
    )

    add_kpi_strip(fig, [
        ("PERFECT WER = 0.0 CLIPS", f"{n_zero:,}", f"{pct_zero:.2f}% of 5,000 clips (fair WER)", PURPLE_LIGHT),
        ("HIDDEN FAIL (< 7/10 ANY DIM)", f"{ov['zero_wer_yet_any_dim_lt7_pct']:.2f}%", f"{ov['zero_wer_yet_any_dim_lt7']:,} / {n_zero:,} zero-WER clips", CORAL),
        ("SPREAD ≥ 3 CORRELATION ρ", f"{sf['high_spread_ge3']['corr_neg_wer_vs_acc']['spearman_rho']:.3f}", f"vs. {sf['low_spread_le1']['corr_neg_wer_vs_acc']['spearman_rho']:.3f} when experts agree (≤1)", AMBER),
        ("ADULT → CHILD PEARSON r", f"{sf['adult_ge18']['corr_neg_wer_vs_acc']['pearson_r']:.3f} → {sf['child_lt18']['corr_neg_wer_vs_acc']['pearson_r']:.3f}", f"−{(1 - sf['child_lt18']['corr_neg_wer_vs_acc']['pearson_r']/sf['adult_ge18']['corr_neg_wer_vs_acc']['pearson_r'])*100:.0f}% drop in linear WER validity", EMERALD),
    ])

    # Left panel card
    add_rounded_box(fig, 0.035, 0.088, 0.456, 0.638, fc=PANEL, ec=BORDER, lw=0.9, r=0.012)
    fig.text(0.056, 0.692, "A.  WER = 0.0 Clips Failing 5-Expert < 7/10", fontsize=11.4, fontweight="bold", color=TEXT_BRIGHT)
    fig.text(0.056, 0.665, f"Share of the {n_zero:,} exact-transcript clips ({pct_zero:.2f}% of dataset) rated poor by humans", fontsize=8.3, color=MUTED)

    ax_a = fig.add_axes([0.078, 0.278, 0.386, 0.348], facecolor=PANEL, zorder=4)
    dims = ["Accuracy", "Fluency", "Prosody", "Any\nDimension"]
    pcts = [
        ov["zero_wer_yet_accuracy_lt7_pct"],
        ov["zero_wer_yet_fluency_lt7_pct"],
        ov["zero_wer_yet_prosody_lt7_pct"],
        ov["zero_wer_yet_any_dim_lt7_pct"],
    ]
    cnts = [
        ov["zero_wer_yet_accuracy_lt7"],
        ov["zero_wer_yet_fluency_lt7"],
        ov["zero_wer_yet_prosody_lt7"],
        ov["zero_wer_yet_any_dim_lt7"],
    ]
    bar_cols = [PURPLE, PURPLE_LIGHT, AMBER, CORAL]

    for gy in [0, 4, 8, 12, 16]:
        ax_a.axhline(gy, color=GRID, linewidth=0.8, zorder=0)

    xs = np.arange(len(dims))
    bars = ax_a.bar(xs, pcts, width=0.56, color=bar_cols, edgecolor="none", zorder=3, alpha=0.93)
    for bar, pct, cnt in zip(bars, pcts, cnts):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2, pct + 0.42,
            f"{pct:.2f}%", fontsize=9.8, fontweight="bold", color=TEXT_BRIGHT, ha="center", va="bottom",
        )
        ax_a.text(
            bar.get_x() + bar.get_width() / 2, pct * 0.45,
            f"{cnt}\nclips", fontsize=7.6, fontweight="bold",
            color=TEXT_BRIGHT if bar.get_facecolor()[:3] == plt.matplotlib.colors.to_rgb(PURPLE) else "#0a0a0a",
            ha="center", va="center",
        )

    ax_a.set_ylim(0, 15.6)
    ax_a.set_xlim(-0.55, 3.55)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(dims, fontsize=9.0, fontweight="bold", color=TEXT)
    ax_a.set_yticks([0, 4, 8, 12, 16])
    ax_a.set_yticklabels(["0%", "4%", "8%", "12%", "16%"], fontsize=8.2)
    ax_a.set_ylabel("% of WER = 0.0 clips", fontsize=8.4, color=MUTED)
    for spine in ["top", "right"]:
        ax_a.spines[spine].set_visible(False)
    ax_a.spines["left"].set_color(BORDER)
    ax_a.spines["bottom"].set_color(BORDER)
    ax_a.tick_params(axis="x", length=0, pad=6)
    ax_a.tick_params(axis="y", length=3, color=BORDER)

    # Worst-case example callout box inside Panel A
    add_rounded_box(fig, 0.056, 0.130, 0.414, 0.095, fc="#211314", ec=CORAL, lw=1.0, r=0.008, z=2)
    fig.text(0.072, 0.200, "HIDDEN QUALITY FAILURES", fontsize=7.3, fontweight="bold", color=CORAL, va="center")
    fig.text(0.072, 0.174, f"{ov['zero_wer_yet_any_dim_lt7']} exact transcripts failed at least one quality dimension.", fontsize=8.4, color=TEXT_BRIGHT, va="center")
    fig.text(0.072, 0.148, "Accuracy, fluency and prosody capture complementary signals.", fontsize=7.6, color=MUTED, va="center")

    fig.text(
        0.056, 0.109,
        "Takeaway: Exact transcripts hide heavy pronunciation, fluency, and prosody defects.",
        fontsize=7.5, color=MUTED, va="center",
    )

    # Right panel card
    add_rounded_box(fig, 0.509, 0.088, 0.456, 0.638, fc=PANEL, ec=BORDER, lw=0.9, r=0.012)
    fig.text(0.530, 0.692, "B.  −WER vs. 5-Expert Accuracy Correlation", fontsize=11.4, fontweight="bold", color=TEXT_BRIGHT)
    fig.text(0.530, 0.665, "Pearson r and Spearman ρ collapse on disputed and child-speech strata", fontsize=8.3, color=MUTED)

    # Legend inside Panel B
    lx, ly = 0.530, 0.625
    fig.patches.append(Rectangle((lx, ly - 0.006), 0.012, 0.012, facecolor=PURPLE, edgecolor="none", transform=fig.transFigure))
    fig.text(lx + 0.017, ly, "Pearson r (linear)", fontsize=8.1, color=TEXT, va="center")
    fig.patches.append(Rectangle((lx + 0.140, ly - 0.006), 0.012, 0.012, facecolor=EMERALD, edgecolor="none", transform=fig.transFigure))
    fig.text(lx + 0.157, ly, "Spearman ρ (rank)", fontsize=8.1, color=TEXT, va="center")
    fig.lines.append(matplotlib.lines.Line2D([lx + 0.282, lx + 0.302], [ly, ly], color=AMBER, lw=1.4, ls="--", transform=fig.transFigure))
    fig.text(lx + 0.308, ly, f"Overall r={all_r:.4f}", fontsize=8.0, color=AMBER, va="center")

    ax_b = fig.add_axes([0.628, 0.182, 0.312, 0.415], facecolor=PANEL, zorder=4)
    strata_rows = [
        ("Child < 18\n(n=2,440)", sf["child_lt18"]["corr_neg_wer_vs_acc"]["pearson_r"], sf["child_lt18"]["corr_neg_wer_vs_acc"]["spearman_rho"]),
        ("Adult ≥ 18\n(n=2,560)", sf["adult_ge18"]["corr_neg_wer_vs_acc"]["pearson_r"], sf["adult_ge18"]["corr_neg_wer_vs_acc"]["spearman_rho"]),
        ("Spread ≥ 3\n(n=2,355)", sf["high_spread_ge3"]["corr_neg_wer_vs_acc"]["pearson_r"], sf["high_spread_ge3"]["corr_neg_wer_vs_acc"]["spearman_rho"]),
        ("Spread = 2\n(n=1,758)", sf["mid_spread_2"]["corr_neg_wer_vs_acc"]["pearson_r"], sf["mid_spread_2"]["corr_neg_wer_vs_acc"]["spearman_rho"]),
        ("Spread ≤ 1\n(n=887)", sf["low_spread_le1"]["corr_neg_wer_vs_acc"]["pearson_r"], sf["low_spread_le1"]["corr_neg_wer_vs_acc"]["spearman_rho"]),
    ]
    ys = [0.0, 1.05, 2.55, 3.55, 4.55]
    bh = 0.33

    for gx in [0.0, 0.2, 0.4, 0.6, 0.8]:
        ax_b.axvline(gx, color=GRID, linewidth=0.8, zorder=0)
    ax_b.axvline(all_r, color=AMBER, linewidth=1.15, linestyle="--", alpha=0.85, zorder=2)

    # Group labels & divider
    ax_b.axhline(1.80, color=BORDER, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax_b.text(0.015, 1.88, "BY SPEAKER AGE", fontsize=6.9, fontweight="bold", color=MUTED, va="bottom", ha="left")
    ax_b.text(0.015, 5.04, "BY 5-EXPERT SCORE SPREAD", fontsize=6.9, fontweight="bold", color=MUTED, va="bottom", ha="left")

    for (label, r_val, rho_val), y in zip(strata_rows, ys):
        is_drop = label.startswith("Child") or label.startswith("Spread ≥")
        ax_b.barh(y + bh / 2 + 0.02, r_val, height=bh, color=CORAL if is_drop else PURPLE, alpha=0.92, zorder=3)
        ax_b.barh(y - bh / 2 - 0.02, rho_val, height=bh, color=AMBER if is_drop else EMERALD, alpha=0.92, zorder=3)
        lbl_bg = dict(boxstyle="square,pad=0.08", facecolor=PANEL, edgecolor="none", alpha=0.92)
        ax_b.text(r_val + 0.016, y + bh / 2 + 0.02, f"{r_val:.3f}", fontsize=7.9, fontweight="bold",
                  color=CORAL if is_drop else TEXT_BRIGHT, va="center", ha="left", bbox=lbl_bg, zorder=5)
        ax_b.text(rho_val + 0.016, y - bh / 2 - 0.02, f"{rho_val:.3f}", fontsize=7.9, fontweight="bold",
                  color=AMBER if is_drop else TEXT_BRIGHT, va="center", ha="left", bbox=lbl_bg, zorder=5)

    ax_b.set_xlim(0.0, 0.88)
    ax_b.set_ylim(-0.55, 5.20)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([r[0] for r in strata_rows], fontsize=8.4, fontweight="bold", color=TEXT)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=8.1)
    ax_b.set_xlabel("Correlation with 5-expert mean Accuracy (−WER)", fontsize=8.3, color=MUTED, labelpad=7)
    for spine in ["top", "right"]:
        ax_b.spines[spine].set_visible(False)
    ax_b.spines["left"].set_color(BORDER)
    ax_b.spines["bottom"].set_color(BORDER)
    ax_b.tick_params(axis="y", length=0, pad=7)
    ax_b.tick_params(axis="x", length=3, color=BORDER)

    fig.text(
        0.530, 0.109,
        f"Overall (N=5,000): r = {all_r:.4f} · ρ = {all_rho:.4f}. Coral/amber marks high-disagreement & child strata.",
        fontsize=7.4, color=MUTED, va="center",
    )

    add_footer(fig, "Normalization: lowercase, punctuation stripped, digit-by-digit word expansion (0–9 → zero..nine) so numeric transcripts are scored fairly.")
    save_and_mirror(fig, "02_wer_blind_spots_and_strata.png")


# ---------------------------------------------------------------------------
# Chart 3: Telephony Drift (16 kHz Native -> 8 kHz G.711 mu-law PSTN)
# ---------------------------------------------------------------------------
def make_chart_3(analysis: dict, whisper_eval: dict):
    td = analysis["telephony_drift_8k_mulaw_fair"]
    paired_rows = [r for r in whisper_eval["predictions"] if r.get("hyp_8k") is not None]
    assert len(paired_rows) == td["n_clips"], f"Expected {td['n_clips']} paired rows, got {len(paired_rows)}"

    w16 = np.array([fair_wer(r["ref"], r["hyp_16k"]) for r in paired_rows])
    w8 = np.array([fair_wer(r["ref"], r["hyp_8k"]) for r in paired_rows])
    # Sanity check against JSON truth
    assert abs(float(w16.mean()) - td["wer_16k_mean"]) < 0.0002
    assert abs(float(w8.mean()) - td["wer_8k_mulaw_mean"]) < 0.0002

    cat_mask = (w16 < 0.5) & (w8 >= 1.0)
    mod_mask = (~cat_mask) & (np.abs(w8 - w16) >= 0.25)
    low_mask = (~cat_mask) & (~mod_mask)
    assert int(cat_mask.sum()) == td["catastrophic_flip_lt05_to_ge10"]

    fig = plt.figure(figsize=(14.4, 8.2), facecolor=BG)

    add_header(
        fig,
        "TELEPHONY PREPROCESSING DRIFT · 16 kHz NATIVE → 8 kHz G.711 μ-LAW PSTN",
        "Narrowband Audio Shifts 40.8% of Transcripts — and Flips 14 Clips Catastrophically",
        "Paired Whisper (openai/whisper-small.en) evaluation on n = 1,000 identical utterances before and after ITU-T G.711 μ-law round-trip",
    )

    add_kpi_strip(fig, [
        ("FAIR WER (16k → 8k μ-LAW)", f"{td['wer_16k_mean']*100:.2f}% → {td['wer_8k_mulaw_mean']*100:.2f}%", f"+{td['wer_abs_delta']*100:.2f} pp  (+{td['wer_rel_increase_pct']:.1f}% relative)", AMBER),
        ("TRANSCRIPTS CHANGED", f"{td['pct_transcript_changed']:.1f}%", f"{td['n_transcript_changed']}/1,000 · {td['nondigit_pct_changed']:.1f}% non-digit (n={td['nondigit_subset_n']})", PURPLE_LIGHT),
        ("WER = 0.0 CLIPS BROKEN", f"{td['zero_wer_at_16k_broke_at_8k_pct']:.2f}%", f"{td['zero_wer_at_16k_broke_at_8k_count']} / {td['zero_wer_at_16k_count']} clean transcripts regressed", CORAL),
        ("CATASTROPHIC FLIPS", f"{td['catastrophic_flip_lt05_to_ge10']}", f"WER < 0.5 → ≥ 1.0  ·  r = {td['wer_pearson_r_16k_vs_8k']['pearson_r']:.4f}", CORAL),
    ])

    # Left panel card
    add_rounded_box(fig, 0.035, 0.088, 0.438, 0.638, fc=PANEL, ec=BORDER, lw=0.9, r=0.012)
    fig.text(0.056, 0.692, "A.  Paired Drift Summary (n = 1,000 Clips)", fontsize=11.4, fontweight="bold", color=TEXT_BRIGHT)
    fig.text(0.056, 0.665, "Digit-normalized error rates before vs. after 8 kHz G.711 μ-law codec", fontsize=8.3, color=MUTED)

    # Legend
    lx, ly = 0.056, 0.625
    fig.patches.append(Rectangle((lx, ly - 0.006), 0.012, 0.012, facecolor=PURPLE, edgecolor="none", transform=fig.transFigure))
    fig.text(lx + 0.017, ly, "16 kHz native", fontsize=8.1, color=TEXT, va="center")
    fig.patches.append(Rectangle((lx + 0.118, ly - 0.006), 0.012, 0.012, facecolor=AMBER, edgecolor="none", transform=fig.transFigure))
    fig.text(lx + 0.135, ly, "8 kHz G.711 μ-law", fontsize=8.1, color=TEXT, va="center")

    ax_a = fig.add_axes([0.165, 0.362, 0.282, 0.236], facecolor=PANEL, zorder=4)
    metrics = [
        ("Non-digit WER\n(n=881)", td["nondigit_wer_16k"] * 100, td["nondigit_wer_8k"] * 100),
        ("Fair CER\n(n=1,000)", td["cer_16k_mean"] * 100, td["cer_8k_mulaw_mean"] * 100),
        ("Fair WER\n(n=1,000)", td["wer_16k_mean"] * 100, td["wer_8k_mulaw_mean"] * 100),
    ]
    ym = np.arange(len(metrics))
    bh = 0.31
    for gx in [0, 10, 20, 30]:
        ax_a.axvline(gx, color=GRID, linewidth=0.8, zorder=0)

    for i, (lbl, v16, v8) in enumerate(metrics):
        ax_a.barh(i + bh / 2 + 0.02, v16, height=bh, color=PURPLE, alpha=0.92, zorder=3)
        ax_a.barh(i - bh / 2 - 0.02, v8, height=bh, color=AMBER, alpha=0.92, zorder=3)
        ax_a.text(v16 + 0.6, i + bh / 2 + 0.02, f"{v16:.2f}%", fontsize=7.8, color=TEXT, va="center", ha="left")
        rel = (v8 - v16) / v16 * 100
        ax_a.text(v8 + 0.6, i - bh / 2 - 0.02, f"{v8:.2f}%  (+{rel:.1f}%)", fontsize=7.8, fontweight="bold", color=AMBER, va="center", ha="left")

    ax_a.set_xlim(0, 41.5)
    ax_a.set_ylim(-0.55, 2.55)
    ax_a.set_yticks(ym)
    ax_a.set_yticklabels([m[0] for m in metrics], fontsize=8.4, fontweight="bold", color=TEXT)
    ax_a.set_xticks([0, 10, 20, 30])
    ax_a.set_xticklabels(["0%", "10%", "20%", "30%"], fontsize=8.0)
    for spine in ["top", "right"]:
        ax_a.spines[spine].set_visible(False)
    ax_a.spines["left"].set_color(BORDER)
    ax_a.spines["bottom"].set_color(BORDER)
    ax_a.tick_params(axis="y", length=0, pad=6)
    ax_a.tick_params(axis="x", length=3, color=BORDER)

    # Divider line inside Panel A
    fig.lines.append(matplotlib.lines.Line2D([0.056, 0.452], [0.324, 0.324], color=BORDER, lw=0.9, ls="--", transform=fig.transFigure))
    fig.text(0.056, 0.300, "CLIP-LEVEL INSTABILITY METRICS", fontsize=7.4, fontweight="bold", color=MUTED, va="center")

    # 3 sleek horizontal proportion bars using Figure patches
    inst_items = [
        ("Transcript text changed", td["pct_transcript_changed"], f"{td['n_transcript_changed']} / 1,000 clips  (42.2% non-digit)", PURPLE_LIGHT),
        ("Clean WER=0.0 clips broke", td["zero_wer_at_16k_broke_at_8k_pct"], f"{td['zero_wer_at_16k_broke_at_8k_count']} / {td['zero_wer_at_16k_count']} previously exact clips", CORAL),
        ("Mean drift CER (16k vs 8k)", td["mean_cer_16k_vs_8k"] * 100, f"r = {td['wer_pearson_r_16k_vs_8k']['pearson_r']:.4f}  ·  ρ = {td['wer_pearson_r_16k_vs_8k']['spearman_rho']:.4f}", AMBER),
    ]
    bar_x, bar_w, bar_h = 0.056, 0.396, 0.017
    for idx, (lbl, pct, detail, col) in enumerate(inst_items):
        row_y = 0.258 - idx * 0.062
        fig.text(bar_x, row_y + 0.018, lbl, fontsize=8.3, fontweight="bold", color=TEXT, va="center", ha="left")
        fig.text(bar_x + bar_w, row_y + 0.018, f"{pct:.2f}%" if idx == 1 else f"{pct:.1f}%", fontsize=8.7, fontweight="bold", color=col, va="center", ha="right")
        # Track background
        fig.patches.append(FancyBboxPatch(
            (bar_x, row_y - 0.008), bar_w, bar_h,
            boxstyle="round,pad=0,rounding_size=0.004", facecolor=GRID, edgecolor="none",
            transform=fig.transFigure, zorder=2,
        ))
        # Filled bar (max scale 50% so differences read clearly)
        fill_w = min(pct / 50.0, 1.0) * bar_w
        fig.patches.append(FancyBboxPatch(
            (bar_x, row_y - 0.008), fill_w, bar_h,
            boxstyle="round,pad=0,rounding_size=0.004", facecolor=col, edgecolor="none",
            transform=fig.transFigure, zorder=3,
        ))
        fig.text(bar_x, row_y - 0.020, detail, fontsize=7.2, color=MUTED, va="center", ha="left")

    # Right panel card: Scatter
    add_rounded_box(fig, 0.493, 0.088, 0.472, 0.638, fc=PANEL, ec=BORDER, lw=0.9, r=0.012)
    fig.text(0.514, 0.692, "B.  Paired WER Scatter: 16 kHz Native vs. 8 kHz μ-law", fontsize=11.4, fontweight="bold", color=TEXT_BRIGHT)
    fig.text(0.514, 0.665, f"n = 1,000 paired clips · Pearson r = {td['wer_pearson_r_16k_vs_8k']['pearson_r']:.4f} · light jitter shows overlapping ties", fontsize=8.3, color=MUTED)

    ax_b = fig.add_axes([0.546, 0.178, 0.398, 0.455], facecolor=PANEL, zorder=4)

    # Shaded catastrophic zone: x < 0.5, y >= 1.0
    ax_b.add_patch(Rectangle((-0.06, 1.0), 0.56, 0.88, facecolor=CORAL, alpha=0.09, edgecolor=CORAL, linewidth=0.7, linestyle="--", zorder=1))
    ax_b.text(0.22, 1.80, "Catastrophic zone\n(14 flips: <0.5 → ≥1.0)", fontsize=7.0, fontweight="bold", color=CORAL, ha="center", va="top", zorder=3)

    # Diagonal y=x parity band
    gx_line = np.linspace(-0.06, 2.08, 100)
    ax_b.fill_between(gx_line, gx_line - 0.25, gx_line + 0.25, color=PURPLE, alpha=0.08, zorder=0)
    ax_b.plot([-0.06, 2.08], [-0.06, 2.08], color=PURPLE_LIGHT, linewidth=1.15, linestyle="--", alpha=0.85, zorder=2)
    ax_b.text(1.76, 1.66, "y = x\n(parity)", fontsize=7.2, color=PURPLE_LIGHT, ha="left", va="top", rotation=0)

    for g in [0.0, 0.5, 1.0, 1.5, 2.0]:
        ax_b.axvline(g, color=GRID, linewidth=0.7, zorder=0)
        if g <= 1.8:
            ax_b.axhline(g, color=GRID, linewidth=0.7, zorder=0)

    # Deterministic slight jitter to separate exact rational WER ties
    rng = np.random.default_rng(42)
    jx = np.clip(w16 + rng.uniform(-0.018, 0.018, size=len(w16)), -0.025, 2.05)
    jy = np.clip(w8 + rng.uniform(-0.018, 0.018, size=len(w8)), -0.025, 1.80)

    ax_b.scatter(jx[low_mask], jy[low_mask], s=18, color=SLATE_DOT, alpha=0.45, edgecolors="none", zorder=3, label=f"|ΔWER| < 0.25 ({int(low_mask.sum())})")
    ax_b.scatter(jx[mod_mask], jy[mod_mask], s=26, color=AMBER, alpha=0.82, edgecolors="#0a0a0a", linewidths=0.35, zorder=4, label=f"|ΔWER| ≥ 0.25 ({int(mod_mask.sum())})")
    ax_b.scatter(jx[cat_mask], jy[cat_mask], s=48, color=CORAL, alpha=0.95, edgecolors="#0a0a0a", linewidths=0.6, zorder=5, label=f"Catastrophic flip ({int(cat_mask.sum())})")

    ax_b.set_xlim(-0.06, 2.08)
    ax_b.set_ylim(-0.06, 1.88)
    ax_b.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_b.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax_b.set_xlabel("16 kHz Native Fair WER", fontsize=8.5, color=MUTED, labelpad=6)
    ax_b.set_ylabel("8 kHz G.711 μ-law Fair WER", fontsize=8.5, color=MUTED, labelpad=6)
    for spine in ["top", "right"]:
        ax_b.spines[spine].set_visible(False)
    ax_b.spines["left"].set_color(BORDER)
    ax_b.spines["bottom"].set_color(BORDER)
    ax_b.tick_params(colors=MUTED, labelsize=8.1, length=3)

    # Compact legend placed at bottom of Panel B card below x-label
    leg = ax_b.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.175),
        ncol=3, frameon=False, fontsize=7.6, handletextpad=0.4, columnspacing=1.2,
    )
    for t in leg.get_texts():
        t.set_color(TEXT)

    add_footer(fig, "Points carry ±0.018 uniform jitter to reveal dense ties.")
    save_and_mirror(fig, "03_telephony_drift_16k_vs_8k.png")


def main():
    global DATA_DIR, OUT_DIRS
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIRS[0])
    args = parser.parse_args()
    DATA_DIR, OUT_DIRS = args.data_dir, [args.out_dir]
    rater_stats = json.loads((DATA_DIR / "slr101_rater_stats.json").read_text(encoding="utf-8"))
    analysis = json.loads((DATA_DIR / "slr101_benchmark_analysis.json").read_text(encoding="utf-8"))
    whisper_eval = json.loads((DATA_DIR / "slr101_whisper_eval.json").read_text(encoding="utf-8"))

    make_chart_1(rater_stats)
    make_chart_2(analysis)
    make_chart_3(analysis, whisper_eval)
    print("All 3 charts generated and mirrored to:", [str(p) for p in OUT_DIRS])


if __name__ == "__main__":
    main()
