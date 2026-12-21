#!/usr/bin/env python3
"""Generate six publication figures (300-dpi PNG and vector PDF under figures/)
and the 14-sheet supplementary workbook (supplementary/Supplementary_Tables.xlsx).

Publication figure rendering and 14-sheet supplementary workbook builder.
All numeric values are read dynamically from results/stage1..stage5_diagnostics/.
"""
import json
import os
import platform
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ST1 = os.path.join(ROOT, "results/stage1")
ST2 = os.path.join(ROOT, "results/stage2_geneformer")
ST3 = os.path.join(ROOT, "results/stage3_sctenifold")
ST4 = os.path.join(ROOT, "results/stage4_lincs")
ST5 = os.path.join(ROOT, "results/stage5_diagnostics")

FIG_DIR = os.path.join(ROOT, "figures")
SUPP_DIR = os.path.join(ROOT, "supplementary")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(SUPP_DIR, exist_ok=True)

# Clean academic palette
C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_ORANGE = "#D95F02"
C_RED = "#B2182B"
C_SLATE = "#4D5B6A"
C_LIGHT = "#D3D9E2"
C_GOLD = "#C58B00"
C_PURPLE = "#6A3D9A"
C_BG = "#F8FAFC"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

PERT_LABELS = {
    "del_HDAC1": "HDAC1 del",
    "del_HDAC2": "HDAC2 del",
    "del_HDAC3": "HDAC3 del",
    "del_HDAC1_HDAC2": "HDAC1+2 del",
    "del_HDAC1_HDAC2_HDAC3": "HDAC1+2+3 del",
    "del_JAK1": "JAK1 del",
    "del_JAK2": "JAK2 del",
    "del_JAK1_JAK2": "JAK1+2 del",
    "del_STAT1": "STAT1 del",
    "del_ESR1": "ESR1 del",
    "oe_STAT1": "STAT1 OE",
    "oe_IRF1": "IRF1 OE",
    "oe_NLRC5": "NLRC5 OE",
}

PERT_ORDER_13 = [
    "del_HDAC1", "del_HDAC2", "del_HDAC3", "del_HDAC1_HDAC2", "del_HDAC1_HDAC2_HDAC3",
    "del_JAK1", "del_JAK2", "del_JAK1_JAK2", "del_STAT1", "del_ESR1",
    "oe_STAT1", "oe_IRF1", "oe_NLRC5",
]
PERT_ORDER_10 = PERT_ORDER_13[:10]


def panel_label(ax, label, x=-0.14, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            color="#111827", va="top", ha="left")


def save_fig(fig, stem):
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf")


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "NA"
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


# =============================================================================
# FIGURE 1: 4-Stage Workflow + Epithelial APP Suppression & Multi-Omics
# =============================================================================
def build_fig1():
    wu_pb = pd.read_csv(os.path.join(ST1, "wu_epithelial_pseudobulk.csv"))
    wu_st = json.load(open(os.path.join(ST1, "wu_epithelial_stats.json")))
    wu_gate = json.load(open(os.path.join(ST1, "wu_marker_gate_validation.json")))
    pal_pb = pd.read_csv(os.path.join(ST1, "pal_donor_pseudobulk.csv"))
    pal_st = json.load(open(os.path.join(ST1, "pal_epithelial_stats.json")))
    meth_df = pd.read_csv(os.path.join(ST1, "tcga_app_methylation_full.csv"))
    tcga_st = json.load(open(os.path.join(ST1, "tcga_scanb_app_stats.json")))
    meta_st = json.load(open(os.path.join(ST5, "uncertainty_meta_summary.json")))

    fig = plt.figure(figsize=(15.0, 11.2))
    gs_outer = fig.add_gridspec(3, 1, height_ratios=[0.85, 1.15, 1.15], hspace=0.52)
    gs_mid = gs_outer[1].subgridspec(1, 3, wspace=0.45)
    gs_bot = gs_outer[2].subgridspec(1, 2, wspace=0.72)

    # Panel A: Unified Four-Stage Computational Workflow
    axA = fig.add_subplot(gs_outer[0])
    axA.axis("off")
    axA.set_xlim(0, 100)
    axA.set_ylim(0, 26)
    panel_label(axA, "A", x=-0.02, y=1.05)
    axA.set_title("Four-stage computational benchmarking architecture (Scripts 01–06 + 02b)", loc="left", pad=6)

    boxes = [
        (1, "Stage 1: Clinical & Single-Cell APP Atlas\n(Script 01)",
         "Wu et al. (28,844 cells, LMM + marker gates)\nPal et al. (43 non-BRCA1 donors, -B1 excl.)\nTCGA-BRCA (n=1,070; 450K +/-500bp vs all)\nSCAN-B bulk RNA-seq (n=3,409)", C_NAVY),
        (26, "Stage 2: Zero-Shot Geneformer-V2-104M\n(Scripts 02 & 02b)",
         "ER+ Core Pool (450 cells, 9 donors) & sec pools\nTarget-matched nulls (25/KO; rank, det, TVD)\nCalibrated n=36 del / n=45 OE + HK4 control\nDirectional cosine shifts & donor stability", C_TEAL),
        (51, "Stage 3: GRN scTenifoldKnk Benchmark\n(Script 03)",
         "1,000-cell primary & 450-cell common pool\nDense |W| (d=2 & d=30) vs q=0.95 / W+1 Box-Cox\n100 out-degree nulls/KO + HK4 & BH-FDR\n3 random seeds + 9-donor LODO stability", C_ORANGE),
        (76, "Stage 4 & Diagnostics: LINCS & Fairness\n(Scripts 04-06)",
         "MCF-7 CRISPR (53 KOs + 54 controls, LM/INF)\nComplete 1,732 (24 h) & 1,760 compound ranks\nCommon-450 3-cov resid + 4 trivial baselines\nSame-outcome |z| vs signed z & RE meta-analysis", C_RED),
    ]
    for x0, title, body, col in boxes:
        rect = mpatches.FancyBboxPatch((x0, 2), 22.5, 20.5, boxstyle="round,pad=0.6,rounding_size=1.2",
                                       linewidth=1.5, edgecolor=col, facecolor="#F8FAFC")
        axA.add_patch(rect)
        axA.add_patch(mpatches.Rectangle((x0 - 0.6, 17.5), 23.7, 5.2, linewidth=0, facecolor=col, alpha=0.92))
        axA.text(x0 + 11.2, 20.1, title, color="white", fontsize=8.0, fontweight="bold", ha="center", va="center")
        axA.text(x0 + 11.2, 9.6, body, color="#1F2937", fontsize=7.3, ha="center", va="center", linespacing=1.45)
    for ax_x in [23.8, 48.8, 73.8]:
        axA.annotate("", xy=(ax_x + 1.8, 12.2), xytext=(ax_x, 12.2),
                     arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=1.8))

    # Panel B: Wu Marker-Gate Validation
    axB = fig.add_subplot(gs_mid[0])
    panel_label(axB, "B", x=-0.20, y=1.08)
    g1 = wu_gate["primary_epi_gate"]
    g2 = wu_gate["stringent_luminal_gate"]
    cats = ["Epithelial\nprecision", "Leukocyte\nleakage", "Stromal\nleakage"]
    v1 = [g1["epithelial_precision_pct"], g1["leukocyte_leakage_pct"], g1["stromal_vascular_leakage_pct"]]
    v2 = [g2["epithelial_precision_pct"], g2["leukocyte_leakage_pct"], g2["stromal_vascular_leakage_pct"]]
    xb = np.arange(len(cats))
    axB.bar(xb - 0.18, v1, 0.34, color=C_TEAL, label=f"Primary Epi (n={g1['n_gated_cells']:,})")
    axB.bar(xb + 0.18, v2, 0.34, color=C_NAVY, label=f"Stringent Luminal (n={g2['n_gated_cells']:,})")
    for i in range(len(cats)):
        axB.text(xb[i] - 0.18, v1[i] + 1.5, f"{v1[i]:.1f}%", ha="center", va="bottom", fontsize=7.2)
        axB.text(xb[i] + 0.18, v2[i] + 1.5, f"{v2[i]:.1f}%", ha="center", va="bottom", fontsize=7.2)
    axB.set_xticks(xb)
    axB.set_xticklabels(cats)
    axB.set_ylim(0, 118)
    axB.set_ylabel("Percentage of gated cells (%)")
    axB.set_title("Wu marker-gate sensitivity (N=100,064)")
    axB.legend(frameon=False, loc="upper right")
    axB.text(0.5, 0.56,
             f"ER+ donor APP4 vs author cancer epi:\nPrimary rho={g1['er_donor_app4_spearman_vs_author_cancer_epi']:.3f} (P={g1['er_donor_app4_p_vs_author_cancer_epi']:.4f})\n"
             f"Stringent rho={g2['er_donor_app4_spearman_vs_author_cancer_epi']:.3f} (P={g2['er_donor_app4_p_vs_author_cancer_epi']:.4f})",
             transform=axB.transAxes, fontsize=7.1, bbox=dict(boxstyle="round,pad=0.3", fc="#F1F5F9", ec="#CBD5E1"))

    # Panel C: Wu & Pal Donor-Level APP4 across subtypes (non-BRCA1)
    axC = fig.add_subplot(gs_mid[1])
    panel_label(axC, "C", x=-0.18, y=1.08)
    wf = wu_pb[wu_pb["passes_ge20_filter"]].copy()
    wu_groups = [
        ("Wu Norm", wf[wf["celltype"] == "Normal Epithelial"], C_TEAL),
        ("Wu ER+", wf[(wf["celltype"] == "Cancer Epithelial") & (wf["subtype"] == "ER+")], C_RED),
        ("Wu TNBC", wf[(wf["celltype"] == "Cancer Epithelial") & (wf["subtype"] == "TNBC")], C_ORANGE),
        ("Pal Norm", pal_pb[pal_pb["group"] == "Normal"], C_TEAL),
        ("Pal ER+", pal_pb[pal_pb["group"] == "ER+"], C_RED),
        ("Pal TNBC", pal_pb[pal_pb["group"] == "TNBC"], C_ORANGE),
    ]
    pos = [0, 1, 2, 3.6, 4.6, 5.6]
    rng_jit = np.random.default_rng(7)
    for x, (lbl, sub, col) in zip(pos, wu_groups):
        vals = sub["APP4"].values
        med = np.median(vals)
        q25, q75 = np.percentile(vals, [25, 75])
        axC.plot([x - 0.25, x + 0.25], [med, med], color="#111827", lw=2.0, zorder=4)
        axC.vlines(x, q25, q75, color="#111827", lw=1.2, zorder=3)
        jit = rng_jit.uniform(-0.14, 0.14, size=len(vals))
        axC.scatter(x + jit, vals, s=22, color=col, alpha=0.82, edgecolors="white", lw=0.4, zorder=3)
        axC.text(x, 0.18, f"n={len(vals)}", ha="center", va="top", fontsize=6.9, color=C_SLATE)

    # Connect 4 Wu paired donors
    wu_p4 = set(wu_st["paired_normal_er_donors"])
    norm_map = wf[wf["celltype"] == "Normal Epithelial"].set_index("patient")["APP4"]
    er_map = wf[(wf["celltype"] == "Cancer Epithelial") & (wf["subtype"] == "ER+")].set_index("patient")["APP4"]
    for d in wu_p4:
        if d in norm_map.index and d in er_map.index:
            axC.plot([0, 1], [norm_map.loc[d], er_map.loc[d]], color=C_SLATE, ls="--", lw=0.9, alpha=0.65)

    w_lmm = wu_st["comparisons"]["APP4"]["lmm_er_vs_normal"]
    p_lmm = pal_st["primary_non_brca1"]["comparisons"]["APP4"]["lmm_normal_vs_er"]
    p_et = pal_st["primary_non_brca1"]["comparisons"]["APP4"]["indep_er_vs_tnbc"]
    axC.set_xticks(pos)
    axC.set_xticklabels([g[0] for g in wu_groups], rotation=22, ha="right")
    axC.set_ylim(0.0, 3.55)
    axC.set_ylabel("Donor APP4 expression (ln(CP10K+1))")
    axC.set_title("Donor APP4 suppression (-B1 excluded in Pal)")
    axC.text(0.03, 0.97,
             f"Wu LMM: P={w_lmm['p_value']:.2e} (q={w_lmm['q_bh']:.2e})\n"
             f"Pal OLS-cl: P={p_lmm['p_value']:.4f} | ER+ vs TNBC MWU P={p_et['p_mwu']:.4f}",
             transform=axC.transAxes, va="top", fontsize=6.7,
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#FDBA74"))

    # Panel D: TCGA 450K Methylation (Promoter [-1500,+500] vs All Gene-Annotated)
    axD = fig.add_subplot(gs_mid[2])
    panel_label(axD, "D", x=-0.18, y=1.08)
    genes_m = ["HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5", "ESR1", "HDAC1", "HDAC2"]
    prom = meth_df[meth_df["probe_window"] == "promoter_TSS1500_to_500"].set_index("gene").loc[genes_m]
    allg = meth_df[meth_df["probe_window"] == "all_gene_annotated"].set_index("gene").loc[genes_m]
    ym = np.arange(len(genes_m))[::-1]
    axD.axvline(0, color=C_SLATE, ls="--", lw=1.0)
    axD.errorbar(prom["ols_beta_luminal_adj_immune"], ym + 0.16,
                 xerr=[prom["ols_beta_luminal_adj_immune"] - prom["ols_ci_95_low"],
                       prom["ols_ci_95_high"] - prom["ols_beta_luminal_adj_immune"]],
                 fmt="o", color=C_RED, ms=5, capsize=2.5, lw=1.3, label="Promoter [-1500, +500]")
    axD.errorbar(allg["ols_beta_luminal_adj_immune"], ym - 0.16,
                 xerr=[allg["ols_beta_luminal_adj_immune"] - allg["ols_ci_95_low"],
                       allg["ols_ci_95_high"] - allg["ols_beta_luminal_adj_immune"]],
                 fmt="s", color=C_NAVY, ms=4.5, capsize=2.5, lw=1.3, label="All annotated probes")
    for i, g in enumerate(genes_m):
        qp = prom.loc[g, "ols_q_luminal_adj_bh"]
        star = "***" if qp < 1e-3 else ("*" if qp < 0.05 else "ns")
        axD.text(0.118, ym[i], f"prom: {star}", fontsize=6.8, va="center", ha="right",
                 color=C_RED if star != "ns" else C_SLATE)
    axD.set_yticks(ym)
    axD.set_yticklabels([f"{g} ({int(prom.loc[g,'n_probes_in_matrix'])}/{int(allg.loc[g,'n_probes_in_matrix'])}p)" for g in genes_m], fontsize=7.1)
    axD.set_xlim(-0.095, 0.122)
    axD.set_ylim(-0.8, len(genes_m) - 0.1)
    axD.set_xlabel("Immune-adjusted beta (Luminal vs Basal, n=491)")
    axD.set_title("TCGA 450K methylation (PTPRC+CD8 adj.)")
    axD.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower left", fontsize=6.7)

    # Panel E: TCGA Purity-Adjusted ESR1 vs SCAN-B Unadjusted Spearman
    axE = fig.add_subplot(gs_bot[0])
    panel_label(axE, "E", x=-0.12, y=1.08)
    g_list = ["APP4", "HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5"]
    xe = np.arange(len(g_list))
    tcga_r = [tcga_st["tcga_purity_adjusted_ESR1"][g]["ols_beta_ESR1_adj_immune"] for g in g_list]
    tcga_err = [1.96 * tcga_st["tcga_purity_adjusted_ESR1"][g]["ols_se_ESR1_adj_immune"] for g in g_list]
    scan_r = [tcga_st["scanb_esr1_correlations_unadjusted"][g]["rho_ESR1_unadjusted"] for g in g_list]

    axE2 = axE.twinx()
    axE2.spines["top"].set_visible(False)
    b1 = axE.bar(xe - 0.18, tcga_r, 0.34, yerr=tcga_err, capsize=2.5, color=C_NAVY, alpha=0.88,
                 label=f"TCGA immune-adj OLS beta (n={tcga_st['tcga_n_tumor']})")
    b2 = axE2.bar(xe + 0.18, scan_r, 0.34, color=C_TEAL, alpha=0.82,
                  label=f"SCAN-B unadj. Spearman rho (n={tcga_st['scanb_n']:,})")
    axE.axhline(0, color="#111827", lw=0.8)
    axE.set_xticks(xe)
    axE.set_xticklabels(g_list)
    axE.set_ylabel("TCGA OLS beta vs ESR1\n(PTPRC+CD8 adj.)", color=C_NAVY)
    axE2.set_ylabel("SCAN-B Spearman rho\nvs ESR1 (unadjusted)", color=C_TEAL)
    axE.set_ylim(-0.155, 0.025)
    axE2.set_ylim(-0.50, 0.08)
    axE.set_title("ESR1 inverse association (adjusted TCGA vs unadjusted SCAN-B)")
    h1, l1 = axE.get_legend_handles_labels()
    h2, l2 = axE2.get_legend_handles_labels()
    axE.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", loc="lower left", fontsize=6.8)

    # Panel F: Cross-Cohort Meta-Analysis Forest Summary (Wu + Pal)
    axF = fig.add_subplot(gs_bot[1])
    panel_label(axF, "F", x=-0.34, y=1.08)
    m_ne = meta_st["meta_independent_er_vs_normal_app4"]
    m_et = meta_st["meta_independent_er_vs_tnbc_app4"]
    forest_items = [
        ("Wu indep Norm vs ER+", m_ne["wu_g"], 1.96 * np.sqrt(m_ne["wu_var"]), C_SLATE),
        ("Pal indep Norm vs ER+", m_ne["pal_g"], 1.96 * np.sqrt(m_ne["pal_var"]), C_SLATE),
        (f"Pooled RE (I2={m_ne['I2_pct']:.0f}%)", m_ne["re_est"], 1.96 * m_ne["re_se"], C_RED),
        ("Wu ER+ vs TNBC", m_et["wu_g"], 1.96 * np.sqrt(m_et["wu_var"]), C_SLATE),
        ("Pal indep ER+ vs TNBC", m_et["pal_g"], 1.96 * np.sqrt(m_et["pal_var"]), C_SLATE),
        (f"Pooled RE (I2={m_et['I2_pct']:.0f}%)", m_et["re_est"], 1.96 * m_et["re_se"], C_ORANGE),
    ]
    yf = np.arange(len(forest_items))[::-1]
    axF.axvline(0, color="#111827", ls="--", lw=1.0)
    for i, (lbl, est, ci, col) in enumerate(forest_items):
        marker = "D" if "Pooled" in lbl else "o"
        axF.errorbar(est, yf[i], xerr=ci, fmt=marker, color=col, ms=5.5, capsize=3, lw=1.4)
        axF.text(0.14, yf[i], f"{est:.2f} [{est-ci:.2f}, {est+ci:.2f}]", va="center", fontsize=6.9,
                 color=col if "Pooled" in lbl else "#374151")
    axF.set_yticks(yf)
    axF.set_yticklabels([x[0] for x in forest_items], fontsize=7.0)
    axF.set_xlim(-4.3, 2.3)
    axF.set_xlabel("Hedges' g (independent donors)")
    axF.set_title("Random-effects cross-cohort meta-analysis (APP4)")

    save_fig(fig, "Fig1_Epithelial_APP_Multiomics")


# =============================================================================
# FIGURE 2: Geneformer-V2-104M Target-Matched Null Benchmark
# =============================================================================
def build_fig2():
    gf_sum = json.load(open(os.path.join(ST2, "gf_perturbation_summary.json")))
    gf_null = pd.read_csv(os.path.join(ST2, "gf_null_summary.csv"))
    gf_don = pd.read_csv(os.path.join(ST2, "gf_donor_stability.csv"))

    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.32)

    # Panel A: Calibrated Observed vs Target-Specific Matched Null (APP4 vs HK4)
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    y = np.arange(len(PERT_ORDER_13))[::-1]
    obs_a4 = [gf_sum[p]["cal_app4_mean_pct"] * 100 for p in PERT_ORDER_13]
    null_a4 = [gf_sum[p]["null_app4_pct_mean"] * 100 for p in PERT_ORDER_13]
    obs_hk = [gf_sum[p]["cal_hk_mean_pct"] * 100 for p in PERT_ORDER_13]
    for i, p in enumerate(PERT_ORDER_13):
        tkey = "OE_shared" if p.startswith("oe_") else p
        nd = gf_null[gf_null["target_pert"] == tkey]["app4_mean_pct"].values * 100
        lo, hi = np.percentile(nd, [5, 95])
        axA.plot([lo, hi], [y[i], y[i]], color=C_LIGHT, lw=5.5, solid_capstyle="round", zorder=1)
        axA.scatter(null_a4[i], y[i], color=C_SLATE, s=26, marker="|", lw=1.8, zorder=2,
                    label="Matched null mean (5-95% band)" if i == 0 else "")
        axA.scatter(obs_hk[i], y[i] - 0.16, color=C_GOLD, s=24, marker="^", zorder=3,
                    label="HK4 calibrated control" if i == 0 else "")
        col = C_RED if gf_sum[p]["null_q_app4_pct"] < 0.05 else (C_ORANGE if gf_sum[p]["null_p_app4_pct"] < 0.05 else C_TEAL)
        axA.scatter(obs_a4[i], y[i] + 0.12, color=col, s=36, zorder=4,
                    label="Observed APP4 (calibrated)" if i == 0 else "")
        k_ex = gf_sum[p]["exceed_app4_pct"]
        nn = gf_sum[p]["n_nulls"]
        qp = gf_sum[p]["null_q_app4_pct"]
        sig_tag = f"q={qp:.3f}" if qp < 0.10 else f"{k_ex}/{nn}"
        axA.text(101.5, y[i], sig_tag, va="center", fontsize=6.9, color=C_RED if qp < 0.05 else C_SLATE)

    axA.axvline(50, color="#9CA3AF", ls=":", lw=1.0)
    axA.set_yticks(y)
    axA.set_yticklabels([PERT_LABELS[p] for p in PERT_ORDER_13])
    axA.set_xlim(0, 120)
    axA.set_ylim(-0.8, len(PERT_ORDER_13) - 0.1)
    axA.set_xlabel("Calibrated mean displacement percentile (%)")
    axA.set_title("Geneformer-V2: target-matched null vs APP4 & HK4")
    axA.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1",
               loc="lower left", bbox_to_anchor=(0.28, 0.015), fontsize=6.6)

    # Panel B: Directional Control Separation (Unsigned APP4 vs Delta cos normal)
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    lbl_offsets = {
        "oe_STAT1": (1.8, -0.05), "oe_IRF1": (1.8, 0.05), "oe_NLRC5": (1.8, 0.02),
        "del_ESR1": (1.8, -0.04), "del_HDAC1_HDAC2_HDAC3": (1.6, 0.08), "del_HDAC3": (1.6, 0.06),
        "del_HDAC2": (-12.0, -0.22), "del_HDAC1": (1.6, -0.06), "del_HDAC1_HDAC2": (1.6, 0.12),
        "del_STAT1": (-11.0, 0.08), "del_JAK1": (-11.0, 0.10), "del_JAK2": (-10.0, 0.15), "del_JAK1_JAK2": (-13.0, -0.18),
    }
    for p in PERT_ORDER_13:
        x_val = gf_sum[p]["cal_app4_mean_pct"] * 100
        y_val = gf_sum[p]["cal_delta_cos_normal"] * 1e4
        if p.startswith("oe_"):
            col, mk = C_TEAL, "D"
        elif "JAK" in p or "STAT1" in p:
            col, mk = C_NAVY, "s"
        elif p == "del_ESR1":
            col, mk = C_PURPLE, "^"
        else:
            col, mk = C_RED, "o"
        axB.scatter(x_val, y_val, color=col, marker=mk, s=55, edgecolors="white", lw=0.6, zorder=4)
        dx, dy = lbl_offsets.get(p, (1.5, 0.05))
        axB.text(x_val + dx, y_val + dy, PERT_LABELS[p], fontsize=6.7, color=col)
    axB.axhline(0, color=C_SLATE, ls="--", lw=1.0)
    axB.axvline(50, color=C_SLATE, ls=":", lw=1.0)
    axB.set_xlim(2, 92)
    axB.set_ylim(-0.85, 2.45)
    axB.set_xlabel("Calibrated unsigned APP4 displacement percentile (%)")
    axB.set_ylabel("Shift toward Normal epithelial centroid (x10^-4 cos sim)")
    axB.set_title("Unsigned magnitude vs directional centroid movement")

    # Panel C: Single-Deletion Null Token-Rank Confounding (APP4 vs Global Shift)
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    sdel = gf_null[gf_null["target_pert"].isin([
        "del_HDAC1", "del_HDAC2", "del_HDAC3", "del_JAK1", "del_JAK2", "del_STAT1", "del_ESR1"
    ])]
    axC2 = axC.twinx()
    axC2.spines["top"].set_visible(False)
    axC.scatter(sdel["mean_v2_rank"], sdel["app4_mean_shift"] * 1e3, s=16, alpha=0.62, color=C_RED,
                label="Null APP4 shift (left)")
    axC2.scatter(sdel["mean_v2_rank"], sdel["global_mean_shift"] * 1e3, s=15, alpha=0.55, marker="x", color=C_NAVY,
                 label="Null global shift (right)")

    kranks = gf_sum["_meta"]["key_gene_v2_median_ranks_core"]
    for tg, yfrac in [("ESR1", 0.35), ("HDAC2", 0.25), ("STAT1", 0.96), ("JAK1", 0.96)]:
        rk = kranks.get(tg)
        if rk is not None:
            axC.axvline(rk, color=C_SLATE, ls=":", lw=0.8, alpha=0.7)
            lbl_g = "STAT1/HDAC1" if tg == "STAT1" else tg
            axC.text(rk + 22, yfrac, lbl_g, transform=axC.get_xaxis_transform(), fontsize=6.6, rotation=90, va="top", color=C_SLATE)

    rm = gf_sum["_meta"]
    axC.set_ylim(1.5, 6.2)
    axC2.set_ylim(1.2, 9.8)
    axC.set_xlabel("Target gene median V2 token rank in pool")
    axC.set_ylabel("APP4 mean cosine shift (x10^-3)", color=C_RED)
    axC2.set_ylabel("Global mean cosine shift (x10^-3)", color=C_NAVY)
    axC.set_title("Token-rank confounding: APP4 vs global displacement")
    h1, l1 = axC.get_legend_handles_labels()
    h2, l2 = axC2.get_legend_handles_labels()
    axC.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1",
               loc="upper left", bbox_to_anchor=(0.24, 0.98), fontsize=6.8)
    axC.text(0.03, 0.06,
             f"Rank vs APP4 shift rho={rm['single_null_rank_vs_app4_shift_rho']:.3f} (P={fmt_p(rm['single_null_rank_vs_app4_shift_p'])})\n"
             f"Rank vs global shift rho={rm['single_null_rank_vs_global_shift_rho']:.3f} (P={fmt_p(rm['single_null_rank_vs_global_shift_p'])})",
             transform=axC.transAxes, fontsize=7.0, bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))

    # Panel D: Across-Donor Reproducibility across 9 ER+ Donors
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    key_p = ["del_HDAC2", "del_HDAC1_HDAC2_HDAC3", "del_JAK1", "del_STAT1", "del_ESR1", "oe_STAT1"]
    sub_don = gf_don[gf_don["perturbation"].isin(key_p)].copy()
    x_pos = np.arange(len(key_p))
    rng_j = np.random.default_rng(11)
    for idx_k, pn in enumerate(key_p):
        vals = sub_don[sub_don["perturbation"] == pn]["app4_mean_pct"].dropna().values * 100
        if len(vals) == 0:
            continue
        col = C_TEAL if pn.startswith("oe_") else (C_NAVY if ("JAK" in pn or "STAT1" in pn) else C_RED)
        axD.boxplot([vals], positions=[idx_k], widths=0.45, patch_artist=True,
                    boxprops=dict(facecolor=col, alpha=0.22, edgecolor=col),
                    medianprops=dict(color="#111827", lw=1.6),
                    whiskerprops=dict(color=col), capprops=dict(color=col), showfliers=False)
        axD.scatter(idx_k + rng_j.uniform(-0.1, 0.1, size=len(vals)), vals, s=18, color=col, alpha=0.85, zorder=4)
    axD.axhline(50, color="#9CA3AF", ls=":", lw=1.0)
    axD.set_xticks(x_pos)
    axD.set_xticklabels([PERT_LABELS[p] for p in key_p], rotation=20, ha="right")
    axD.set_ylim(0, 105)
    axD.set_ylabel("Donor-level APP4 displacement percentile (%)")
    axD.set_title("Per-donor APP4 stability across 9 ER+ patients")

    save_fig(fig, "Fig2_Geneformer_Null_Benchmark")


# =============================================================================
# FIGURE 3: scTenifoldKnk GRN Benchmark, Reference Spec & Stability
# =============================================================================
def build_fig3():
    st_sum = json.load(open(os.path.join(ST3, "st_perturbation_summary.json")))
    ref_df = pd.read_csv(os.path.join(ST3, "st_reference_spec_comparison.csv")).set_index("perturbation")
    stab_df = pd.read_csv(os.path.join(ST3, "st_stability_seeds_and_lodo.csv"))
    gf_sum = json.load(open(os.path.join(ST2, "gf_perturbation_summary.json")))

    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.32)

    # Panel A: Reference-Spec & Dimension Sensitivity on Identical 1,000-cell Input
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    xa = np.arange(len(PERT_ORDER_10))
    w = 0.20
    axA.bar(xa - 1.5 * w, ref_df.loc[PERT_ORDER_10, "dense_absW_app4_pct_d2"] * 100, w, color=C_NAVY, label="Dense |W| (d=2)")
    axA.bar(xa - 0.5 * w, ref_df.loc[PERT_ORDER_10, "dense_absW_app4_pct_d30"] * 100, w, color=C_TEAL, label="Dense |W| (d=30)")
    axA.bar(xa + 0.5 * w, ref_df.loc[PERT_ORDER_10, "q95_sparse_absW_app4_pct"] * 100, w, color=C_ORANGE, label="q=0.95 |W| Box-Cox")
    axA.bar(xa + 1.5 * w, ref_df.loc[PERT_ORDER_10, "q95_sparse_Wplus1_app4_pct"] * 100, w, color=C_RED, label="q=0.95 W+1 Box-Cox")
    axA.axhline(50, color="#9CA3AF", ls=":", lw=1.0)
    axA.set_xticks(xa)
    axA.set_xticklabels([PERT_LABELS[p] for p in PERT_ORDER_10], rotation=28, ha="right")
    axA.set_ylim(0, 118)
    axA.set_ylabel("Mean APP4 displacement percentile (%)")
    axA.set_title("scTenifoldKnk implementation & d=2 vs d=30 sensitivity")
    axA.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.8)
    med_r_abs = ref_df["rho_dense_vs_q95_absW"].median()
    med_r_shf = ref_df["rho_dense_vs_q95_Wplus1"].median()
    axA.text(0.98, 0.97, f"Median rank rho vs dense:\nq95 |W|={med_r_abs:.2f}; W+1={med_r_shf:.2f}",
             transform=axA.transAxes, ha="right", va="top", fontsize=6.8,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))

    # Panel B: Out-Degree-Matched Null Calibration (100 nulls/KO)
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    yb = np.arange(len(PERT_ORDER_10))[::-1]
    for i, p in enumerate(PERT_ORDER_10):
        obs_p = st_sum[p]["app4_mean_pct"] * 100
        nul_p = st_sum[p]["null_app4_pct_mean"] * 100
        hk_p = st_sum[p]["hk_mean_pct"] * 100
        pv = st_sum[p]["null_p_app4_pct"]
        qv = st_sum[p]["null_q_app4_pct"]
        col = C_RED if qv < 0.05 else (C_ORANGE if pv < 0.05 else C_NAVY)
        axB.barh(yb[i] + 0.16, obs_p, 0.30, color=col, label="Observed APP4" if i == 0 else "")
        axB.barh(yb[i] - 0.16, nul_p, 0.30, color=C_LIGHT, edgecolor=C_SLATE, lw=0.6, label="100 out-deg nulls mean" if i == 0 else "")
        axB.scatter(hk_p, yb[i] + 0.16, color=C_GOLD, marker="^", s=26, zorder=5, label="HK4 control" if i == 0 else "")
        tag = f"k={st_sum[p]['exceed_app4_pct']}/100 (P={pv:.3f}, q={qv:.3f})"
        axB.text(max(obs_p, nul_p, hk_p) + 2.5, yb[i], tag, va="center", fontsize=6.6,
                 color=C_RED if qv < 0.05 else (C_ORANGE if pv < 0.05 else C_SLATE))
    axB.set_yticks(yb)
    axB.set_yticklabels([PERT_LABELS[p] for p in PERT_ORDER_10])
    axB.set_xlim(0, 168)
    axB.set_ylim(-2.1, len(PERT_ORDER_10) - 0.1)
    axB.set_xlabel("Mean displacement percentile (%)")
    axB.set_title("scTenifoldKnk out-degree-matched null calibration")
    axB.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1",
               loc="lower right", ncol=3, fontsize=6.5)

    # Panel C: Multi-Seed (3 seeds, 1000-cell) & 9-Donor LODO (450-cell) Stability
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    stab_perts = ["del_HDAC2", "del_HDAC1_HDAC2_HDAC3", "del_JAK1"]
    short_p = {"del_HDAC2": "HDAC2", "del_HDAC1_HDAC2_HDAC3": "HDAC1-3", "del_JAK1": "JAK1"}
    rng_j = np.random.default_rng(19)
    positions = []
    tick_lbls = []
    idx_c = 0
    for pn in stab_perts:
        for ax_type, short_ax, col in [("seed_1000cell", "3 seeds", C_NAVY), ("LODO_450cell", "9 LODO", C_TEAL)]:
            sub = stab_df[(stab_df["perturbation"] == pn) & (stab_df["stability_axis"] == ax_type)]
            vals = sub["app4_mean_pct"].values * 100
            axC.boxplot([vals], positions=[idx_c], widths=0.5, patch_artist=True,
                        boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col),
                        medianprops=dict(color="#111827", lw=1.6),
                        whiskerprops=dict(color=col), capprops=dict(color=col), showfliers=False)
            axC.scatter(idx_c + rng_j.uniform(-0.1, 0.1, size=len(vals)), vals, s=20, color=col, alpha=0.85, zorder=4)
            rdeg = sub["rho_vs_outdeg"].mean()
            axC.text(idx_c, 6.0, f"deg r={rdeg:.2f}", ha="center", fontsize=6.5, color=col)
            positions.append(idx_c)
            tick_lbls.append(f"{short_p[pn]}\n({short_ax})")
            idx_c += 1
        idx_c += 0.4
    axC.axhline(50, color="#9CA3AF", ls=":", lw=1.0)
    axC.set_xticks(positions)
    axC.set_xticklabels(tick_lbls, fontsize=7.1)
    axC.set_ylim(0, 105)
    axC.set_ylabel("APP4 displacement percentile (%)")
    axC.set_title("Multi-seed & 9-donor LODO stability (scTenifoldKnk)")

    # Panel D: Component-Level APP4 (HLA-A, B2M, TAP1, PSMB8) Comparison across Models
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    comp_perts = ["del_HDAC2", "del_HDAC1_HDAC2_HDAC3", "del_JAK1", "del_STAT1", "del_ESR1"]
    app_genes = ["HLA-A", "B2M", "TAP1", "PSMB8"]
    mat_vals = []
    mat_lbls = []
    for pn in comp_perts:
        mat_vals.append([st_sum[pn]["per_gene_app4_pct"][g] * 100 for g in app_genes])
        mat_lbls.append(f"scTenifold {PERT_LABELS[pn]}")
        mat_vals.append([gf_sum[pn]["per_gene_app4_pct"][g] * 100 for g in app_genes])
        mat_lbls.append(f"Geneformer {PERT_LABELS[pn]}")
    mat_arr = np.array(mat_vals)
    im = axD.imshow(mat_arr, cmap="RdYlBu_r", vmin=0, vmax=100, aspect="auto")
    for r in range(mat_arr.shape[0]):
        for c in range(mat_arr.shape[1]):
            v = mat_arr[r, c]
            axD.text(c, r, f"{v:.1f}%", ha="center", va="center", fontsize=6.9,
                     color="white" if (v > 75 or v < 20) else "#111827")
    axD.set_xticks(np.arange(len(app_genes)))
    axD.set_xticklabels(app_genes)
    axD.set_yticks(np.arange(len(mat_lbls)))
    axD.set_yticklabels(mat_lbls, fontsize=7.0)
    axD.set_title("Component-level APP4 percentiles across models")
    cb = plt.colorbar(im, ax=axD, fraction=0.04, pad=0.03)
    cb.set_label("Displacement percentile (%)")

    save_fig(fig, "Fig3_scTenifoldKnk_Benchmark")


# =============================================================================
# FIGURE 4: Opposing Inductive Biases & Trivial Non-Model Baselines
# =============================================================================
def build_fig4():
    diag_df = pd.read_csv(os.path.join(ST5, "cross_method_common450_and_1000.csv")).set_index("pert")
    base_df = pd.read_csv(os.path.join(ST5, "simple_baselines_comparison.csv"))
    bias_df = pd.read_csv(os.path.join(ST5, "del_HDAC2_bias_table.csv")).set_index("gene")
    ci_df = pd.read_csv(os.path.join(ST5, "uncertainty_meta_and_ci.csv"))

    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.33)

    # Panel A: Raw Anti-Correlation vs 3-Covariate Residualized Concordance
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    ya = np.arange(len(PERT_ORDER_10))[::-1]
    raw4 = diag_df.loc[PERT_ORDER_10, "rho_cross_raw_core450"].values
    res4 = diag_df.loc[PERT_ORDER_10, "rho_cross_resid_3cov_core450"].values
    res1 = diag_df.loc[PERT_ORDER_10, "rho_cross_resid_3cov_1000"].values

    ci_sub = ci_df[ci_df["category"] == "Cross_Method_Common450_Bootstrap"].set_index("comparison")
    raw_lo, raw_hi = [], []
    for p in PERT_ORDER_10:
        row = ci_sub.loc[f"{p} Geneformer vs scTenifoldKnk-450 (raw)"]
        raw_lo.append(raw4[PERT_ORDER_10.index(p)] - row["ci_95_low"])
        raw_hi.append(row["ci_95_high"] - raw4[PERT_ORDER_10.index(p)])

    axA.axvline(0, color="#111827", ls="--", lw=1.0)
    axA.errorbar(raw4, ya, xerr=[raw_lo, raw_hi], fmt="o", color=C_RED, ms=5.5, capsize=2.5,
                 label="Common-450 raw Spearman rho (95% CI)")
    axA.scatter(res4, ya, color=C_TEAL, marker="D", s=46, zorder=4, label="Common-450 3-cov residualized rho")
    axA.scatter(res1, ya, color=C_NAVY, marker="^", s=38, alpha=0.85, zorder=3, label="1,000-cell 3-cov residualized rho")
    for i in range(len(PERT_ORDER_10)):
        axA.plot([raw4[i], res4[i]], [ya[i], ya[i]], color=C_SLATE, lw=0.9, alpha=0.55)
    axA.set_yticks(ya)
    axA.set_yticklabels([PERT_LABELS[p] for p in PERT_ORDER_10])
    axA.set_xlim(-0.82, 0.45)
    axA.set_ylim(-2.15, len(PERT_ORDER_10) - 0.35)
    axA.set_xlabel("Cross-model Spearman rho (Geneformer vs scTenifoldKnk)")
    axA.set_title("Common-input anti-correlation attenuates upon residualization")
    axA.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1",
               loc="lower left", bbox_to_anchor=(0.01, 0.015), fontsize=6.7)

    # Panel B: Gene-level Inductive Bias Scatter for del_HDAC2 (Common 450 Pool)
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    app4 = ["HLA-A", "B2M", "TAP1", "PSMB8"]
    hk4 = ["ACTB", "GAPDH", "RPLP0", "HPRT1"]
    x_expr = np.log10(bias_df["mean_expr_core450"] + 1e-4)
    y_gf = np.log10(bias_df["gf_shift"] + 1e-8)
    y_st = np.log10(bias_df["st450_disp"] + 1e-9)
    x_deg = np.log10(bias_df["grn_abs_deg_core450"] + 1e-4)

    # Normalize each covariate and displacement metric to rank percentiles (0-100%)
    gf_pct = bias_df["gf_shift"].rank(pct=True) * 100
    st_pct = bias_df["st450_disp"].rank(pct=True) * 100
    expr_pct = bias_df["mean_expr_core450"].rank(pct=True) * 100
    deg_pct = bias_df["grn_abs_deg_core450"].rank(pct=True) * 100

    axB.scatter(expr_pct, gf_pct, s=8, alpha=0.22, color=C_RED, label="Geneformer vs Expr rank")
    axB.scatter(deg_pct, st_pct, s=8, alpha=0.22, color=C_NAVY, label="scTenifold-450 vs GRN degree rank")
    r_ge = stats.spearmanr(bias_df["mean_expr_core450"], bias_df["gf_shift"]).statistic
    r_sd = stats.spearmanr(bias_df["grn_abs_deg_core450"], bias_df["st450_disp"]).statistic
    for g in app4:
        if g in bias_df.index:
            axB.scatter(expr_pct.loc[g], gf_pct.loc[g], s=48, color=C_RED, edgecolors="white", lw=0.7, zorder=5)
            axB.scatter(deg_pct.loc[g], st_pct.loc[g], s=48, color=C_NAVY, edgecolors="white", lw=0.7, zorder=5)
            axB.text(deg_pct.loc[g] + 1.5, st_pct.loc[g], g, fontsize=6.7, color=C_NAVY, fontweight="bold")
    for g in hk4:
        if g in bias_df.index:
            axB.scatter(expr_pct.loc[g], gf_pct.loc[g], s=36, marker="^", color=C_GOLD, edgecolors="#111827", lw=0.5, zorder=5)
    axB.set_xlim(0, 106)
    axB.set_ylim(0, 106)
    axB.set_xlabel("Structural covariate percentile (Core450 mean expr / GRN |out-deg|)")
    axB.set_ylabel("Virtual KO displacement percentile (%)")
    axB.set_title("Opposing structural biases on del_HDAC2 (Common 450 Pool)")
    axB.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", loc="center left", fontsize=6.9)
    axB.text(0.03, 0.96, f"GF vs Expr rho={r_ge:.3f}\nST vs Out-Deg rho={r_sd:.3f}",
             transform=axB.transAxes, va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1"))

    # Panel C: Trivial Non-Model Baselines on Common 450-Cell Pool
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    bl_order = ["neg_mean_expr", "neg_det_rate", "grn_out_deg", "abs_coexpression"]
    bl_names = ["-Mean expr", "-Detection rate", "GRN |out-degree|", "|Co-expression|"]
    piv_gf = base_df.pivot(index="pert", columns="baseline", values="rho_vs_Geneformer").loc[PERT_ORDER_10, bl_order]
    piv_st = base_df.pivot(index="pert", columns="baseline", values="rho_vs_scTenifold450").loc[PERT_ORDER_10, bl_order]

    xb = np.arange(len(bl_order))
    gf_means = piv_gf.mean(axis=0).values
    gf_stds = piv_gf.std(axis=0).values
    st_means = piv_st.mean(axis=0).values
    st_stds = piv_st.std(axis=0).values

    axC.bar(xb - 0.18, gf_means, 0.34, yerr=gf_stds, capsize=3, color=C_RED, alpha=0.85, label="vs Geneformer-V2")
    axC.bar(xb + 0.18, st_means, 0.34, yerr=st_stds, capsize=3, color=C_NAVY, alpha=0.85, label="vs scTenifoldKnk-450")
    axC.axhline(0, color="#111827", lw=0.8)
    for i in range(len(bl_order)):
        yg = gf_means[i] + gf_stds[i] + 0.04 if gf_means[i] >= 0 else gf_means[i] - gf_stds[i] - 0.10
        ys = st_means[i] + st_stds[i] + 0.04 if st_means[i] >= 0 else st_means[i] - st_stds[i] - 0.10
        axC.text(xb[i] - 0.18, yg, f"{gf_means[i]:.2f}", ha="center", fontsize=6.9)
        axC.text(xb[i] + 0.18, ys, f"{st_means[i]:.2f}", ha="center", fontsize=6.9)
    axC.set_xticks(xb)
    axC.set_xticklabels(bl_names)
    axC.set_ylim(-0.98, 1.05)
    axC.set_ylabel("Mean Spearman rho across 10 KOs (+/- SD)")
    axC.set_title("Model displacements vs trivial non-model baselines")
    axC.legend(frameon=False, loc="upper left", fontsize=7.2)

    # Panel D: APP4 Percentiles Before vs After 3-Covariate Residualization vs 25 Matched Nulls
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    gf_sum = json.load(open(os.path.join(ST2, "gf_perturbation_summary.json")))
    st450_sum = json.load(open(os.path.join(ST3, "st_core450_summary.json")))
    res_null = pd.read_csv(os.path.join(ST5, "gf_residualized_null_calibration.csv")).set_index("perturbation")

    gf_raw_p = [res_null.loc[p, "cal_raw_APP4_pct"] for p in PERT_ORDER_10]
    gf_res_p = [res_null.loc[p, "cal_resid3_APP4_pct"] for p in PERT_ORDER_10]
    n_mu = [res_null.loc[p, "null_resid3_APP4_mean"] for p in PERT_ORDER_10]
    n_lo = [res_null.loc[p, "null_resid3_APP4_mean"] - res_null.loc[p, "null_resid3_APP4_p05"] for p in PERT_ORDER_10]
    n_hi = [res_null.loc[p, "null_resid3_APP4_p95"] - res_null.loc[p, "null_resid3_APP4_mean"] for p in PERT_ORDER_10]
    st_raw_p = [st450_sum[p]["app4_mean_pct_d2"] * 100 for p in PERT_ORDER_10]
    st_res_p = diag_df.loc[PERT_ORDER_10, "APP4_st450_resid_3cov_pct"].values * 100

    yd = np.arange(len(PERT_ORDER_10))[::-1]
    axD.axvline(50, color="#9CA3AF", ls=":", lw=1.0)
    axD.errorbar(n_mu, yd + 0.16, xerr=[n_lo, n_hi], fmt="x", color=C_SLATE, ms=4.5, elinewidth=1.8,
                 capsize=2.5, alpha=0.65, zorder=3, label="25 resid nulls (mean, 5th-95th)")
    axD.scatter(gf_raw_p, yd + 0.16, color=C_RED, marker="o", s=30, zorder=4, label="Geneformer raw APP4% (cal)")
    axD.scatter(gf_res_p, yd + 0.16, color=C_ORANGE, marker="D", s=32, zorder=5, label="Geneformer 3-cov resid% (cal)")
    axD.scatter(st_raw_p, yd - 0.16, color=C_NAVY, marker="s", s=28, zorder=4, label="scTenifold-450 raw APP4%")
    axD.scatter(st_res_p, yd - 0.16, color=C_TEAL, marker="^", s=34, zorder=5, label="scTenifold-450 3-cov resid%")
    for i, p in enumerate(PERT_ORDER_10):
        axD.plot([gf_raw_p[i], gf_res_p[i]], [yd[i] + 0.16, yd[i] + 0.16], color=C_RED, alpha=0.45, lw=1.0)
        axD.plot([st_raw_p[i], st_res_p[i]], [yd[i] - 0.16, yd[i] - 0.16], color=C_NAVY, alpha=0.45, lw=1.0)
        k_r = int(res_null.loc[p, "exceed_resid3_APP4"])
        p_r = float(res_null.loc[p, "p_resid3_APP4"])
        xmax_i = max(gf_res_p[i], n_mu[i] + n_hi[i], st_res_p[i], st_raw_p[i])
        axD.text(xmax_i + 1.4, yd[i] + 0.12, f"k={k_r}/25 (P={p_r:.2f})", va="center", fontsize=6.0, color=C_SLATE)
    axD.set_yticks(yd)
    axD.set_yticklabels([PERT_LABELS[p] for p in PERT_ORDER_10])
    axD.set_xlim(15, 119)
    axD.set_ylim(-2.55, len(PERT_ORDER_10) - 0.30)
    axD.set_xlabel("APP4 percentile (%)")
    axD.set_title("Residualized APP4 vs 25 matched nulls (Calibrated n=36)")
    axD.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1",
               loc="lower center", bbox_to_anchor=(0.50, 0.015), ncol=2, columnspacing=0.9, fontsize=5.8)

    save_fig(fig, "Fig4_Opposing_Inductive_Biases")


# =============================================================================
# FIGURE 5: Empirical LINCS L1000 CRISPR & Compound Ground Truth
# =============================================================================
def build_fig5():
    xpr = pd.read_csv(os.path.join(ST4, "mcf7_crispr_53_app.csv"))
    ctl = pd.read_csv(os.path.join(ST4, "mcf7_crispr_controls_app.csv"))
    cp_24h = pd.read_csv(os.path.join(ST4, "mcf7_compounds_24h_app.csv"))
    kin = pd.read_csv(os.path.join(ST4, "mcf7_hdaci_dose_matched_kinetics.csv"))
    clines = pd.read_csv(os.path.join(ST4, "breast_celllines_hdaci_jaki_app.csv"))
    l4_sum = json.load(open(os.path.join(ST4, "cross_modal_benchmark_summary.json")))

    fig = plt.figure(figsize=(13.5, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.33)

    # Panel A: MCF-7 CRISPR Component-Level Decomposition (Landmark vs Inferred)
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    comps = ["APP4", "PSMB8", "HLA-A", "B2M", "TAP1"]
    comp_lbls = ["APP4\nmean", "PSMB8\n[LM]", "HLA-A\n[INF]", "B2M\n[INF]", "TAP1\n[INF]"]
    xc = np.arange(len(comps))

    h_rows = xpr[xpr["pert_iname"].isin(["HDAC1", "HDAC2", "HDAC3"])].set_index("pert_iname")
    other50 = xpr[~xpr["pert_iname"].isin(["HDAC1", "HDAC2", "HDAC3"])]
    ctl_vec = ctl[ctl["pert_type"] == "ctl_vector"]

    axA.axhline(0, color="#111827", lw=0.8)
    axA.bar(xc - 0.16, [h_rows[c].mean() for c in comps], 0.30, color=C_RED, alpha=0.88, label="HDAC1/2/3 KO mean (n=3)")
    axA.bar(xc + 0.16, [other50[c].mean() for c in comps], 0.30, color=C_LIGHT, edgecolor=C_SLATE, label="Other 50 KOs mean")
    axA.scatter(xc + 0.16, [ctl_vec[c].mean() for c in comps], color=C_SLATE, marker="_", s=95, lw=2.2, zorder=5,
                label=f"Vector ctl (n={len(ctl_vec)})")
    for tg, mk, col in [("HDAC1", "o", C_NAVY), ("HDAC2", "D", C_GOLD), ("HDAC3", "^", C_TEAL)]:
        axA.scatter(xc - 0.16, [h_rows.loc[tg, c] for c in comps], color=col, marker=mk, s=30, zorder=6, label=tg)
    axA.set_xticks(xc)
    axA.set_xticklabels(comp_lbls)
    axA.set_ylabel("MCF-7 CRISPR MODZ score")
    axA.set_title("Single HDAC KOs vs 50 KOs & vector controls")
    axA.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.7)
    p_app4 = l4_sum["mcf7_crispr_stats"]["APP4"]["p_two_sided_vs_other50"]
    psmb8_share = l4_sum["mcf7_crispr_stats"]["PSMB8"]["share_of_app4_diff_vs_other50_pct"]
    axA.text(0.03, 0.05,
             f"APP4 two-sided vs 50 KOs: P={p_app4:.4f}\n"
             f"PSMB8 [LM] arithmetic share={psmb8_share:.1f}%\n"
             f"Target KO z: HDAC2=-5.00 [LM], HDAC1=-0.41, HDAC3=-0.36",
             transform=axA.transAxes, fontsize=6.7, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#FDBA74"))

    # Panel B: Complete 24 h Compound Waterfall (n=1,732) vs All-Timepoint
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    cp_s = cp_24h.sort_values("APP4", ascending=False).reset_index(drop=True)
    ranks = np.arange(1, len(cp_s) + 1)
    axB.plot(ranks, cp_s["APP4"], color=C_SLATE, lw=1.2, alpha=0.8)
    axB.axhline(0, color="#111827", ls=":", lw=0.9)
    hd_sub = cp_s[cp_s["drug_class"] == "HDACi"]
    jk_sub = cp_s[cp_s["drug_class"] == "JAKi"]
    axB.scatter(hd_sub["rank_APP4_24h"], hd_sub["APP4"], color=C_RED, s=42, zorder=5,
                label=f"HDACi (n={len(hd_sub)}, 24 h P={l4_sum['mcf7_24h_matched']['p_two_sided_24h']:.2e})")
    axB.scatter(jk_sub["rank_APP4_24h"], jk_sub["APP4"], color=C_NAVY, marker="s", s=34, zorder=4, label=f"JAKi (n={len(jk_sub)})")

    # Annotate top cytotoxic stress + key HDACi cleanly staggered
    top2 = cp_s.head(2).iloc[::-1]  # #2 then #1
    top_offsets = {1: (45, 0.08), 2: (95, -0.22), 5: (45, 0.04), 13: (45, 0.08), 16: (45, -0.10), 45: (45, -0.05)}
    for _, row in pd.concat([cp_s.head(2), hd_sub.head(4)]).iterrows():
        rk = int(row["rank_APP4_24h"])
        dx, dy = top_offsets.get(rk, (35, 0.0))
        axB.text(rk + dx, row["APP4"] + dy, f"{row['pert_iname']} (#{rk})",
                 fontsize=6.5, va="center", color=C_RED if row["drug_class"] == "HDACi" else "#374151")
    axB.set_xlim(-40, len(cp_s) + 50)
    axB.set_ylim(-0.75, 3.05)
    axB.set_xlabel("24 h compound rank across complete MCF-7 screen (n=1,732)")
    axB.set_ylabel("MCF-7 24 h APP4 MODZ score")
    axB.set_title("24 h MCF-7 screen: HDACi class enrichment vs stress top hits")
    axB.legend(frameon=False, loc="upper right", fontsize=6.9)

    # Panel C: Within-Compound Dose- & Timepoint-Matched 6 h vs 24 h Kinetics
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    k_drugs = ["belinostat", "vorinostat", "entinostat", "tacedinaline", "dacinostat", "JNJ-26481585", "trichostatin-a"]
    y_k = np.arange(len(k_drugs))[::-1]
    axC.axvline(0, color="#111827", lw=0.8)
    for i, dg in enumerate(k_drugs):
        sub_d = kin[kin["pert_iname"] == dg]
        d6 = sub_d[sub_d["pert_itime"] == "6 h"]
        d24 = sub_d[sub_d["pert_itime"] == "24 h"]
        if len(d24) > 0:
            axC.scatter(d24["APP4_mean"], np.full(len(d24), y_k[i] + 0.14), color=C_RED, s=28, alpha=0.85,
                        label="24 h doses" if i == 0 else "")
            axC.plot([d24["APP4_mean"].min(), d24["APP4_mean"].max()], [y_k[i] + 0.14, y_k[i] + 0.14], color=C_RED, lw=1.0, alpha=0.5)
        if len(d6) > 0:
            axC.scatter(d6["APP4_mean"], np.full(len(d6), y_k[i] - 0.14), color=C_NAVY, marker="s", s=28, alpha=0.85,
                        label="6 h doses" if i == 0 else "")
            if len(d6) > 1:
                axC.plot([d6["APP4_mean"].min(), d6["APP4_mean"].max()], [y_k[i] - 0.14, y_k[i] - 0.14], color=C_NAVY, lw=1.0, alpha=0.5)
    axC.set_yticks(y_k)
    axC.set_yticklabels(k_drugs)
    axC.set_xlabel("Dose-specific APP4 MODZ score")
    axC.set_title("Within-compound 6 h vs 24 h dose profiles in MCF-7")
    axC.legend(frameon=False, loc="lower right", fontsize=7.2)

    # Panel D: Cross-Cell-Line LINCS Coverage Heatmap (Showing Sparse NAs)
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    piv_cl = clines.pivot(index="pert_iname", columns="cell_id", values="APP4")
    col_order = [c for c in ["MCF7", "T47D", "BT474", "SKBR3", "BT20", "HS578T", "MDAMB231", "MCF10A", "HME1"] if c in piv_cl.columns]
    row_order = [r for r in ["dacinostat", "JNJ-26481585", "belinostat", "vorinostat", "trichostatin-a", "entinostat", "romidepsin", "azacitidine", "ruxolitinib"] if r in piv_cl.index]
    piv_cl = piv_cl.loc[row_order, col_order]
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#E5E7EB")
    im = axD.imshow(np.ma.masked_invalid(piv_cl.values), cmap=cmap, vmin=-2.0, vmax=2.5, aspect="auto")
    for r in range(piv_cl.shape[0]):
        for c in range(piv_cl.shape[1]):
            v = piv_cl.iloc[r, c]
            if np.isnan(v):
                axD.text(c, r, "NA", ha="center", va="center", fontsize=6.3, color="#6B7280")
            else:
                axD.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                         color="white" if abs(v) > 1.3 else "#111827")
    axD.set_xticks(np.arange(len(col_order)))
    axD.set_xticklabels(col_order, rotation=28, ha="right", fontsize=7.1)
    axD.set_yticks(np.arange(len(row_order)))
    axD.set_yticklabels(row_order, fontsize=7.1)
    axD.set_title("Sparse breast cell-line APP4 coverage (NA shaded gray)")
    cb = plt.colorbar(im, ax=axD, fraction=0.04, pad=0.03)
    cb.set_label("APP4 MODZ score")

    save_fig(fig, "Fig5_LINCS_Empirical_GroundTruth")


# =============================================================================
# FIGURE 6: Fair Same-Outcome Alignment & Cross-Stage Uncertainty Synthesis
# =============================================================================
def build_fig6():
    align_df = pd.read_csv(os.path.join(ST5, "same_outcome_crispr_alignment.csv"))
    ci_df = pd.read_csv(os.path.join(ST5, "uncertainty_meta_and_ci.csv"))

    fig = plt.figure(figsize=(14.8, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.55)

    # Panel A: Fair Same-Outcome |z| vs |z| Alignment (All Shared 1,550 vs Direct Landmarks 208-209 + Cross-KO Empirical Null)
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    sh_u = align_df[align_df["universe"] == "shared_universe"].copy()
    sh_lm = align_df[align_df["universe"] == "shared_landmarks"].copy()
    m_order = [
        "Geneformer-V2 (raw)", "Geneformer-V2 (3-cov resid)",
        "scTenifoldKnk-450 (raw)", "scTenifoldKnk-450 (3-cov resid)",
        "scTenifoldKnk-1000 (raw)", "scTenifoldKnk-1000 (3-cov resid)",
        "Baseline: -mean_expr", "Baseline: grn_out_deg", "Baseline: |co-expression|",
        "Empirical Ruxolitinib (|z|)", "Empirical Romidepsin (|z|)",
        "Paired-sgRNA cross-subline rep (|z|)",
    ]
    m_labels = [
        "Geneformer-V2 (raw)", "Geneformer-V2 (3-cov resid)",
        "scTenifoldKnk-450 (raw)", "scTenifoldKnk-450 (3-cov resid)",
        "scTenifoldKnk-1000 (raw)", "scTenifoldKnk-1000 (3-cov resid)",
        "Baseline: -mean_expr", "Baseline: grn_out_deg", "Baseline: |co-expression|",
        "Empirical Ruxolitinib (|z|)", "Empirical Romidepsin (|z|)",
        "Cross-subline rep: .101 vs .311 |z|",
    ]
    piv_u = sh_u.pivot(index="method", columns="crispr_target", values="spearman_rho").loc[m_order, ["HDAC1", "HDAC2", "HDAC3"]]
    piv_lm = sh_lm.pivot(index="method", columns="crispr_target", values="spearman_rho").loc[m_order, ["HDAC1", "HDAC2", "HDAC3"]]
    mean_u = piv_u.mean(axis=1)
    mean_lm = piv_lm.mean(axis=1)
    null_meds = sh_lm[sh_lm["method"] == "Cross-KO null median (104 pairs, |z|)"].set_index("crispr_target")["spearman_rho"]
    med_h1 = float(null_meds["HDAC1"])
    med_h3 = float(null_meds["HDAC3"])
    ya = np.arange(len(m_order))[::-1]
    row_cols = [
        C_RED if "Geneformer" in m else (
            C_NAVY if "scTenifold" in m else (
                C_GOLD if "Baseline" in m else (
                    "#059669" if "Paired-sgRNA" in m else C_TEAL
                )
            )
        )
        for m in m_order
    ]
    axA.axvline(0, color="#111827", ls="--", lw=1.0)
    axA.axvspan(float(null_meds.min()), float(null_meds.max()), color="#94A3B8", alpha=0.18, zorder=1,
                label=f"Cross-KO LM null medians ({null_meds.min():.3f}–{null_meds.max():.3f})")
    axA.axvline(med_h1, color="#111827", ls=":", lw=1.2, zorder=2,
                label=f"Null med HDAC1/2 ({med_h1:.3f})")
    axA.axvline(med_h3, color=C_PURPLE, ls=":", lw=1.2, zorder=2,
                label=f"Null med HDAC3 ({med_h3:.3f})")
    axA.barh(ya + 0.16, mean_u.values, 0.30, color=row_cols, alpha=0.34, edgecolor=row_cols, lw=0.7,
             label="All shared (n=1,550; 87% BING)")
    axA.barh(ya - 0.16, mean_lm.values, 0.30, color=row_cols, alpha=0.88,
             label="Direct landmarks (n=208-209 LM)")
    for m_tg, mk, col in [("HDAC1", "o", "#111827"), ("HDAC2", "D", C_ORANGE), ("HDAC3", "^", C_PURPLE)]:
        axA.scatter(piv_lm[m_tg].values, ya - 0.16, color=col, marker=mk, s=21, zorder=5, label=f"LM vs {m_tg} |z|")
    axA.set_yticks(ya)
    axA.set_yticklabels(m_labels, fontsize=6.8)
    axA.set_xlim(-0.16, 0.46)
    axA.set_xlabel("Spearman rho vs empirical CRISPR |z|")
    axA.set_title("Same-outcome |z| alignment & cross-KO landmark null")
    axA.legend(frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1",
               loc="upper right", fontsize=5.8)

    # Panel B: Full 12,328-gene L1000 Empirical Drug |z| vs Signed z Concordance
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B", x=-0.18, y=1.08)
    lfull = align_df[align_df["universe"] == "L1000_full"].copy()
    drugs = ["romidepsin", "dacinostat", "JNJ-26481585", "ruxolitinib"]
    xb = np.arange(len(drugs))
    abs_means = [lfull[(lfull["method"] == f"Empirical {d} (|z|)")]["spearman_rho"].mean() for d in drugs]
    sig_means = [lfull[(lfull["method"] == f"Empirical {d} (signed z)")]["spearman_rho"].mean() for d in drugs]
    axB.bar(xb - 0.18, abs_means, 0.34, color=C_NAVY, alpha=0.88, label="Unsigned |z| vs CRISPR |z|")
    axB.bar(xb + 0.18, sig_means, 0.34, color=C_TEAL, alpha=0.88, label="Signed z vs CRISPR signed z")
    axB.axhline(0, color="#111827", lw=0.8)
    for i in range(len(drugs)):
        axB.text(xb[i] - 0.18, abs_means[i] + 0.008, f"{abs_means[i]:.3f}", ha="center", fontsize=7.0)
        axB.text(xb[i] + 0.18, sig_means[i] + (0.008 if sig_means[i] >= 0 else -0.020), f"{sig_means[i]:.3f}", ha="center", fontsize=7.0)
    axB.set_xticks(xb)
    axB.set_xticklabels(drugs)
    axB.set_ylim(-0.08, 0.25)
    axB.set_ylabel("Mean Spearman rho across CRISPR HDAC1/2/3 (12,328 genes)")
    axB.set_title("Separating unsigned |z| vs signed z empirical alignment")
    axB.legend(frameon=False, loc="upper right", fontsize=7.2)

    # Panel C: Cross-Stage Bootstrap 95% CIs (LINCS & Inductive Bias)
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    sel_ci = ci_df[ci_df["category"].isin(["LINCS_Bootstrap", "Inductive_Bias_Common450_Bootstrap"])].copy()
    yc = np.arange(len(sel_ci))[::-1]
    axC.axvline(0, color="#111827", ls="--", lw=1.0)
    for i, (_, r) in enumerate(sel_ci.iterrows()):
        col = C_TEAL if r["category"] == "LINCS_Bootstrap" else C_RED
        axC.errorbar(r["estimate"], yc[i],
                     xerr=[[r["estimate"] - r["ci_95_low"]], [r["ci_95_high"] - r["estimate"]]],
                     fmt="o", color=col, ms=5, capsize=3, lw=1.4)
        axC.text(1.06, yc[i], f"{r['estimate']:.2f} [{r['ci_95_low']:.2f}, {r['ci_95_high']:.2f}]",
                 transform=axC.get_yaxis_transform(), va="center", fontsize=6.8, color=col)
    axC.set_yticks(yc)
    axC.set_yticklabels(sel_ci["comparison"].tolist(), fontsize=7.1)
    axC.set_xlim(-0.88, 1.15)
    axC.set_xlabel("Point estimate with 95% bootstrap CI (B=1,000)")
    axC.set_title("LINCS & Common-450 bias bootstrap confidence intervals")

    # Panel D: Cross-Stage Evidence Architecture & Scope Boundary Summary
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D", x=-0.04, y=1.08)
    axD.axis("off")
    axD.set_xlim(0, 1)
    axD.set_ylim(0, 1)
    axD.set_title("Multi-layer evidence matrix & explicit scope boundaries", loc="left")
    rows_txt = [
        ["Analytical\nLayer", "Observed\nEndpoint", "Comparator &\nCalibration", "Validated Conclusion\n(Transcriptional Scope)"],
        ["Stage 1:\nWu/Pal/TCGA", "scRNA APP4;\nTCGA 450K beta;\nbulk RNA-seq", "Paired LMM &\nindep. donors;\nPTPRC+CD8 adj.", "ER+ < Normal & TNBC;\npromoter hypermeth.\n(B2M/PSMB8/NLRC5)"],
        ["Stage 2:\nGeneformer-V2", "Layer-11 shift &\nNormal centroid\ndelta-cos", "25 matched nulls\n(n_cal=36/45,\nHK4, TVD)", "Rank-value bias;\nnull-calibrated HDAC\nAPP4 negative"],
        ["Stage 3:\nscTenifoldKnk", "Laplacian |W|\ndisp. (d=2/30)", "100 deg. nulls,\nq=0.95/W+1 spec,\n9-donor LODO", "Out-degree hub bias;\nraw anti-corr. fails\n3-cov residualization"],
        ["Stage 4:\nLINCS L1000", "MCF-7 Level-5\nMODZ (LM & BING\ntranscripts)", "50 KOs + 38 ctl;\n1,732 24h drugs;\n6h vs 24h doses", "24h HDACi class APP4\nlift; single HDAC1-3\nKOs ns (P=0.125)"],
    ]
    tbl = axD.table(cellText=rows_txt, cellLoc="left", loc="center",
                    bbox=[0.0, 0.02, 1.0, 0.92], colWidths=[0.18, 0.24, 0.25, 0.33])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.6)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.7)
        cell.PAD = 0.04
        if r == 0:
            cell.set_facecolor(C_NAVY)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "white")

    save_fig(fig, "Fig6_SameOutcome_Alignment_and_Uncertainty")


# =============================================================================
# SUPPLEMENTARY EXCEL WORKBOOK (14 Complete Styled Sheets)
# =============================================================================
def style_workbook(wb):
    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    alt_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=9.5, color="111827")

    for name in wb.sheetnames:
        ws = wb[name]
        ws.freeze_panes = "A2"
        max_r = ws.max_row
        max_c = ws.max_column
        for c in range(1, max_c + 1):
            cell = ws.cell(row=1, column=c)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for r in range(2, min(max_r + 1, 2000)):
            fill = alt_fill if r % 2 == 0 else PatternFill(fill_type=None)
            for c in range(1, max_c + 1):
                cell = ws.cell(row=r, column=c)
                cell.font = body_font
                if fill.fill_type:
                    cell.fill = fill
        # Auto column widths cleanly capped
        for c in range(1, max_c + 1):
            col_ltr = get_column_letter(c)
            max_len = len(str(ws.cell(row=1, column=c).value or ""))
            for r in range(2, min(max_r + 1, 80)):
                v = ws.cell(row=r, column=c).value
                if v is not None:
                    max_len = max(max_len, len(str(v)[:45]))
            ws.column_dimensions[col_ltr].width = min(max(max_len + 3, 10), 42)


def build_supplementary_excel():
    out_xlsx = os.path.join(SUPP_DIR, "Supplementary_Tables.xlsx")

    # Gather Stage 1-5 files
    wu_st = json.load(open(os.path.join(ST1, "wu_epithelial_stats.json")))
    wu_gate = json.load(open(os.path.join(ST1, "wu_marker_gate_validation.json")))
    pal_lib = pd.read_csv(os.path.join(ST1, "pal_library_manifest.csv"))
    pal_don = pd.read_csv(os.path.join(ST1, "pal_donor_pseudobulk.csv"))
    meth_full = pd.read_csv(os.path.join(ST1, "tcga_app_methylation_full.csv"))
    probe_map = pd.read_csv(os.path.join(ST1, "tcga_450k_probe_manifest.csv"))

    gf_sum = json.load(open(os.path.join(ST2, "gf_perturbation_summary.json")))
    gf_null = pd.read_csv(os.path.join(ST2, "gf_null_summary.csv"))
    gf_don = pd.read_csv(os.path.join(ST2, "gf_donor_stability.csv"))

    st_sum = json.load(open(os.path.join(ST3, "st_perturbation_summary.json")))
    ref_df = pd.read_csv(os.path.join(ST3, "st_reference_spec_comparison.csv"))
    stab_df = pd.read_csv(os.path.join(ST3, "st_stability_seeds_and_lodo.csv"))

    xpr_53 = pd.read_csv(os.path.join(ST4, "mcf7_crispr_53_app.csv"))
    xpr_ctl = pd.read_csv(os.path.join(ST4, "mcf7_crispr_controls_app.csv"))
    cp_all = pd.read_csv(os.path.join(ST4, "mcf7_compounds_1760_app.csv"))
    cp_24h = pd.read_csv(os.path.join(ST4, "mcf7_compounds_24h_app.csv"))
    kin_df = pd.read_csv(os.path.join(ST4, "mcf7_hdaci_dose_matched_kinetics.csv"))
    cline_df = pd.read_csv(os.path.join(ST4, "breast_celllines_hdaci_jaki_app.csv"))

    diag_df = pd.read_csv(os.path.join(ST5, "cross_method_common450_and_1000.csv"))
    comp_df = pd.read_csv(os.path.join(ST5, "residualized_component_breakdown.csv"))
    gf_res_cal = pd.read_csv(os.path.join(ST5, "gf_residualized_null_calibration.csv"))
    gf_res_comp = pd.read_csv(os.path.join(ST5, "gf_residualized_null_component_breakdown.csv"))
    gf_res_runs = pd.read_csv(os.path.join(ST5, "gf_residualized_null_runs_275.csv"))
    gf_sec_sens = pd.read_csv(os.path.join(ST5, "gf_residualized_secpool_sensitivity.csv"))
    base_df = pd.read_csv(os.path.join(ST5, "simple_baselines_comparison.csv"))
    align_df = pd.read_csv(os.path.join(ST5, "same_outcome_crispr_alignment.csv"))
    ci_df = pd.read_csv(os.path.join(ST5, "uncertainty_meta_and_ci.csv"))

    # S0: Panel-to-Script-to-Source-Data Map + Runtime Provenance
    s0_rows = [
        {"Panel_or_Table": "Fig 1A", "Stage": "Workflow", "Script": "06_make_figures_and_tables.py",
         "Source_File": "Unified 4-stage computational architecture (Scripts 01-06 + 02b)", "Notes": f"Python {sys.version.split()[0]}; {platform.platform()}"},
        {"Panel_or_Table": "Fig 1B", "Stage": "Stage 1", "Script": "01_epithelial_app_multiomics.py",
         "Source_File": "results/stage1/wu_marker_gate_validation.json", "Notes": "Primary & stringent luminal gate precision on N=100,064 cells"},
        {"Panel_or_Table": "Fig 1C, S1, S2", "Stage": "Stage 1", "Script": "01_epithelial_app_multiomics.py",
         "Source_File": "results/stage1/{wu_epithelial_pseudobulk.csv, pal_donor_pseudobulk.csv, pal_library_manifest.csv}", "Notes": "Pairing-aware LMM, non-overlapping donors, -B1 exclusion"},
        {"Panel_or_Table": "Fig 1D, S3a, S3b", "Stage": "Stage 1", "Script": "01_epithelial_app_multiomics.py",
         "Source_File": "results/stage1/{tcga_app_methylation_full.csv, tcga_450k_probe_manifest.csv}", "Notes": "GRCh37 TSS [-1500, +500] bp vs all gene-annotated; PTPRC+CD8 adj."},
        {"Panel_or_Table": "Fig 1E-F", "Stage": "Stage 1 & 5", "Script": "01_...py & 05_diagnostics_and_consistency.py",
         "Source_File": "results/stage1/tcga_scanb_app_stats.json; stage5_diagnostics/uncertainty_meta_summary.json", "Notes": "TCGA adj. OLS vs SCAN-B unadj.; DerSimonian-Laird RE meta"},
        {"Panel_or_Table": "Fig 2A-D, S4, S5", "Stage": "Stage 2", "Script": "02_geneformer_epithelial_perturb.py & 02b_export_null_gene_vectors.py",
         "Source_File": "results/stage2_geneformer/{gf_perturbation_summary.json, gf_null_summary.csv, gf_donor_stability.csv, null_gene_vectors/, manifests/stage2_published_cell_manifest.csv}", "Notes": "Geneformer-V2-104M, layer -2, n_cal=36/45, 25 target-matched nulls/KO + full null gene vectors"},
        {"Panel_or_Table": "Fig 3A-D, S6", "Stage": "Stage 3", "Script": "03_sctenifold_epithelial_benchmark.py",
         "Source_File": "results/stage3_sctenifold/{st_perturbation_summary.json, st_reference_spec_comparison.csv, st_stability_seeds_and_lodo.csv}", "Notes": "Dense |W| d=2/d=30 vs q=0.95 |W| & W+1 Box-Cox, 100 out-deg nulls/KO"},
        {"Panel_or_Table": "Fig 4A-D, S10", "Stage": "Stage 5", "Script": "05_diagnostics_and_consistency.py",
         "Source_File": "results/stage5_diagnostics/{cross_method_common450_and_1000.csv, residualized_component_breakdown.csv, gf_residualized_null_*.csv, gf_residualized_secpool_sensitivity.csv, simple_baselines_comparison.csv, per_ko_bias_tables/}", "Notes": "Common 450/1,000 3-cov resid + residualized matched-null calibration + sec-pool cov sensitivity + 4 baselines"},
        {"Panel_or_Table": "Fig 5A, S7", "Stage": "Stage 4", "Script": "04_lincs_crispr_drug_groundtruth.py",
         "Source_File": "results/stage4_lincs/{mcf7_crispr_53_app.csv, mcf7_crispr_controls_app.csv}", "Notes": "MCF-7 CRISPR 53 KOs + 38 vector + 16 untrt controls; LM vs BING"},
        {"Panel_or_Table": "Fig 5B-D, S8a, S8b, S9", "Stage": "Stage 4", "Script": "04_lincs_crispr_drug_groundtruth.py",
         "Source_File": "results/stage4_lincs/{mcf7_compounds_1760_app.csv, mcf7_compounds_24h_app.csv, mcf7_hdaci_dose_matched_kinetics.csv, breast_celllines_hdaci_jaki_app.csv}", "Notes": "Complete 1,760 all-timepoint and 1,732 24 h tables; 6h/24h kinetics; cross-line NAs explicit"},
        {"Panel_or_Table": "Fig 6A-D, S10, S11", "Stage": "Stage 5", "Script": "05_diagnostics_and_consistency.py",
         "Source_File": "results/stage5_diagnostics/{same_outcome_crispr_alignment.csv, uncertainty_meta_and_ci.csv}", "Notes": "Same-outcome |z| vs |z| + L1000 signed z + Bootstrap 95% CIs (B=1,000)"},
    ]
    s0_df = pd.DataFrame(s0_rows)

    # S1: Wu stats summary table
    s1_rows = []
    for g, d in wu_st["comparisons"].items():
        s1_rows.append({
            "gene_or_signature": g,
            "normal_mean": d["normal_mean"], "er_mean": d["er_cancer_mean"],
            "her2_mean": d["her2_cancer_mean"], "tnbc_mean": d["tnbc_cancer_mean"],
            "lmm_beta_er_vs_norm": d["lmm_er_vs_normal"]["beta"],
            "lmm_se": d["lmm_er_vs_normal"]["se"],
            "lmm_p": d["lmm_er_vs_normal"]["p_value"],
            "lmm_q_bh": d["lmm_er_vs_normal"]["q_bh"],
            "indep_6v5_mwu_p": d["indep_normal6_vs_er5"]["p_mwu"],
            "indep_6v5_hedges_g": d["indep_normal6_vs_er5"]["hedges_g"],
            "er_vs_tnbc_p": d["p_er_vs_tnbc"], "er_vs_tnbc_q_bh": d["q_er_vs_tnbc"],
        })
    s1_df = pd.DataFrame(s1_rows)

    # S2: Pal library manifest merged with donor-level APP4 pseudobulk summary
    s2_df = pal_lib.merge(pal_don[["donor_id", "group", "APP4", "n_cells", "is_cross_group_paired_donor"]], on=["donor_id", "group"], how="left")

    # S4: Geneformer summary across 13 perturbations (raw + residualized 3-cov & 2-cov null calibration)
    rc_idx = gf_res_cal.set_index("perturbation")
    s4_rows = []
    for pn in PERT_ORDER_13:
        d = gf_sum[pn]
        tkey = "OE_shared" if pn.startswith("oe_") else pn
        null_sub = gf_null[gf_null["target_pert"] == tkey]["app4_mean_pct"]
        mu_n = float(null_sub.mean())
        sd_n = float(null_sub.std(ddof=1))
        z_null = (float(d["cal_app4_mean_pct"]) - mu_n) / sd_n if sd_n > 0 else np.nan
        rr = rc_idx.loc[pn]
        s4_rows.append({
            "perturbation": pn, "pool": d["pool"], "mode": d["mode"],
            "n_cells_full": d["n_cells"], "n_cal": d["n_cal"],
            "cal_app4_mean_pct": d["cal_app4_mean_pct"], "null_app4_pct_mean": d["null_app4_pct_mean"],
            "z_null_app4_pct": z_null,
            "exceed_app4_pct": d["exceed_app4_pct"], "null_p_app4_pct": d["null_p_app4_pct"], "null_q_app4_pct": d["null_q_app4_pct"],
            "cal_resid3_app4_pct": float(rr["cal_resid3_APP4_pct"]) / 100.0,
            "null_resid3_app4_pct_mean": float(rr["null_resid3_APP4_mean"]) / 100.0,
            "null_resid3_app4_pct_sd": float(rr["null_resid3_APP4_sd"]) / 100.0,
            "z_null_resid3_app4": float(rr["z_null_resid3_APP4"]),
            "exceed_resid3_app4": int(rr["exceed_resid3_APP4"]),
            "p_resid3_app4": float(rr["p_resid3_APP4"]),
            "q_resid3_app4": float(rr["q_resid3_APP4"]),
            "cal_resid3_hk4_pct": float(rr["cal_resid3_HK4_pct"]) / 100.0,
            "p_resid3_hk4": float(rr["p_resid3_HK4"]),
            "cal_resid2_app4_pct": float(rr["cal_resid2_APP4_pct"]) / 100.0,
            "null_resid2_app4_pct_mean": float(rr["null_resid2_APP4_mean"]) / 100.0,
            "p_resid2_app4": float(rr["p_resid2_APP4"]),
            "q_resid2_app4": float(rr["q_resid2_APP4"]),
            "cal_hk4_mean_pct": d["cal_hk_mean_pct"], "null_p_hk4_pct": d["null_p_hk_pct"], "null_q_hk4_pct": d["null_q_hk_pct"],
            "cal_delta_cos_normal": d["cal_delta_cos_normal"], "null_dnorm_mean": d["null_dnorm_mean"],
            "exceed_delta_normal": d["exceed_delta_normal"], "null_p_delta_normal": d["null_p_delta_normal"],
            "null_mean_donor_tvd": d["null_mean_donor_tvd"],
            "target_ranks": json.dumps(d["target_median_v2_ranks"]),
        })
    s4_df = pd.DataFrame(s4_rows)
    s5_df = gf_null.merge(gf_res_runs.drop(columns=["null_idx"]), on=["target_pert", "targets"], how="left")

    # S6: scTenifoldKnk summary merged with reference-spec comparison
    s6_rows = []
    for pn in PERT_ORDER_10:
        d = st_sum[pn]
        s6_rows.append({
            "perturbation": pn,
            "target_ko_self_ranks": json.dumps(d["target_ko_self_ranks"]),
            "app4_mean_disp": d["app4_mean_disp"],
            "app4_mean_pct_d2": d["app4_mean_pct"],
            "app4_mean_pct_d30": d["app4_mean_pct_d30"],
            "hk4_mean_pct_d2": d["hk_mean_pct"],
            "exceed_app4_pct": d["exceed_app4_pct"],
            "null_p_app4_pct": d["null_p_app4_pct"], "null_q_app4_pct": d["null_q_app4_pct"],
            "exceed_hk4_pct": d["exceed_hk_pct"], "null_p_hk4_pct": d["null_p_hk_pct"], "null_q_hk4_pct": d["null_q_hk_pct"],
            "app13_top100_hits": d["app13_top100_hits"], "app13_hyper_p": d["app13_hyper_p"], "app13_hyper_q": d["app13_hyper_q"],
            "spearman_vs_geneformer": d["spearman_vs_geneformer"],
        })
    s6_df = pd.DataFrame(s6_rows).merge(ref_df, on="perturbation", how="left")

    # S7: CRISPR 53 + control summary
    xpr_53_t = xpr_53.copy()
    xpr_53_t["row_group"] = "TRT_XPR_53"
    ctl_sum = xpr_ctl.copy()
    ctl_sum["row_group"] = ctl_sum["pert_type"]
    s7_df = pd.concat([xpr_53_t, ctl_sum], ignore_index=True, sort=False)

    # S9: Dose-matched kinetics + Cross-cell lines stacked with section label
    kin_t = kin_df.copy()
    kin_t.insert(0, "table_section", "MCF7_HDACi_6h_vs_24h_Dose_Kinetics")
    cl_t = cline_df.copy()
    cl_t.insert(0, "table_section", "Cross_Breast_CellLine_Panel")
    s9_df = pd.concat([kin_t, cl_t], ignore_index=True, sort=False)

    # S10: Common-450/1000 diagnostics + residualized matched-null calibration + sec-pool sensitivity + component breakdown + baselines + same-outcome alignment
    d_t = diag_df.copy(); d_t.insert(0, "table_section", "Common450_and_1000_Residualization")
    rc_t = gf_res_cal.rename(columns={"perturbation": "pert"}).copy()
    for col_pct in [
        "cal_raw_APP4_pct", "cal_unresid_grnsh_APP4_pct", "null_unresid_grnsh_APP4_mean",
        "cal_resid3_APP4_pct", "null_resid3_APP4_mean", "null_resid3_APP4_sd",
        "null_resid3_APP4_p05", "null_resid3_APP4_p95", "cal_resid3_HK4_pct", "null_resid3_HK4_mean",
        "cal_resid2_APP4_pct", "null_resid2_APP4_mean",
    ]:
        rc_t[col_pct] = rc_t[col_pct] / 100.0
    rc_t.insert(0, "table_section", "Residualized_Matched_Null_Calibration")
    rk_t = gf_res_comp.rename(columns={"perturbation": "pert", "gene": "gene_or_band"}).copy()
    for col_pct in ["cal_unresid_grnsh_pct", "null_unresid_grnsh_mean", "null_unresid_grnsh_sd", "cal_resid3_pct", "null_resid3_mean", "null_resid3_sd"]:
        rk_t[col_pct] = rk_t[col_pct] / 100.0
    rk_t.insert(0, "table_section", "Residualized_Component_Null_Calibration")
    sp_t = gf_sec_sens.rename(columns={"perturbation": "pert", "gene_or_composite": "gene_or_band"}).copy()
    for col_pct in ["cal_resid3_secpool_pct", "null_resid3_secpool_mean", "null_resid3_secpool_sd"]:
        sp_t[col_pct] = sp_t[col_pct] / 100.0
    sp_t.insert(0, "table_section", "Secondary_Pool_Covariate_Sensitivity")
    c_t = comp_df.copy(); c_t.insert(0, "table_section", "Residualized_Component_Breakdown")
    b_t = base_df.copy(); b_t.insert(0, "table_section", "Simple_NonModel_Baselines")
    a_t = align_df.copy(); a_t.insert(0, "table_section", "Same_Outcome_CRISPR_Alignment")
    s10_df = pd.concat([d_t, rc_t, rk_t, sp_t, c_t, b_t, a_t], ignore_index=True, sort=False)

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        s0_df.to_excel(writer, sheet_name="S0_Panel_Source_Map", index=False)
        s1_df.to_excel(writer, sheet_name="S1_Wu_Epithelial_Stats", index=False)
        s2_df.to_excel(writer, sheet_name="S2_Pal_Reconciled_Manifest", index=False)
        meth_full.to_excel(writer, sheet_name="S3a_TCGA_Methylation_Full", index=False)
        probe_map.to_excel(writer, sheet_name="S3b_TCGA_450k_Probe_Map", index=False)
        s4_df.to_excel(writer, sheet_name="S4_Geneformer_Summary", index=False)
        s5_df.to_excel(writer, sheet_name="S5_Geneformer_Matched_Nulls", index=False)
        s6_df.to_excel(writer, sheet_name="S6_scTenifoldKnk_Full_and_Ref", index=False)
        s7_df.to_excel(writer, sheet_name="S7_LINCS_CRISPR_and_Controls", index=False)
        cp_all.to_excel(writer, sheet_name="S8a_LINCS_Compounds_All_1760", index=False)
        cp_24h.to_excel(writer, sheet_name="S8b_LINCS_Compounds_24h_1732", index=False)
        s9_df.to_excel(writer, sheet_name="S9_LINCS_Kinetics_and_Lines", index=False)
        s10_df.to_excel(writer, sheet_name="S10_Fair_Diagnostics_Baselines", index=False)
        ci_df.to_excel(writer, sheet_name="S11_Meta_and_Bootstrap_CI", index=False)

    wb = openpyxl.load_workbook(out_xlsx)
    style_workbook(wb)
    wb.save(out_xlsx)
    print(f"Saved {out_xlsx} ({len(wb.sheetnames)} sheets)")


def main():
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    build_supplementary_excel()
    print("=== Figures and Supplementary Tables Complete ===")


if __name__ == "__main__":
    main()
