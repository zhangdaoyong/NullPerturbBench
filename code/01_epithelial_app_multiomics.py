#!/usr/bin/env python3
"""Stage 1: Reconciled leukocyte-free scRNA-seq baselines (Wu GSE176078 &
Pal GSE161529) with donor-level pairing-aware inference, marker-gate validation,
and TCGA-BRCA promoter-window vs gene-wide purity-adjusted methylation & SCAN-B.

Outputs under results/stage1/:
  - wu_epithelial_pseudobulk.csv
  - wu_epithelial_stats.json
  - wu_marker_gate_validation.json
  - pal_library_manifest.csv
  - pal_donor_pseudobulk.csv
  - pal_epithelial_stats.json
  - tcga_450k_probe_manifest.csv
  - tcga_app_multiomics.csv
  - tcga_app_methylation_full.csv
  - tcga_scanb_app_stats.json
"""
import ast
import gzip
import json
import os
import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import mmread
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results/stage1")
os.makedirs(OUT, exist_ok=True)

TARGET_GENES = [
    "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB8", "PSMB9",
    "NLRC5", "CIITA", "STAT1", "IRF1", "ESR1", "FOXA1", "GATA3",
    "HDAC1", "HDAC2", "HDAC3", "HDAC6", "JAK1", "JAK2"
]
APP4 = ["HLA-A", "B2M", "TAP1", "PSMB8"]
APP8 = ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB8", "PSMB9"]
KEY_SENS_GENES = ["APP4", "APP8", "HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5", "ESR1", "HDAC1", "HDAC2", "HDAC3"]


def hedges_g_ci(x1, x0):
    """Small-sample bias-corrected Hedges' g (group1 - group0) with analytical 95% CI."""
    x1 = np.asarray(x1, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return np.nan, np.nan, np.nan, np.nan
    s1, s0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
    sp = np.sqrt(((n1 - 1) * s1 + (n0 - 1) * s0) / (n1 + n0 - 2))
    if sp <= 1e-12:
        return 0.0, np.nan, 0.0, 0.0
    d = (np.mean(x1) - np.mean(x0)) / sp
    df = n1 + n0 - 2
    J = 1.0 - 3.0 / (4.0 * df - 1.0)
    g = float(J * d)
    var_g = (n1 + n0) / (n1 * n0) + (g ** 2) / (2.0 * (n1 + n0))
    se_g = float(np.sqrt(var_g))
    return g, se_g, float(g - 1.96 * se_g), float(g + 1.96 * se_g)


def mean_diff_ci(x1, x0):
    """Welch mean difference (x1 - x0) with t-interval 95% CI."""
    x1 = np.asarray(x1, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    diff = float(np.mean(x1) - np.mean(x0))
    if len(x1) < 2 or len(x0) < 2:
        return diff, np.nan, np.nan, np.nan
    v1, v0 = np.var(x1, ddof=1) / len(x1), np.var(x0, ddof=1) / len(x0)
    se = float(np.sqrt(v1 + v0))
    if se <= 1e-12:
        return diff, 0.0, diff, diff
    df_w = ((v1 + v0) ** 2) / ((v1 ** 2) / (len(x1) - 1) + (v0 ** 2) / (len(x0) - 1))
    tcrit = float(stats.t.ppf(0.975, df_w))
    return diff, se, float(diff - tcrit * se), float(diff + tcrit * se)


def fit_lmm_binary(df_sub, col, group_var="is_target", donor_col="donor_id"):
    """Pairing-aware model: LMM when >=3 repeated donors exist, else donor-clustered OLS."""
    sub = df_sub[[col, group_var, donor_col]].dropna().copy()
    sub = sub.rename(columns={col: "y"})
    n_tot = len(sub)
    n_donors = int(sub[donor_col].nunique())
    n_rep = n_tot - n_donors
    if n_rep == 0:
        X = sm.add_constant(sub[group_var].astype(float))
        mod = sm.OLS(sub["y"], X).fit()
        b = float(mod.params[group_var])
        se = float(mod.bse[group_var])
        p = float(mod.pvalues[group_var])
        ci_l, ci_h = float(mod.conf_int().loc[group_var, 0]), float(mod.conf_int().loc[group_var, 1])
        return {"beta": b, "se": se, "ci_95_low": ci_l, "ci_95_high": ci_h, "p_value": p, "method": "OLS_no_overlap"}
    if n_rep < 3:
        # With only 1-2 repeated donors, random-intercept variance is underidentified; use donor-clustered OLS
        X = sm.add_constant(sub[group_var].astype(float))
        mod = sm.OLS(sub["y"], X).fit(cov_type="cluster", cov_kwds={"groups": sub[donor_col]})
        b = float(mod.params[group_var])
        se = float(mod.bse[group_var])
        p = float(mod.pvalues[group_var])
        return {"beta": b, "se": se, "ci_95_low": float(b - 1.96 * se), "ci_95_high": float(b + 1.96 * se), "p_value": p, "method": "OLS_donor_clustered"}
    try:
        md = smf.mixedlm(f"y ~ {group_var}", sub, groups=sub[donor_col])
        mdf = md.fit(reml=False, method="lbfgs")
        b = float(mdf.params[group_var])
        se = float(mdf.bse[group_var])
        p = float(mdf.pvalues[group_var])
        if not np.isfinite(se) or se < 1e-6:
            raise ValueError("Degenerate LMM SE")
        ci_l, ci_h = float(b - 1.96 * se), float(b + 1.96 * se)
        return {"beta": b, "se": se, "ci_95_low": ci_l, "ci_95_high": ci_h, "p_value": p, "method": "LMM_ML"}
    except Exception:
        X = sm.add_constant(sub[group_var].astype(float))
        mod = sm.OLS(sub["y"], X).fit(cov_type="cluster", cov_kwds={"groups": sub[donor_col]})
        b = float(mod.params[group_var])
        se = float(mod.bse[group_var])
        p = float(mod.pvalues[group_var])
        return {"beta": b, "se": se, "ci_95_low": float(b - 1.96 * se), "ci_95_high": float(b + 1.96 * se), "p_value": p, "method": "OLS_donor_clustered"}


def analyze_wu_epithelial():
    print("=== 1. Analyzing Wu et al. (GSE176078) Epithelial Compartments & Marker-Gate Validation ===")
    wu_dir = os.path.join(ROOT, "data/processed/scrna_wu/Wu_etal_2021_BRCA_scRNASeq")
    meta = pd.read_csv(os.path.join(wu_dir, "metadata.csv"), index_col=0)
    genes = [l.strip() for l in open(os.path.join(wu_dir, "count_matrix_genes.tsv"))]
    barcodes = [l.strip() for l in open(os.path.join(wu_dir, "count_matrix_barcodes.tsv"))]
    X = mmread(os.path.join(wu_dir, "count_matrix_sparse.mtx")).T.tocsr()
    g2i = {g: i for i, g in enumerate(genes)}

    avail = [g for g in TARGET_GENES if g in g2i]
    cols = [g2i[g] for g in avail]

    # --- A. Author-annotated epithelial pseudobulks ---
    is_epi = meta["celltype_major"].isin(["Cancer Epithelial", "Normal Epithelial"])
    keep_bc = [i for i, b in enumerate(barcodes) if b in meta.index and bool(is_epi.loc[b])]
    bc_names = [barcodes[i] for i in keep_bc]

    X_sub = X[keep_bc, :]
    lib = np.asarray(X_sub.sum(axis=1)).ravel().astype(np.float64)
    lib[lib == 0] = 1.0
    mat = np.log1p(np.asarray(X_sub[:, cols].todense(), dtype=np.float64) / lib[:, None] * 1e4)

    df = pd.DataFrame(mat, index=bc_names, columns=avail)
    df["patient"] = meta.loc[bc_names, "orig.ident"].values
    df["subtype"] = meta.loc[bc_names, "subtype"].values
    df["celltype"] = meta.loc[bc_names, "celltype_major"].values
    df["celltype_minor"] = meta.loc[bc_names, "celltype_minor"].values
    df["APP4"] = df[APP4].mean(axis=1)
    df["APP8"] = df[APP8].mean(axis=1)

    pb = df.groupby(["patient", "subtype", "celltype"])[avail + ["APP4", "APP8"]].mean().reset_index()
    n_cells = df.groupby(["patient", "subtype", "celltype"]).size().reset_index(name="n_cells")
    pb = pb.merge(n_cells, on=["patient", "subtype", "celltype"])

    pb_filt = pb[pb["n_cells"] >= 20].copy()
    norm_pats = set(pb_filt.loc[pb_filt["celltype"] == "Normal Epithelial", "patient"])
    er_pats = set(pb_filt.loc[(pb_filt["celltype"] == "Cancer Epithelial") & (pb_filt["subtype"] == "ER+"), "patient"])
    paired_pats = sorted(norm_pats & er_pats)
    pb["is_paired_normal_er"] = pb["patient"].isin(paired_pats) & (
        (pb["celltype"] == "Normal Epithelial") | ((pb["celltype"] == "Cancer Epithelial") & (pb["subtype"] == "ER+"))
    )
    pb["passes_ge20_filter"] = pb["n_cells"] >= 20
    pb.to_csv(os.path.join(OUT, "wu_epithelial_pseudobulk.csv"), index=False)

    pb_filt = pb[pb["passes_ge20_filter"]].copy()
    norm_pb = pb_filt[pb_filt["celltype"] == "Normal Epithelial"].copy()
    er_pb = pb_filt[(pb_filt["celltype"] == "Cancer Epithelial") & (pb_filt["subtype"] == "ER+")].copy()
    tn_pb = pb_filt[(pb_filt["celltype"] == "Cancer Epithelial") & (pb_filt["subtype"] == "TNBC")].copy()
    her2_pb = pb_filt[(pb_filt["celltype"] == "Cancer Epithelial") & (pb_filt["subtype"] == "HER2+")].copy()

    norm_indep = norm_pb[~norm_pb["patient"].isin(paired_pats)]
    er_indep = er_pb[~er_pb["patient"].isin(paired_pats)]
    pair_df_n = norm_pb[norm_pb["patient"].isin(paired_pats)].set_index("patient").loc[paired_pats]
    pair_df_e = er_pb[er_pb["patient"].isin(paired_pats)].set_index("patient").loc[paired_pats]

    ne_lmm_df = pd.concat([
        norm_pb.assign(is_er=0.0),
        er_pb.assign(is_er=1.0),
    ], ignore_index=True)

    tested_genes = avail + ["APP4", "APP8"]
    comparisons = {}
    p_lmm_list, p_indep_list, p_et_list, p_mwu_all_list = [], [], [], []
    for g in tested_genes:
        lmm_res = fit_lmm_binary(ne_lmm_df, g, group_var="is_er", donor_col="patient")
        _, p_mwu_all = stats.mannwhitneyu(norm_pb[g], er_pb[g], alternative="two-sided")
        _, p_indep = stats.mannwhitneyu(norm_indep[g], er_indep[g], alternative="two-sided")
        g_ind, se_g_ind, g_lo_ind, g_hi_ind = hedges_g_ci(er_indep[g], norm_indep[g])
        diff_ind, _, d_lo_ind, d_hi_ind = mean_diff_ci(er_indep[g], norm_indep[g])

        paired_diffs = (pair_df_e[g] - pair_df_n[g]).values
        _, p_pair_t = stats.ttest_rel(pair_df_e[g], pair_df_n[g])
        _, p_pair_w = stats.wilcoxon(pair_df_e[g], pair_df_n[g])

        _, p_et = stats.mannwhitneyu(er_pb[g], tn_pb[g], alternative="two-sided")
        g_et, se_g_et, g_lo_et, g_hi_et = hedges_g_ci(er_pb[g], tn_pb[g])
        diff_et, _, d_lo_et, d_hi_et = mean_diff_ci(er_pb[g], tn_pb[g])

        p_lmm_list.append(lmm_res["p_value"])
        p_indep_list.append(float(p_indep))
        p_mwu_all_list.append(float(p_mwu_all))
        p_et_list.append(float(p_et))

        comparisons[g] = {
            "normal_mean": float(norm_pb[g].mean()),
            "er_cancer_mean": float(er_pb[g].mean()),
            "her2_cancer_mean": float(her2_pb[g].mean()),
            "tnbc_cancer_mean": float(tn_pb[g].mean()),
            "lmm_er_vs_normal": lmm_res,
            "paired4_er_minus_normal_mean": float(np.mean(paired_diffs)),
            "paired4_ttest_p": float(p_pair_t),
            "paired4_wilcoxon_p": float(p_pair_w),
            "indep_normal6_vs_er5": {
                "mean_diff": diff_ind, "ci_95_low": d_lo_ind, "ci_95_high": d_hi_ind,
                "hedges_g": g_ind, "hedges_g_ci_low": g_lo_ind, "hedges_g_ci_high": g_hi_ind,
                "p_mwu": float(p_indep),
            },
            "unpaired_all_mwu_p": float(p_mwu_all),
            "p_er_vs_tnbc": float(p_et),
            "er_vs_tnbc_diff": diff_et, "er_vs_tnbc_diff_ci_low": d_lo_et, "er_vs_tnbc_diff_ci_high": d_hi_et,
            "er_vs_tnbc_hedges_g": g_et, "er_vs_tnbc_hedges_g_ci_low": g_lo_et, "er_vs_tnbc_hedges_g_ci_high": g_hi_et,
        }

    q_lmm = multipletests(p_lmm_list, method="fdr_bh")[1]
    q_ind = multipletests(p_indep_list, method="fdr_bh")[1]
    q_mwu_all = multipletests(p_mwu_all_list, method="fdr_bh")[1]
    q_et = multipletests(p_et_list, method="fdr_bh")[1]
    for g, ql, qi, qma, qe in zip(tested_genes, q_lmm, q_ind, q_mwu_all, q_et):
        comparisons[g]["lmm_er_vs_normal"]["q_bh"] = float(ql)
        comparisons[g]["indep_normal6_vs_er5"]["q_bh"] = float(qi)
        comparisons[g]["unpaired_all_mwu_q"] = float(qma)
        comparisons[g]["q_er_vs_tnbc"] = float(qe)

    # Normal Epithelial lineage-stratified sensitivity analysis
    normal_subtype_sensitivity = {}
    for minor_lbl in ["Mature Luminal", "Luminal Progenitors", "Myoepithelial"]:
        sub_df = df[(df["celltype"] == "Normal Epithelial") & (df["celltype_minor"] == minor_lbl)]
        sub_pb = sub_df.groupby("patient")[avail + ["APP4", "APP8"]].mean().reset_index()
        sub_n = sub_df.groupby("patient").size().reset_index(name="n_cells")
        sub_pb = sub_pb.merge(sub_n, on="patient")
        sub_pb = sub_pb[sub_pb["n_cells"] >= 20]
        ov_pats = sorted(set(sub_pb["patient"]) & er_pats)
        sub_lmm_df = pd.concat([sub_pb.assign(is_er=0.0), er_pb.assign(is_er=1.0)], ignore_index=True)
        rec_sub = {
            "n_patients_ge20": int(len(sub_pb)),
            "n_overlapping_donors_with_er": int(len(ov_pats)),
            "overlapping_donors": ov_pats,
            "n_cells_total": int(len(sub_df)),
            "genes": {},
        }
        sens_g = [g for g in ["APP4", "HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5", "ESR1", "HDAC1", "HDAC2", "HDAC3"] if g in sub_pb.columns]
        ps_lmm, ps_mwu = [], []
        for g in sens_g:
            lres = fit_lmm_binary(sub_lmm_df, g, group_var="is_er", donor_col="patient")
            _, p_mwu = stats.mannwhitneyu(sub_pb[g], er_pb[g], alternative="two-sided")
            ps_lmm.append(lres["p_value"])
            ps_mwu.append(float(p_mwu))
            rec_sub["genes"][g] = {
                "normal_subtype_mean": float(sub_pb[g].mean()),
                "er_cancer_mean": float(er_pb[g].mean()),
                "p_lmm": lres["p_value"],
                "beta_lmm": lres["beta"],
                "p_vs_er_mwu": float(p_mwu),
            }
        qls = multipletests(ps_lmm, method="fdr_bh")[1]
        qms = multipletests(ps_mwu, method="fdr_bh")[1]
        for g, qlv, qmv in zip(sens_g, qls, qms):
            rec_sub["genes"][g]["q_lmm_bh"] = float(qlv)
            rec_sub["genes"][g]["q_mwu_bh"] = float(qmv)
        normal_subtype_sensitivity[minor_lbl] = rec_sub

    # --- B. Marker-gate validation across all 100,064 Wu cells ---
    all_bc_idx = [i for i, b in enumerate(barcodes) if b in meta.index]
    all_bcs = [barcodes[i] for i in all_bc_idx]
    X_all = X[all_bc_idx, :]
    lib_all = np.asarray(X_all.sum(axis=1)).ravel().astype(np.float64)
    lib_all[lib_all == 0] = 1.0

    gate_genes = [
        "EPCAM", "KRT8", "KRT18", "KRT19", "PTPRC", "CD3D", "CD3E", "CD68", "C1QA",
        "CD79A", "MS4A1", "NKG7", "COL1A1", "COL1A2", "DCN", "PECAM1", "VWF", "KRT5", "KRT14", "ACTA2"
    ]
    all_check = list(dict.fromkeys(APP4 + ["ESR1"] + gate_genes))
    g_cols = [g2i[g] for g in all_check]
    C_all = np.asarray(X_all[:, g_cols].todense(), dtype=np.float64)
    df_gate = pd.DataFrame(C_all, index=all_bcs, columns=all_check)
    ct_major = meta.loc[all_bcs, "celltype_major"].values
    sub_arr = meta.loc[all_bcs, "subtype"].values
    pat_arr = meta.loc[all_bcs, "orig.ident"].values

    imm3 = df_gate[["PTPRC", "CD3D", "CD68"]].sum(axis=1)
    epi3 = df_gate[["EPCAM", "KRT18", "KRT19"]].sum(axis=1)
    gate_primary = (lib_all >= 500) & (epi3.values > 0) & (imm3.values == 0)

    epi4_pos = (df_gate[["EPCAM", "KRT8", "KRT18", "KRT19"]] > 0).sum(axis=1)
    non_lum_zero = df_gate[[
        "PTPRC", "CD3D", "CD3E", "CD68", "C1QA", "CD79A", "MS4A1", "NKG7",
        "COL1A1", "COL1A2", "DCN", "PECAM1", "VWF", "KRT5", "KRT14", "ACTA2"
    ]].sum(axis=1)
    gate_stringent = (lib_all >= 500) & (epi4_pos.values >= 2) & (non_lum_zero.values == 0)

    logn_app4_all = np.log1p(C_all[:, :4] / lib_all[:, None] * 1e4).mean(axis=1)
    imm_cats = {"T-cells", "Myeloid", "B-cells", "Plasmablasts"}
    epi_cats = {"Cancer Epithelial", "Normal Epithelial"}

    gate_val = {"n_total_wu_cells": int(len(all_bcs))}
    for gname, mask in [("primary_epi_gate", gate_primary), ("stringent_luminal_gate", gate_stringent)]:
        sel_ct = ct_major[mask]
        n_sel = int(mask.sum())
        n_epi_true = int(np.isin(sel_ct, list(epi_cats)).sum())
        n_imm_leak = int(np.isin(sel_ct, list(imm_cats)).sum())
        # Within ER+ donors (9 ER+ tumors in Wu), compare marker-gated APP4 vs author Cancer Epithelial APP4
        er_gated_pb, er_true_pb = {}, {}
        for p in sorted(er_pats):
            m_g = mask & (pat_arr == p) & (sub_arr == "ER+")
            m_t = (ct_major == "Cancer Epithelial") & (pat_arr == p) & (sub_arr == "ER+")
            if m_g.sum() > 0 and m_t.sum() > 0:
                er_gated_pb[p] = float(logn_app4_all[m_g].mean())
                er_true_pb[p] = float(logn_app4_all[m_t].mean())
        shared_p = sorted(er_gated_pb.keys())
        vg = [er_gated_pb[p] for p in shared_p]
        vt = [er_true_pb[p] for p in shared_p]
        rho_gt, p_gt = stats.spearmanr(vg, vt)
        gate_val[gname] = {
            "n_gated_cells": n_sel,
            "epithelial_precision_pct": float(n_epi_true / max(n_sel, 1) * 100.0),
            "leukocyte_leakage_pct": float(n_imm_leak / max(n_sel, 1) * 100.0),
            "stromal_vascular_leakage_pct": float((n_sel - n_epi_true - n_imm_leak) / max(n_sel, 1) * 100.0),
            "er_donor_app4_spearman_vs_author_cancer_epi": float(rho_gt),
            "er_donor_app4_p_vs_author_cancer_epi": float(p_gt),
            "er_donor_app4_mean_diff_gated_minus_author": float(np.mean(np.array(vg) - np.array(vt))),
        }
    json.dump(gate_val, open(os.path.join(OUT, "wu_marker_gate_validation.json"), "w"), indent=2)

    er_cells = df[(df["celltype"] == "Cancer Epithelial") & (df["subtype"] == "ER+")]
    summary = {
        "n_total_epithelial_cells": int(len(df)),
        "n_er_cancer_cells": int(len(er_cells)),
        "n_patients_normal_ge20": int(len(norm_pb)),
        "n_patients_er_ge20": int(len(er_pb)),
        "n_patients_tnbc_ge20": int(len(tn_pb)),
        "n_patients_her2_ge20": int(len(her2_pb)),
        "paired_normal_er_donors": paired_pats,
        "comparisons": comparisons,
        "normal_subtype_sensitivity": normal_subtype_sensitivity,
        "marker_gate_validation_on_wu": gate_val,
    }
    json.dump(summary, open(os.path.join(OUT, "wu_epithelial_stats.json"), "w"), indent=2)
    print(f"  Wu APP4: Normal={comparisons['APP4']['normal_mean']:.3f}, ER+={comparisons['APP4']['er_cancer_mean']:.3f}, TNBC={comparisons['APP4']['tnbc_cancer_mean']:.3f}")
    print(f"  Wu Normal vs ER+ APP4: LMM P={comparisons['APP4']['lmm_er_vs_normal']['p_value']:.4g} (q={comparisons['APP4']['lmm_er_vs_normal']['q_bh']:.4g}), Indep 6v5 P={comparisons['APP4']['indep_normal6_vs_er5']['p_mwu']:.4g}, Paired4 diff={comparisons['APP4']['paired4_er_minus_normal_mean']:+.3f}")
    print(f"  Wu marker-gate precision: primary={gate_val['primary_epi_gate']['epithelial_precision_pct']:.1f}% (imm leak={gate_val['primary_epi_gate']['leukocyte_leakage_pct']:.2f}%), stringent={gate_val['stringent_luminal_gate']['epithelial_precision_pct']:.1f}% (imm leak={gate_val['stringent_luminal_gate']['leukocyte_leakage_pct']:.2f}%)")


def _extract_pal_donor(sample_name):
    rest = re.sub(r"^(?:N|B1|TN-B1|TN|HER2|ER|mER)-", "", sample_name)
    donor = re.sub(r"-(?:Epi|Total|LN|T\d*|\d+C)$", "", rest)
    return donor


def _eval_pal_tier(donor_df, tested_genes, group_col="group", donor_col="donor_id"):
    """Compute pairing-aware LMM, non-overlapping donor MWU, Hedges' g, 95% CI & BH-FDR."""
    norm_df = donor_df[donor_df[group_col] == "Normal"].copy()
    er_df = donor_df[donor_df[group_col] == "ER+"].copy()
    tn_df = donor_df[donor_df[group_col] == "TNBC"].copy()
    her2_df = donor_df[donor_df[group_col] == "HER2+"].copy()

    ov_ne = sorted(set(norm_df[donor_col]) & set(er_df[donor_col]))
    ov_et = sorted(set(er_df[donor_col]) & set(tn_df[donor_col]))
    norm_ind = norm_df[~norm_df[donor_col].isin(ov_ne)]
    er_ind_ne = er_df[~er_df[donor_col].isin(ov_ne)]
    er_ind_et = er_df[~er_df[donor_col].isin(ov_et)]
    tn_ind = tn_df[~tn_df[donor_col].isin(ov_et)]

    ne_df = pd.concat([norm_df.assign(is_er=0.0), er_df.assign(is_er=1.0)], ignore_index=True)
    et_df = pd.concat([tn_df.assign(is_er=0.0), er_df.assign(is_er=1.0)], ignore_index=True)

    comp = {}
    p_lmm_ne, p_ind_ne, p_mwu_ne, p_lmm_et, p_ind_et = [], [], [], [], []
    for g in tested_genes:
        l_ne = fit_lmm_binary(ne_df, g, group_var="is_er", donor_col=donor_col)
        l_et = fit_lmm_binary(et_df, g, group_var="is_er", donor_col=donor_col)
        _, p_raw_ne = stats.mannwhitneyu(norm_df[g], er_df[g], alternative="two-sided")
        _, p_i_ne = stats.mannwhitneyu(norm_ind[g], er_ind_ne[g], alternative="two-sided")
        _, p_i_et = stats.mannwhitneyu(er_ind_et[g], tn_ind[g], alternative="two-sided")
        _, p_raw_et = stats.mannwhitneyu(er_df[g], tn_df[g], alternative="two-sided")

        g_ne, _, glo_ne, ghi_ne = hedges_g_ci(er_ind_ne[g], norm_ind[g])
        d_ne, _, dlo_ne, dhi_ne = mean_diff_ci(er_ind_ne[g], norm_ind[g])
        g_et, _, glo_et, ghi_et = hedges_g_ci(er_ind_et[g], tn_ind[g])
        d_et, _, dlo_et, dhi_et = mean_diff_ci(er_ind_et[g], tn_ind[g])

        p_lmm_ne.append(l_ne["p_value"])
        p_ind_ne.append(float(p_i_ne))
        p_mwu_ne.append(float(p_raw_ne))
        p_lmm_et.append(l_et["p_value"])
        p_ind_et.append(float(p_i_et))

        comp[g] = {
            "normal_mean": float(norm_df[g].mean()),
            "er_mean": float(er_df[g].mean()),
            "her2_mean": float(her2_df[g].mean()) if len(her2_df) else None,
            "tnbc_mean": float(tn_df[g].mean()),
            "lmm_normal_vs_er": l_ne,
            "indep_normal_vs_er": {
                "n_normal": int(len(norm_ind)), "n_er": int(len(er_ind_ne)),
                "mean_diff": d_ne, "ci_95_low": dlo_ne, "ci_95_high": dhi_ne,
                "hedges_g": g_ne, "hedges_g_ci_low": glo_ne, "hedges_g_ci_high": ghi_ne,
                "p_mwu": float(p_i_ne),
            },
            "all_donor_mwu_p_normal_vs_er": float(p_raw_ne),
            "lmm_er_vs_tnbc": l_et,
            "indep_er_vs_tnbc": {
                "n_er": int(len(er_ind_et)), "n_tnbc": int(len(tn_ind)),
                "mean_diff": d_et, "ci_95_low": dlo_et, "ci_95_high": dhi_et,
                "hedges_g": g_et, "hedges_g_ci_low": glo_et, "hedges_g_ci_high": ghi_et,
                "p_mwu": float(p_i_et),
            },
            "all_donor_mwu_p_er_vs_tnbc": float(p_raw_et),
        }

    q_l_ne = multipletests(p_lmm_ne, method="fdr_bh")[1]
    q_i_ne = multipletests(p_ind_ne, method="fdr_bh")[1]
    q_m_ne = multipletests(p_mwu_ne, method="fdr_bh")[1]
    q_l_et = multipletests(p_lmm_et, method="fdr_bh")[1]
    q_i_et = multipletests(p_ind_et, method="fdr_bh")[1]
    for g, q1, q2, q3, q4, q5 in zip(tested_genes, q_l_ne, q_i_ne, q_m_ne, q_l_et, q_i_et):
        comp[g]["lmm_normal_vs_er"]["q_bh"] = float(q1)
        comp[g]["indep_normal_vs_er"]["q_bh"] = float(q2)
        comp[g]["all_donor_mwu_q_normal_vs_er"] = float(q3)
        comp[g]["lmm_er_vs_tnbc"]["q_bh"] = float(q4)
        comp[g]["indep_er_vs_tnbc"]["q_bh"] = float(q5)

    return {
        "n_donors": {
            "Normal": int(len(norm_df)), "ER+": int(len(er_df)),
            "HER2+": int(len(her2_df)), "TNBC": int(len(tn_df)),
            "unique_individuals": int(donor_df[donor_col].nunique()),
        },
        "overlapping_donors_normal_er": ov_ne,
        "overlapping_donors_er_tnbc": ov_et,
        "n_total_cells": int(donor_df["n_cells"].sum()),
        "comparisons": comp,
    }


def analyze_pal_epithelial():
    print("=== 2. Analyzing Pal et al. (GSE161529) With Reconciled Non-BRCA1 Donor Manifest ===")
    pal_dir = os.path.join(ROOT, "data/processed/scrna_bassez")
    feats = pd.read_csv(os.path.join(ROOT, "data/raw/scrna/GSE161529_features.tsv.gz"), sep="\t", header=None)
    feats.columns = ["id", "symbol", "type"][:feats.shape[1]]
    sym_to_idx = {}
    for idx, sym in enumerate(feats["symbol"]):
        if sym not in sym_to_idx:
            sym_to_idx[sym] = idx

    avail = [g for g in TARGET_GENES if g in sym_to_idx]
    gate_genes = [
        "EPCAM", "KRT8", "KRT18", "KRT19", "PTPRC", "CD3D", "CD3E", "CD68", "C1QA",
        "CD79A", "MS4A1", "NKG7", "COL1A1", "COL1A2", "DCN", "PECAM1", "VWF", "KRT5", "KRT14", "ACTA2"
    ]
    all_use = list(dict.fromkeys(avail + gate_genes))
    idx_list = [sym_to_idx[g] for g in all_use]
    pos_map = {g: i for i, g in enumerate(all_use)}
    tested_pal = avail + ["APP4", "APP8"]

    manifest_rows = []
    lib_tier_records = {"primary_epi": [], "strict_luminal_clean": [], "er_malignant_enriched_proxy": []}

    files = sorted(f for f in os.listdir(pal_dir) if f.endswith("-matrix.mtx.gz"))
    for fname in files:
        sample = re.sub(r"^GSM\d+_", "", fname.replace("-matrix.mtx.gz", ""))
        donor_id = _extract_pal_donor(sample)

        if sample.startswith("mER"):
            elig = "excluded_male_ER"
            grp_lbl = "mER"
        elif "-LN" in sample:
            elig = "excluded_LN_metastasis"
            grp_lbl = "ER-LN"
        elif sample.startswith("B1-"):
            elig = "excluded_B1_preneoplastic"
            grp_lbl = "BRCA1_preneoplastic"
        elif sample.startswith("TN-B1-"):
            elig = "excluded_BRCA1_TNBC_sensitivity"
            grp_lbl = "TNBC"
        elif sample.startswith("N-"):
            elig = "included_primary"
            grp_lbl = "Normal"
        elif sample.startswith("ER-"):
            elig = "included_primary"
            grp_lbl = "ER+"
        elif sample.startswith("HER2-"):
            elig = "included_primary"
            grp_lbl = "HER2+"
        elif sample.startswith("TN-"):
            elig = "included_primary"
            grp_lbl = "TNBC"
        else:
            elig = "excluded_other"
            grp_lbl = "Other"

        if elig not in ("included_primary", "excluded_BRCA1_TNBC_sensitivity"):
            manifest_rows.append({
                "sample": sample, "donor_id": donor_id, "group": grp_lbl, "eligibility": elig,
                "n_total_qc": 0, "n_primary_epi": 0, "n_strict_luminal_clean": 0, "n_er_malignant_proxy": 0,
            })
            continue

        X = mmread(os.path.join(pal_dir, fname)).T.tocsr()
        lib = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
        keep_lib = lib >= 500
        X = X[keep_lib, :]
        lib = lib[keep_lib]
        sub_counts = np.asarray(X[:, idx_list].todense(), dtype=np.float64)

        epi3 = sub_counts[:, [pos_map[g] for g in ["EPCAM", "KRT18", "KRT19"]]].sum(axis=1)
        imm3 = sub_counts[:, [pos_map[g] for g in ["PTPRC", "CD3D", "CD68"]]].sum(axis=1)
        mask_p = (epi3 > 0) & (imm3 == 0)

        epi4_cnt = (sub_counts[:, [pos_map[g] for g in ["EPCAM", "KRT8", "KRT18", "KRT19"]]] > 0).sum(axis=1)
        non_lum = sub_counts[:, [pos_map[g] for g in [
            "PTPRC", "CD3D", "CD3E", "CD68", "C1QA", "CD79A", "MS4A1", "NKG7",
            "COL1A1", "COL1A2", "DCN", "PECAM1", "VWF", "KRT5", "KRT14", "ACTA2"
        ]]].sum(axis=1)
        mask_s = (epi4_cnt >= 2) & (non_lum == 0)

        esr1_c = sub_counts[:, pos_map["ESR1"]]
        mask_er = mask_s & ((esr1_c > 0) if grp_lbl == "ER+" else True)

        manifest_rows.append({
            "sample": sample, "donor_id": donor_id, "group": grp_lbl, "eligibility": elig,
            "n_total_qc": int(len(lib)),
            "n_primary_epi": int(mask_p.sum()),
            "n_strict_luminal_clean": int(mask_s.sum()),
            "n_er_malignant_proxy": int(mask_er.sum()),
        })

        for tname, msk in [("primary_epi", mask_p), ("strict_luminal_clean", mask_s), ("er_malignant_enriched_proxy", mask_er)]:
            n_g = int(msk.sum())
            if n_g == 0:
                continue
            logn = np.log1p(sub_counts[msk, :len(avail)] / lib[msk, None] * 1e4)
            df_t = pd.DataFrame(logn, columns=avail)
            df_t["APP4"] = df_t[APP4].mean(axis=1)
            df_t["APP8"] = df_t[APP8].mean(axis=1)
            sums = df_t[tested_pal].sum(axis=0).to_dict()
            sums.update({"sample": sample, "donor_id": donor_id, "group": grp_lbl, "eligibility": elig, "n_cells": n_g})
            lib_tier_records[tname].append(sums)

    man_df = pd.DataFrame(manifest_rows)
    man_df.to_csv(os.path.join(OUT, "pal_library_manifest.csv"), index=False)

    def collapse_donors(recs, allow_brca1=False):
        rdf = pd.DataFrame(recs)
        if not allow_brca1:
            rdf = rdf[rdf["eligibility"] == "included_primary"].copy()
        agg_cols = tested_pal + ["n_cells"]
        grp = rdf.groupby(["donor_id", "group"], as_index=False).agg(
            {**{c: "sum" for c in agg_cols}, "sample": lambda s: ";".join(sorted(s)), "eligibility": lambda s: ";".join(sorted(set(s)))}
        )
        grp = grp[grp["n_cells"] >= 50].copy()
        for c in tested_pal:
            grp[c] = grp[c] / grp["n_cells"]
        grp["n_libraries"] = grp["sample"].apply(lambda s: len(s.split(";")))
        return grp

    pal_primary_donors = collapse_donors(lib_tier_records["primary_epi"], allow_brca1=False)
    ov_all = set(pal_primary_donors.groupby("donor_id")["group"].nunique().loc[lambda x: x > 1].index)
    pal_primary_donors["is_cross_group_paired_donor"] = pal_primary_donors["donor_id"].isin(ov_all)
    pal_primary_donors.to_csv(os.path.join(OUT, "pal_donor_pseudobulk.csv"), index=False)

    tier_results = {}
    for tname in ["primary_epi", "strict_luminal_clean", "er_malignant_enriched_proxy"]:
        ddf = collapse_donors(lib_tier_records[tname], allow_brca1=False)
        tier_results[tname] = _eval_pal_tier(ddf, tested_pal)

    # BRCA1-included sensitivity analysis (retaining TN-B1 libraries)
    brca1_ddf = collapse_donors(lib_tier_records["primary_epi"], allow_brca1=True)
    brca1_sens = _eval_pal_tier(brca1_ddf, tested_pal)

    pal_summary = {
        "n_total_libraries_in_archive": int(len(man_df)),
        "library_eligibility_counts": man_df["eligibility"].value_counts().to_dict(),
        "primary_non_brca1": tier_results["primary_epi"],
        "strict_luminal_clean": tier_results["strict_luminal_clean"],
        "er_malignant_enriched_proxy": tier_results["er_malignant_enriched_proxy"],
        "sensitivity_including_4_TN_B1": brca1_sens,
    }
    json.dump(pal_summary, open(os.path.join(OUT, "pal_epithelial_stats.json"), "w"), indent=2)

    p_app4 = tier_results["primary_epi"]["comparisons"]["APP4"]
    s_app4 = tier_results["strict_luminal_clean"]["comparisons"]["APP4"]
    e_app4 = tier_results["er_malignant_enriched_proxy"]["comparisons"]["APP4"]
    print(f"  Pal primary donors (no -B1): {tier_results['primary_epi']['n_donors']} ({tier_results['primary_epi']['n_total_cells']} cells)")
    print(f"  Pal primary APP4 Normal vs ER+: LMM P={p_app4['lmm_normal_vs_er']['p_value']:.4f} (q={p_app4['lmm_normal_vs_er']['q_bh']:.4f}), Indep P={p_app4['indep_normal_vs_er']['p_mwu']:.4f}")
    print(f"  Pal primary APP4 ER+ vs TNBC (-B1 excluded, n=4 TNBC): LMM P={p_app4['lmm_er_vs_tnbc']['p_value']:.4f} (q={p_app4['lmm_er_vs_tnbc']['q_bh']:.4f}) vs sensitivity w/ TN-B1 P={brca1_sens['comparisons']['APP4']['lmm_er_vs_tnbc']['p_value']:.4f}")
    print(f"  Pal strict luminal clean APP4 Normal vs ER+: LMM P={s_app4['lmm_normal_vs_er']['p_value']:.4f} (q={s_app4['lmm_normal_vs_er']['q_bh']:.4f})")
    print(f"  Pal ER+ malignant-enriched (ESR1+) APP4 Normal vs ER+: LMM P={e_app4['lmm_normal_vs_er']['p_value']:.4f} (q={e_app4['lmm_normal_vs_er']['q_bh']:.4f})")


def analyze_tcga_scanb_multiomics():
    print("=== 3. Analyzing TCGA-BRCA Multi-omics (True Promoter vs Gene-Wide Methylation) & SCAN-B ===")
    expr_t = pd.read_parquet(os.path.join(ROOT, "data/processed/expr_tumor.parquet"))
    expr_n = pd.read_parquet(os.path.join(ROOT, "data/processed/expr_normal.parquet"))
    clin = pd.read_csv(os.path.join(ROOT, "data/processed/clin_cohort.csv"), index_col=0)
    imm = pd.read_parquet(os.path.join(ROOT, "data/processed/immune_tcga.parquet"))
    tss_cache = json.load(open(os.path.join(OUT, "grch37_tss_cache.json")))

    avail = [g for g in TARGET_GENES if g in expr_t.columns]
    df_t = expr_t[avail].copy()
    df_t["APP4"] = df_t[APP4].mean(axis=1)
    df_t["APP8"] = df_t[APP8].mean(axis=1)
    df_t = df_t.join(clin[["PAM50", "ER", "PR", "HER2", "stage", "OS", "OS.time"]])
    if "PTPRC" in expr_t.columns:
        df_t["PTPRC"] = expr_t["PTPRC"]
    if "qTIL10_T.cells.CD8" in imm.columns:
        df_t = df_t.join(imm[["qTIL10_T.cells.CD8", "CYT"]].rename(
            columns={"qTIL10_T.cells.CD8": "q_T_cells_CD8", "CYT": "CYT_score"}
        ))

    df_n = expr_n[avail].copy()
    df_n["APP4"] = df_n[APP4].mean(axis=1)
    df_n["APP8"] = df_n[APP8].mean(axis=1)

    # Probe-level annotation & TSS promoter classification (-1500 to +500 bp from any protein-coding TSS)
    ann = pd.read_csv(os.path.join(ROOT, "data/raw/TCGA_BRCA_methyl450_probe_annotation.csv"))
    focus_meth_genes = ["HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5", "ESR1", "HDAC1", "HDAC2"]

    manifest_rows = []
    probe_windows = {g: {"promoter_TSS1500_to_500": [], "all_gene_annotated": []} for g in focus_meth_genes}
    all_target_probes = set()
    for g in focus_meth_genes:
        ginfo = tss_cache[g]
        chrom = ginfo["chrom"]
        strand = int(ginfo["strand"])
        tss_list = [int(x) for x in ginfo["protein_coding_tss_list"]]
        m = ann["genes"].fillna("").str.contains(rf"'{re.escape(g)}'", regex=True)
        for _, row in ann.loc[m].iterrows():
            pr = str(row["probe"])
            pd_pos = ast.literal_eval(row["position"])
            pr_chr = pd_pos["chrom"]
            pos_bp = int(pd_pos["chromstart"])
            dists = [(pos_bp - tss) * strand for tss in tss_list] if pr_chr == chrom else []
            # Signed distance to nearest protein-coding TSS (preserving sign of nearest)
            min_dist = int(min(dists, key=abs)) if dists else None
            in_prom = any(-1500 <= d <= 500 for d in dists)
            reg_cls = "promoter_TSS1500_to_500" if in_prom else "gene_body_or_distal"
            all_target_probes.add(pr)
            probe_windows[g]["all_gene_annotated"].append(pr)
            if in_prom:
                probe_windows[g]["promoter_TSS1500_to_500"].append(pr)
            manifest_rows.append({
                "probe_id": pr, "gene": g, "ensembl_gene_id": ginfo["ensembl_gene_id"],
                "chrom": pr_chr, "pos_hg19": pos_bp, "strand": strand,
                "nearest_tss_signed_dist_bp": min_dist, "region_class": reg_cls,
            })

    print(f"Scanning TCGA 450k matrix for {len(all_target_probes)} probes...")
    meth_rows = []
    with gzip.open(os.path.join(ROOT, "data/raw/TCGA_BRCA_methyl450_full.csv.gz"), "rt") as f:
        header = f.readline().strip().split(",")
        samples_m = header[1:]
        for line in f:
            parts = line.rstrip("\n").split(",")
            pr = parts[0]
            if pr in all_target_probes:
                vals = [np.nan if v in ("", "NA", "NaN") else float(v) for v in parts[1:]]
                meth_rows.append((pr, vals))
    meth_df = pd.DataFrame({pr: vals for pr, vals in meth_rows}, index=samples_m)

    in_mat_set = set(meth_df.columns)
    man_df = pd.DataFrame(manifest_rows)
    man_df["in_tcga_450k_matrix"] = man_df["probe_id"].isin(in_mat_set)
    man_df.to_csv(os.path.join(OUT, "tcga_450k_probe_manifest.csv"), index=False)

    common_m = df_t.index.intersection(meth_df.index)
    meth_gene_df = pd.DataFrame(index=df_t.index)
    df_t["is_luminal"] = df_t["PAM50"].isin(["Luminal A", "Luminal B"]).astype(float)

    meth_full_rows = []
    for g in focus_meth_genes:
        for wname in ["promoter_TSS1500_to_500", "all_gene_annotated"]:
            p_avail = sorted(p for p in probe_windows[g][wname] if p in in_mat_set)
            if not p_avail:
                continue
            g_vals = meth_df.loc[common_m, p_avail].mean(axis=1)
            col_tag = f"meth_{g}_{'prom' if wname == 'promoter_TSS1500_to_500' else 'all'}"
            meth_gene_df.loc[common_m, col_tag] = g_vals

            valid_all = g_vals.dropna().index.intersection(df_t.index)
            rho_expr, p_expr = stats.spearmanr(g_vals.loc[valid_all], df_t.loc[valid_all, g])

            lb_idx = df_t.loc[valid_all].index[df_t.loc[valid_all, "PAM50"].isin(["Luminal A", "Luminal B", "Basal-like"])]
            lum_idx = df_t.loc[lb_idx].index[df_t.loc[lb_idx, "PAM50"].isin(["Luminal A", "Luminal B"])]
            bas_idx = df_t.loc[lb_idx].index[df_t.loc[lb_idx, "PAM50"] == "Basal-like"]
            _, p_lb_unadj = stats.mannwhitneyu(g_vals.loc[lum_idx], g_vals.loc[bas_idx], alternative="two-sided")

            # Purity-adjusted OLS: beta ~ is_luminal + PTPRC + q_T_cells_CD8
            adj_df = pd.DataFrame({
                "y": g_vals.loc[lb_idx],
                "is_luminal": df_t.loc[lb_idx, "is_luminal"],
                "PTPRC": df_t.loc[lb_idx, "PTPRC"],
                "q_CD8": df_t.loc[lb_idx, "q_T_cells_CD8"],
            }).dropna()
            X_ols = sm.add_constant(adj_df[["is_luminal", "PTPRC", "q_CD8"]])
            mod = sm.OLS(adj_df["y"], X_ols).fit()
            ci_ols = mod.conf_int().loc["is_luminal"]

            meth_full_rows.append({
                "gene": g,
                "probe_window": wname,
                "n_probes_annotated": len(probe_windows[g][wname]),
                "n_probes_in_matrix": len(p_avail),
                "n_luminal_unadj": int(len(lum_idx)),
                "n_basal_unadj": int(len(bas_idx)),
                "mean_beta_luminal": float(g_vals.loc[lum_idx].mean()),
                "mean_beta_basal": float(g_vals.loc[bas_idx].mean()),
                "diff_beta_lum_minus_basal": float(g_vals.loc[lum_idx].mean() - g_vals.loc[bas_idx].mean()),
                "p_lum_vs_basal_unadj_mwu": float(p_lb_unadj),
                "n_ols_adj": int(len(adj_df)),
                "ols_beta_luminal_adj_immune": float(mod.params["is_luminal"]),
                "ols_se_luminal_adj_immune": float(mod.bse["is_luminal"]),
                "ols_ci_95_low": float(ci_ols[0]),
                "ols_ci_95_high": float(ci_ols[1]),
                "ols_t_luminal_adj_immune": float(mod.tvalues["is_luminal"]),
                "ols_p_luminal_adj_immune": float(mod.pvalues["is_luminal"]),
                "n_rna_meth_cor": int(len(valid_all)),
                "rho_meth_vs_expr": float(rho_expr),
                "p_meth_vs_expr": float(p_expr),
            })

    meth_full_df = pd.DataFrame(meth_full_rows)
    for wname in ["promoter_TSS1500_to_500", "all_gene_annotated"]:
        m_w = meth_full_df["probe_window"] == wname
        meth_full_df.loc[m_w, "q_lum_vs_basal_unadj_bh"] = multipletests(meth_full_df.loc[m_w, "p_lum_vs_basal_unadj_mwu"], method="fdr_bh")[1]
        meth_full_df.loc[m_w, "ols_q_luminal_adj_bh"] = multipletests(meth_full_df.loc[m_w, "ols_p_luminal_adj_immune"], method="fdr_bh")[1]
    meth_full_df.to_csv(os.path.join(OUT, "tcga_app_methylation_full.csv"), index=False)
    df_t = df_t.join(meth_gene_df)

    # GISTIC2 CNV
    gistic = pd.read_csv(os.path.join(ROOT, "data/raw/TCGA_BRCA_GISTIC_thresholded.csv.gz"), index_col=0)
    cnv_genes = ["HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5", "HDAC1", "HDAC2", "HDAC3"]
    common_cnv = [s for s in df_t.index if s in gistic.columns]
    cnv_stats = {}
    for g in cnv_genes:
        if g in gistic.index:
            vals = gistic.loc[g, common_cnv]
            df_t.loc[common_cnv, f"cnv_{g}"] = vals.values
            lum = df_t.loc[common_cnv, "PAM50"].isin(["Luminal A", "Luminal B"])
            bas = df_t.loc[common_cnv, "PAM50"] == "Basal-like"
            cnv_stats[g] = {
                "loss_freq_all": float((vals < 0).mean()),
                "loss_freq_luminal": float((vals[lum] < 0).mean()),
                "loss_freq_basal": float((vals[bas] < 0).mean()),
                "gain_freq_luminal": float((vals[lum] > 0).mean()),
                "gain_freq_basal": float((vals[bas] > 0).mean()),
            }
    df_t.to_csv(os.path.join(OUT, "tcga_app_multiomics.csv"))

    # TCGA immune-purity-adjusted ESR1 regressions
    tcga_purity_adj = {}
    sub_p = df_t[["ESR1", "APP4", "HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5", "PTPRC", "q_T_cells_CD8"]].dropna()
    esr_genes = ["APP4", "HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5"]
    esr_ps = []
    for g in esr_genes:
        r_raw, p_raw = stats.spearmanr(sub_p["ESR1"], sub_p[g])
        X_ols = sm.add_constant(sub_p[["ESR1", "PTPRC", "q_T_cells_CD8"]])
        mod = sm.OLS(sub_p[g], X_ols).fit()
        ci_e = mod.conf_int().loc["ESR1"]
        esr_ps.append(float(mod.pvalues["ESR1"]))
        tcga_purity_adj[g] = {
            "n_samples": int(len(sub_p)),
            "spearman_raw": float(r_raw), "p_raw": float(p_raw),
            "ols_beta_ESR1_adj_immune": float(mod.params["ESR1"]),
            "ols_se_ESR1_adj_immune": float(mod.bse["ESR1"]),
            "ols_ci_95_low": float(ci_e[0]), "ols_ci_95_high": float(ci_e[1]),
            "ols_t_ESR1_adj_immune": float(mod.tvalues["ESR1"]),
            "ols_p_ESR1_adj_immune": float(mod.pvalues["ESR1"]),
        }
    for g, qv in zip(esr_genes, multipletests(esr_ps, method="fdr_bh")[1]):
        tcga_purity_adj[g]["ols_q_ESR1_adj_bh"] = float(qv)

    # SCAN-B unadjusted Spearman validation
    scan_expr_path = os.path.join(ROOT, "data/raw/geo/GSE96058_gene_expression_transformed.csv.gz")
    want_scan = set(APP4 + ["NLRC5", "STAT1", "ESR1", "HDAC1", "HDAC2", "HDAC3"])
    scan_rows = {}
    with gzip.open(scan_expr_path, "rt") as f:
        hdr = [x.strip('"') for x in f.readline().strip().split(",")]
        for line in f:
            first_comma = line.find(",")
            gene_sym = line[:first_comma].strip('"')
            if gene_sym in want_scan:
                vals = [float(x) for x in line[first_comma + 1:].strip().split(",")]
                scan_rows[gene_sym] = vals
    scan_g = pd.DataFrame(scan_rows, index=hdr[1:])
    scan_g["APP4"] = scan_g[APP4].mean(axis=1)
    scanb_corrs = {}
    sc_ps = []
    sc_genes = ["APP4", "HLA-A", "B2M", "TAP1", "PSMB8", "NLRC5", "HDAC2"]
    for g in sc_genes:
        r_s, p_s = stats.spearmanr(scan_g["ESR1"], scan_g[g])
        sc_ps.append(float(p_s))
        scanb_corrs[g] = {"rho_ESR1_unadjusted": float(r_s), "p_ESR1_unadjusted": float(p_s)}
    for g, qv in zip(sc_genes, multipletests(sc_ps, method="fdr_bh")[1]):
        scanb_corrs[g]["q_bh"] = float(qv)

    out_summary = {
        "tcga_n_tumor": int(len(df_t)),
        "tcga_n_normal": int(len(df_n)),
        "tcga_luminal_vs_basal_APP4": {
            "lumA_mean": float(df_t.loc[df_t["PAM50"] == "Luminal A", "APP4"].mean()),
            "lumB_mean": float(df_t.loc[df_t["PAM50"] == "Luminal B", "APP4"].mean()),
            "basal_mean": float(df_t.loc[df_t["PAM50"] == "Basal-like", "APP4"].mean()),
            "normal_mean": float(df_n["APP4"].mean()),
            "p_lumA_vs_basal": float(stats.mannwhitneyu(
                df_t.loc[df_t["PAM50"] == "Luminal A", "APP4"],
                df_t.loc[df_t["PAM50"] == "Basal-like", "APP4"]
            )[1]),
        },
        "tcga_purity_adjusted_ESR1": tcga_purity_adj,
        "tcga_methylation_summary": meth_full_rows,
        "tcga_cnv": cnv_stats,
        "scanb_n": int(len(scan_g)),
        "scanb_esr1_correlations_unadjusted": scanb_corrs,
    }
    json.dump(out_summary, open(os.path.join(OUT, "tcga_scanb_app_stats.json"), "w"), indent=2)
    print("\nTCGA Methylation Promoter vs All-Gene Adjusted Summary:")
    print(meth_full_df[["gene", "probe_window", "n_probes_in_matrix", "n_ols_adj", "ols_beta_luminal_adj_immune", "ols_p_luminal_adj_immune", "ols_q_luminal_adj_bh"]].to_string(index=False))


if __name__ == "__main__":
    analyze_wu_epithelial()
    analyze_pal_epithelial()
    analyze_tcga_scanb_multiomics()
    print("\n=== Stage 1 Complete ===")
