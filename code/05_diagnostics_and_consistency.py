#!/usr/bin/env python3
"""Stage 5: Cross-model diagnostics on common inputs (450-cell
Core Pool & 1,000-cell sensitivity), identical 3-covariate OLS residualization,
4 trivial non-model baselines, same-outcome |z| empirical alignment, and
pairing-aware / independent-donor cross-cohort meta-analysis + Bootstrap 95% CIs.

Outputs under results/stage5_diagnostics/:
  - inductive_bias_summary.json
  - cross_method_common450_and_1000.csv
  - simple_baselines_comparison.csv
  - same_outcome_crispr_alignment.csv
  - del_HDAC2_bias_table.csv
  - uncertainty_meta_and_ci.csv
  - uncertainty_meta_summary.json
"""
import json
import os
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import statsmodels.api as sm
from scipy import stats
from scipy.io import mmread
from statsmodels.stats.multitest import multipletests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ST1 = os.path.join(ROOT, "results/stage1")
GF_DIR = os.path.join(ROOT, "results/stage2_geneformer")
ST_DIR = os.path.join(ROOT, "results/stage3_sctenifold")
L4_DIR = os.path.join(ROOT, "results/stage4_lincs")
OUT = os.path.join(ROOT, "results/stage5_diagnostics")
os.makedirs(OUT, exist_ok=True)

APP4 = ["HLA-A", "B2M", "TAP1", "PSMB8"]
HK4 = ["ACTB", "GAPDH", "RPLP0", "HPRT1"]
TRACK_COMP = ["HLA-A", "B2M", "TAP1", "PSMB8", "MT-CO2"]
PERTS_13 = [
    "del_HDAC1", "del_HDAC2", "del_HDAC3", "del_HDAC1_HDAC2", "del_HDAC1_HDAC2_HDAC3",
    "del_JAK1", "del_JAK2", "del_JAK1_JAK2", "del_STAT1", "del_ESR1",
    "oe_STAT1", "oe_IRF1", "oe_NLRC5",
]
PERTS = [
    ("del_HDAC1", ["HDAC1"]),
    ("del_HDAC2", ["HDAC2"]),
    ("del_HDAC3", ["HDAC3"]),
    ("del_HDAC1_HDAC2", ["HDAC1", "HDAC2"]),
    ("del_HDAC1_HDAC2_HDAC3", ["HDAC1", "HDAC2", "HDAC3"]),
    ("del_JAK1", ["JAK1"]),
    ("del_JAK2", ["JAK2"]),
    ("del_JAK1_JAK2", ["JAK1", "JAK2"]),
    ("del_STAT1", ["STAT1"]),
    ("del_ESR1", ["ESR1"]),
]


def _meta_dl(effects, variances):
    y = np.asarray(effects, float)
    v = np.asarray(variances, float)
    w = 1.0 / v
    fe = float(np.sum(w * y) / np.sum(w))
    se_fe = float(np.sqrt(1.0 / np.sum(w)))
    Q = float(np.sum(w * (y - fe) ** 2))
    df = len(y) - 1
    p_Q = float(1.0 - stats.chi2.cdf(Q, df)) if df > 0 else 1.0
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if df > 0 else 0.0
    I2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 and df > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    z_re = re / se_re
    p_re = float(2.0 * stats.norm.sf(abs(z_re)))
    return {
        "fe_est": fe, "fe_ci_lo": fe - 1.96 * se_fe, "fe_ci_hi": fe + 1.96 * se_fe,
        "re_est": re, "re_se": se_re, "re_ci_lo": re - 1.96 * se_re, "re_ci_hi": re + 1.96 * se_re,
        "z_re": float(z_re), "p_re": p_re, "Q": Q, "p_Q": p_Q, "I2_pct": float(I2), "tau2": float(tau2),
    }


def _hedges_g(x1, x0):
    x1, x0 = np.asarray(x1, float), np.asarray(x0, float)
    n1, n0 = len(x1), len(x0)
    s1, s0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
    sp = np.sqrt(((n1 - 1) * s1 + (n0 - 1) * s0) / (n1 + n0 - 2))
    d = (np.mean(x1) - np.mean(x0)) / sp
    df = n1 + n0 - 2
    J = 1.0 - 3.0 / (4.0 * df - 1.0)
    g = J * d
    var_g = (n1 + n0) / (n1 * n0) + (g ** 2) / (2.0 * (n1 + n0))
    return float(g), float(var_g)


def _boot_diff(a, b, rng, B=1000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = float(np.mean(a) - np.mean(b))
    ia = rng.integers(0, len(a), size=(B, len(a)))
    ib = rng.integers(0, len(b), size=(B, len(b)))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _boot_spearman(x, y, rng, B=1000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = float(stats.spearmanr(x, y).statistic)
    n = len(x)
    vals = np.empty(B)
    for k in range(B):
        idx = rng.integers(0, n, size=n)
        vals[k] = stats.spearmanr(x[idx], y[idx]).statistic
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _coexpr_baseline(E_core_df, targets, sh_genes):
    """Mean absolute Spearman correlation across the 450 Core Pool cells between target(s) and shared genes."""
    cols = []
    for t in targets:
        if t in E_core_df.columns:
            tv = E_core_df[t].values
            rs = np.array([abs(stats.spearmanr(tv, E_core_df[g].values).statistic) if E_core_df[g].std() > 0 else 0.0 for g in sh_genes])
            cols.append(np.nan_to_num(rs, nan=0.0))
    return pd.Series(np.mean(cols, axis=0), index=sh_genes)


def _patient_balanced_subsample(indices, pats_arr, max_n, rng):
    """Deterministic round-robin donor-balanced subsample matching Stage 2."""
    if len(indices) <= max_n:
        return list(indices)
    by_pat = {}
    for idx in indices:
        by_pat.setdefault(pats_arr[idx], []).append(idx)
    for p in by_pat:
        rng.shuffle(by_pat[p])
    chosen, pat_keys = [], sorted(by_pat.keys())
    pos = {p: 0 for p in pat_keys}
    while len(chosen) < max_n:
        progressed = False
        for p in pat_keys:
            if pos[p] < len(by_pat[p]) and len(chosen) < max_n:
                chosen.append(by_pat[p][pos[p]])
                pos[p] += 1
                progressed = True
        if not progressed:
            break
    return sorted(chosen)


def _compute_secondary_pool_covs(X, genes, barcodes, meta, seed=20261119):
    """Compute exact pool-specific mean expression and detection rate for del_JAK2 and del_JAK1_JAK2 secondary pools."""
    rng = np.random.default_rng(seed)
    g2i = {g: i for i, g in enumerate(genes)}
    lib_total = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    lib_total[lib_total == 0] = 1.0
    ct_series = meta["celltype_major"].reindex(barcodes).values
    st_series = meta["subtype"].reindex(barcodes).values
    pat_series = meta["orig.ident"].reindex(barcodes).values

    col_hla = X[:, g2i["HLA-A"]].toarray().ravel() > 0
    col_b2m = X[:, g2i["B2M"]].toarray().ravel() > 0
    col_psmb8 = X[:, g2i["PSMB8"]].toarray().ravel() > 0

    _patient_balanced_subsample(np.where((ct_series == "Normal Epithelial") & col_hla & col_b2m)[0], pat_series, 200, rng)
    _patient_balanced_subsample(np.where((ct_series == "Cancer Epithelial") & (st_series == "TNBC") & col_hla & col_b2m & col_psmb8)[0], pat_series, 200, rng)
    er_all_idx = np.where((ct_series == "Cancer Epithelial") & (st_series == "ER+"))[0]
    er_elig = er_all_idx[col_hla[er_all_idx] & col_b2m[er_all_idx]]
    for p in sorted(pd.unique(pat_series[er_elig])):
        p_idx = er_elig[pat_series[er_elig] == p]
        rng.choice(p_idx, size=min(50, len(p_idx)), replace=False)

    Xer = X[er_all_idx, :]
    sec_covs = {}
    for pname, req, nmax in [("del_JAK2", ["JAK2", "HLA-A", "B2M"], 200), ("del_JAK1_JAK2", ["JAK1", "JAK2", "HLA-A", "B2M"], 180)]:
        m_s = np.ones(len(er_all_idx), dtype=bool)
        for g in req:
            m_s &= (Xer[:, g2i[g]].toarray().ravel() > 0)
        sel = sorted(_patient_balanced_subsample(er_all_idx[m_s], pat_series, nmax, rng))
        Xs = X[sel, :]
        Xcp = sp.diags(1e4 / lib_total[sel]) @ Xs
        Xcp.data = np.log1p(Xcp.data)
        me_s = pd.Series(np.asarray(Xcp.mean(axis=0)).ravel(), index=genes)
        dr_s = pd.Series(np.asarray((Xs > 0).mean(axis=0)).ravel(), index=genes)
        sec_covs[pname] = (me_s, dr_s)
    return sec_covs


def run_inductive_bias_diagnostics():
    WU = os.path.join(ROOT, "data/processed/scrna_wu/Wu_etal_2021_BRCA_scRNASeq")
    meta = pd.read_csv(os.path.join(WU, "metadata.csv"), index_col=0)
    genes = [l.strip() for l in open(os.path.join(WU, "count_matrix_genes.tsv"))]
    barcodes = [l.strip() for l in open(os.path.join(WU, "count_matrix_barcodes.tsv"))]
    X = mmread(os.path.join(WU, "count_matrix_sparse.mtx")).T.tocsr()

    # Baseline stats on ALL ER+ cells AND on the exact 450-cell Core Pool
    er_idx = [i for i, b in enumerate(barcodes)
              if b in meta.index and meta.loc[b, "celltype_major"] == "Cancer Epithelial"
              and meta.loc[b, "subtype"] == "ER+"]
    Xer = X[er_idx, :]
    lib_er = np.asarray(Xer.sum(axis=1)).ravel().astype(np.float64)
    lib_er[lib_er == 0] = 1.0
    X_cp10k = sp.diags(1e4 / lib_er) @ Xer
    X_cp10k.data = np.log1p(X_cp10k.data)
    mean_expr_all = pd.Series(np.asarray(X_cp10k.mean(axis=0)).ravel(), index=genes)
    det_rate_all = pd.Series(np.asarray((Xer > 0).mean(axis=0)).ravel(), index=genes)

    core_df = pd.read_csv(os.path.join(GF_DIR, "er_core_pool_cells.csv"))
    core_idx = core_df["mtx_idx"].values
    X_core = X[core_idx, :]
    lib_c = np.asarray(X_core.sum(axis=1)).ravel().astype(np.float64)
    lib_c[lib_c == 0] = 1.0
    Xc_cp10k = sp.diags(1e4 / lib_c) @ X_core
    Xc_cp10k.data = np.log1p(Xc_cp10k.data)
    mean_expr_core = pd.Series(np.asarray(Xc_cp10k.mean(axis=0)).ravel(), index=genes)
    det_rate_core = pd.Series(np.asarray((X_core > 0).mean(axis=0)).ravel(), index=genes)

    # Denoised GRNs: 1,000-cell primary AND 450-cell common-input
    W_1000 = np.load(os.path.join(ST_DIR, "st_grn_denoised.npy"))
    gn_1000 = np.load(os.path.join(ST_DIR, "st_gene_names.npy"), allow_pickle=True)
    deg_1000 = pd.Series(np.abs(W_1000).sum(axis=1), index=gn_1000)

    W_450 = np.load(os.path.join(ST_DIR, "st_core450_grn_denoised.npy"))
    gn_450 = np.load(os.path.join(ST_DIR, "st_core450_gene_names.npy"), allow_pickle=True)
    deg_450 = pd.Series(np.abs(W_450).sum(axis=1), index=gn_450)

    # Dense matrix for the 450 Core Pool over gn_450 for fast co-expression baseline
    g2i = {g: i for i, g in enumerate(genes)}
    g450_idx = [g2i[g] for g in gn_450]
    E_core_df = pd.DataFrame(Xc_cp10k[:, g450_idx].toarray(), columns=gn_450)

    diag_rows = []
    base_rows = []
    comp_rows = []
    per_ko_dir = os.path.join(OUT, "per_ko_bias_tables")
    os.makedirs(per_ko_dir, exist_ok=True)
    for pname, targets in PERTS:
        gf = pd.read_csv(os.path.join(GF_DIR, f"gf_{pname}_gene_shifts.csv")).set_index("gene")
        st_1000 = pd.read_csv(os.path.join(ST_DIR, f"st_{pname}_gene_shifts.csv")).set_index("gene")
        st_450 = pd.read_csv(os.path.join(ST_DIR, f"st_core450_{pname}_gene_shifts.csv")).set_index("gene")

        # 1. Common 450-cell Core Pool comparison (identical cells, identical 3-covariate residualization)
        sh_450 = gf.index.intersection(st_450.index).intersection(deg_450.index)
        gf_v4 = gf.loc[sh_450, "mean_shift"]
        st_v4 = st_450.loc[sh_450, "displacement"]
        me_4 = mean_expr_core.loc[sh_450]
        dr_4 = det_rate_core.loc[sh_450]
        dg_4 = deg_450.loc[sh_450]

        r_gf_expr4, _ = stats.spearmanr(gf_v4, me_4)
        r_gf_det4, _ = stats.spearmanr(gf_v4, dr_4)
        r_st_deg4, _ = stats.spearmanr(st_v4, dg_4)
        r_st_expr4, _ = stats.spearmanr(st_v4, me_4)
        r_raw4, p_raw4 = stats.spearmanr(gf_v4, st_v4)

        X_3cov = sm.add_constant(np.column_stack([
            np.log10(me_4.values + 1e-4), dr_4.values, np.log10(dg_4.values + 1e-4)
        ]))
        gf_res4_3c = sm.OLS(np.log10(gf_v4.values + 1e-8), X_3cov).fit().resid
        st_res4_3c = sm.OLS(np.log10(st_v4.values + 1e-9), X_3cov).fit().resid
        r_res4_3c, p_res4_3c = stats.spearmanr(gf_res4_3c, st_res4_3c)

        # 2-covariate sensitivity on 450
        gf_res4_2c = sm.OLS(np.log10(gf_v4.values + 1e-8), sm.add_constant(np.column_stack([np.log10(me_4.values + 1e-4), dr_4.values]))).fit().resid
        st_res4_2c = sm.OLS(np.log10(st_v4.values + 1e-9), sm.add_constant(np.column_stack([np.log10(dg_4.values + 1e-4), np.log10(me_4.values + 1e-4)]))).fit().resid
        r_res4_2c, p_res4_2c = stats.spearmanr(gf_res4_2c, st_res4_2c)

        res4_df = pd.DataFrame({"gf_resid": gf_res4_3c, "st_resid": st_res4_3c}, index=sh_450)
        a4_450 = [g for g in APP4 if g in res4_df.index]
        app4_gf_res4 = float(res4_df["gf_resid"].rank(pct=True).loc[a4_450].mean())
        app4_st_res4 = float(res4_df["st_resid"].rank(pct=True).loc[a4_450].mean())

        # 2. Primary 1,000-cell scTenifoldKnk vs Geneformer comparison (identical 3-covariate residualization)
        sh_1000 = gf.index.intersection(st_1000.index).intersection(deg_1000.index)
        gf_v1 = gf.loc[sh_1000, "mean_shift"]
        st_v1 = st_1000.loc[sh_1000, "displacement"]
        me_1 = mean_expr_all.loc[sh_1000]
        dr_1 = det_rate_all.loc[sh_1000]
        dg_1 = deg_1000.loc[sh_1000]

        r_gf_expr1, _ = stats.spearmanr(gf_v1, me_1)
        r_gf_det1, _ = stats.spearmanr(gf_v1, dr_1)
        r_st_deg1, _ = stats.spearmanr(st_v1, dg_1)
        r_raw1, p_raw1 = stats.spearmanr(gf_v1, st_v1)

        X_3cov_1 = sm.add_constant(np.column_stack([
            np.log10(me_1.values + 1e-4), dr_1.values, np.log10(dg_1.values + 1e-4)
        ]))
        gf_res1_3c = sm.OLS(np.log10(gf_v1.values + 1e-8), X_3cov_1).fit().resid
        st_res1_3c = sm.OLS(np.log10(st_v1.values + 1e-9), X_3cov_1).fit().resid
        r_res1_3c, p_res1_3c = stats.spearmanr(gf_res1_3c, st_res1_3c)

        gf_res1_2c = sm.OLS(np.log10(gf_v1.values + 1e-8), sm.add_constant(np.column_stack([np.log10(me_1.values + 1e-4), dr_1.values]))).fit().resid
        st_res1_2c = sm.OLS(np.log10(st_v1.values + 1e-9), sm.add_constant(np.column_stack([np.log10(dg_1.values + 1e-4), np.log10(me_1.values + 1e-4)]))).fit().resid
        r_res1_2c, _ = stats.spearmanr(gf_res1_2c, st_res1_2c)

        diag_rows.append({
            "pert": pname,
            "n_shared_450": int(len(sh_450)),
            "rho_GF_vs_expr_core450": float(r_gf_expr4),
            "rho_GF_vs_det_core450": float(r_gf_det4),
            "rho_ST450_vs_outdeg": float(r_st_deg4),
            "rho_ST450_vs_expr": float(r_st_expr4),
            "rho_cross_raw_core450": float(r_raw4),
            "p_cross_raw_core450": float(p_raw4),
            "rho_cross_resid_3cov_core450": float(r_res4_3c),
            "p_cross_resid_3cov_core450": float(p_res4_3c),
            "rho_cross_resid_2cov_core450": float(r_res4_2c),
            "APP4_gf_resid_3cov_pct": app4_gf_res4,
            "APP4_st450_resid_3cov_pct": app4_st_res4,
            "n_shared_1000": int(len(sh_1000)),
            "rho_GF_vs_expr_allER": float(r_gf_expr1),
            "rho_ST1000_vs_outdeg": float(r_st_deg1),
            "rho_cross_raw_1000": float(r_raw1),
            "p_cross_raw_1000": float(p_raw1),
            "rho_cross_resid_3cov_1000": float(r_res1_3c),
            "p_cross_resid_3cov_1000": float(p_res1_3c),
            "rho_cross_resid_2cov_1000": float(r_res1_2c),
        })

        # 3. Simple non-model baselines on common 450-cell shared universe
        coex_s = _coexpr_baseline(E_core_df, targets, sh_450)
        for bname, bvals in [
            ("neg_mean_expr", -me_4.values),
            ("neg_det_rate", -dr_4.values),
            ("grn_out_deg", dg_4.values),
            ("abs_coexpression", coex_s.values),
        ]:
            rg, pg = stats.spearmanr(gf_v4.values, bvals)
            rs, ps = stats.spearmanr(st_v4.values, bvals)
            base_rows.append({
                "pert": pname, "baseline": bname, "n_shared": int(len(sh_450)),
                "rho_vs_Geneformer": float(rg), "p_vs_Geneformer": float(pg),
                "rho_vs_scTenifold450": float(rs), "p_vs_scTenifold450": float(ps),
            })

        gf_raw_pct4 = gf_v4.rank(pct=True)
        gf_res_pct4 = res4_df["gf_resid"].rank(pct=True)
        st_raw_pct4 = st_v4.rank(pct=True)
        st_res_pct4 = res4_df["st_resid"].rank(pct=True)

        per_ko_tbl = pd.DataFrame({
            "gene": sh_450,
            "mean_expr_core450": me_4.values,
            "det_rate_core450": np.minimum(dr_4.values, 1.0),
            "grn_abs_deg_core450": dg_4.values,
            "gf_shift": gf_v4.values,
            "gf_raw_pct": gf_raw_pct4.values,
            "gf_resid_3cov": gf_res4_3c,
            "gf_resid_3cov_pct": gf_res_pct4.values,
            "st450_disp": st_v4.values,
            "st450_raw_pct": st_raw_pct4.values,
            "st450_resid_3cov": st_res4_3c,
            "st450_resid_3cov_pct": st_res_pct4.values,
            "abs_coexpr_target": coex_s.values,
        })
        per_ko_tbl.to_csv(os.path.join(per_ko_dir, f"{pname}_bias_table.csv"), index=False)

        for g_comp in ["HLA-A", "B2M", "TAP1", "PSMB8", "MT-CO2"]:
            if g_comp in res4_df.index:
                comp_rows.append({
                    "pert": pname,
                    "gene_or_band": g_comp,
                    "n_genes_in_band": 1,
                    "core450_det_rate": float(min(1.0, dr_4.loc[g_comp])),
                    "core450_mean_expr": float(me_4.loc[g_comp]),
                    "gf_raw_pct_450": float(gf_raw_pct4.loc[g_comp]),
                    "gf_resid_3cov_pct_450": float(gf_res_pct4.loc[g_comp]),
                    "st450_resid_3cov_pct_450": float(st_res_pct4.loc[g_comp]),
                })

        band_idx = dr_4.index[(dr_4 >= 0.90) & (dr_4 < 1.0 - 1e-9)]
        comp_rows.append({
            "pert": pname,
            "gene_or_band": "det_90_to_99.9_band_mean",
            "n_genes_in_band": int(len(band_idx)),
            "core450_det_rate": float(np.minimum(dr_4.loc[band_idx].values, 1.0).mean()),
            "core450_mean_expr": float(me_4.loc[band_idx].mean()),
            "gf_raw_pct_450": float(gf_raw_pct4.loc[band_idx].mean()),
            "gf_resid_3cov_pct_450": float(gf_res_pct4.loc[band_idx].mean()),
            "st450_resid_3cov_pct_450": float(st_res_pct4.loc[band_idx].mean()),
        })

        if pname == "del_HDAC2":
            tbl = pd.DataFrame({
                "gene": sh_450,
                "mean_expr_core450": me_4.values, "det_rate_core450": dr_4.values,
                "grn_abs_deg_core450": dg_4.values,
                "gf_shift": gf_v4.values, "gf_resid_3cov": gf_res4_3c,
                "st450_disp": st_v4.values, "st450_resid_3cov": st_res4_3c,
                "abs_coexpr_HDAC2": coex_s.values,
            })
            tbl.to_csv(os.path.join(OUT, "del_HDAC2_bias_table.csv"), index=False)

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(os.path.join(OUT, "cross_method_common450_and_1000.csv"), index=False)
    base_df = pd.DataFrame(base_rows)
    base_df.to_csv(os.path.join(OUT, "simple_baselines_comparison.csv"), index=False)
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(OUT, "residualized_component_breakdown.csv"), index=False)

    # === 4. Fair Same-Outcome |z| vs |z| Alignment (All Shared 1,550 + Direct Landmarks 208-209 + 104-Pair Cross-KO Null) ===
    gi = pd.read_csv(os.path.join(ROOT, "data/raw/mr/gene_info.txt.gz"), sep="\t")
    sig = pd.read_csv(os.path.join(ROOT, "data/raw/mr/sig_info.txt.gz"), sep="\t", low_memory=False)
    id2sym = dict(zip(gi["pr_gene_id"].astype(int), gi["pr_gene_symbol"]))
    lm_syms = set(gi.loc[gi["pr_is_lm"] == 1, "pr_gene_symbol"])
    xpr = sig[sig["cell_id"].str.startswith("MCF7", na=False) & (sig["pert_type"] == "trt_xpr")]
    mcf_cp = sig[(sig["cell_id"] == "MCF7") & (sig["pert_type"] == "trt_cp")]

    align_rows = []
    with h5py.File(os.path.join(ROOT, "data/raw/mr/GSE70138_level5.gctx"), "r") as f:
        row_ids = np.array([int(x) for x in f["/0/META/ROW/id"][:]])
        col_ids = [c.decode() if isinstance(c, bytes) else str(c) for c in f["/0/META/COL/id"][:]]
        col_map = {c: i for i, c in enumerate(col_ids)}
        row_syms = [id2sym.get(g, str(g)) for g in row_ids]
        mat = f["/0/DATA/0/matrix"]

        # Load Romidepsin & Ruxolitinib full 12,328-gene profiles
        drug_vecs = {}
        for dg in ["romidepsin", "dacinostat", "JNJ-26481585", "ruxolitinib"]:
            sids = mcf_cp.loc[mcf_cp["pert_iname"].str.lower() == dg.lower(), "sig_id"].tolist()
            cidx = sorted([col_map[s] for s in sids if s in col_map])
            drug_vecs[dg] = pd.Series(mat[cidx, :].mean(axis=0), index=row_syms).groupby(level=0).mean()

        # Preload MCF7.101 and MCF7.311 profiles across all 53 CRISPR targets for 104-pair cross-KO empirical null
        genes53 = sorted(xpr["pert_iname"].unique().tolist())
        m101, m311 = {}, {}
        for g53 in genes53:
            s101 = sorted([col_map[s] for s in xpr.loc[(xpr["pert_iname"] == g53) & (xpr["cell_id"] == "MCF7.101"), "sig_id"] if s in col_map])
            s311 = sorted([col_map[s] for s in xpr.loc[(xpr["pert_iname"] == g53) & (xpr["cell_id"] == "MCF7.311"), "sig_id"] if s in col_map])
            if s101 and s311:
                m101[g53] = pd.Series(mat[s101, :].mean(axis=0), index=row_syms).groupby(level=0).mean()
                m311[g53] = pd.Series(mat[s311, :].mean(axis=0), index=row_syms).groupby(level=0).mean()

        for tg in ["HDAC1", "HDAC2", "HDAC3"]:
            sids = xpr.loc[xpr["pert_iname"] == tg, "sig_id"].tolist()
            cidx = sorted([col_map[s] for s in sids if s in col_map])
            cr_s = pd.Series(mat[cidx, :].mean(axis=0), index=row_syms).groupby(level=0).mean()
            cr_101 = m101[tg]
            cr_311 = m311[tg]

            gf = pd.read_csv(os.path.join(GF_DIR, f"gf_del_{tg}_gene_shifts.csv")).set_index("gene")
            st4 = pd.read_csv(os.path.join(ST_DIR, f"st_core450_del_{tg}_gene_shifts.csv")).set_index("gene")
            st1 = pd.read_csv(os.path.join(ST_DIR, f"st_del_{tg}_gene_shifts.csv")).set_index("gene")

            # Exact common universe shared across GF, ST450, ST1000, and L1000 (plus direct-landmark subset)
            sh_u_all = gf.index.intersection(st4.index).intersection(st1.index).intersection(cr_s.index).intersection(deg_450.index)
            sh_u_lm = sh_u_all.intersection(pd.Index(sorted(lm_syms)))

            for univ_label, sh_u in [("shared_universe", sh_u_all), ("shared_landmarks", sh_u_lm)]:
                cr_abs = cr_s.loc[sh_u].abs().values

                # Paired-sgRNA cross-subline replicate (MCF7.101 vs MCF7.311) calibrated against 104 unrelated cross-KO pairs
                r_rep, p_rep_rho0 = stats.spearmanr(cr_101.loc[sh_u].abs().values, cr_311.loc[sh_u].abs().values)
                c1 = [stats.spearmanr(cr_101.loc[sh_u].abs().values, m311[og].loc[sh_u].abs().values).statistic for og in genes53 if og != tg and og in m311]
                c2 = [stats.spearmanr(m101[og].loc[sh_u].abs().values, cr_311.loc[sh_u].abs().values).statistic for og in genes53 if og != tg and og in m101]
                cb = c1 + c2
                cross_ko_med = float(np.median(cb))
                cross_ko_p95 = float(np.percentile(cb, 95))
                exceed_cross = int(sum(r >= r_rep for r in cb))
                emp_p_cross = float((1 + exceed_cross) / (1 + len(cb)))

                align_rows.append({
                    "crispr_target": tg, "method": "Paired-sgRNA cross-subline rep (|z|)",
                    "universe": univ_label, "n_genes": int(len(sh_u)), "comparison": "subline_replicate_vs_104_crossKO_null",
                    "spearman_rho": float(r_rep), "p_value": float(p_rep_rho0),
                    "emp_p_vs_104_crossKO_null": emp_p_cross,
                    "cross_ko_null_median": cross_ko_med, "cross_ko_null_p95": cross_ko_p95,
                })
                align_rows.append({
                    "crispr_target": tg, "method": "Cross-KO null median (104 pairs, |z|)",
                    "universe": univ_label, "n_genes": int(len(sh_u)), "comparison": "unrelated_KO_cross_subline_null",
                    "spearman_rho": cross_ko_med, "p_value": np.nan,
                    "emp_p_vs_104_crossKO_null": np.nan,
                    "cross_ko_null_median": cross_ko_med, "cross_ko_null_p95": cross_ko_p95,
                })

                X_u = sm.add_constant(np.column_stack([
                    np.log10(mean_expr_core.loc[sh_u].values + 1e-4),
                    det_rate_core.loc[sh_u].values,
                    np.log10(deg_450.loc[sh_u].values + 1e-4),
                ]))
                gf_raw = gf.loc[sh_u, "mean_shift"].values
                gf_res = sm.OLS(np.log10(gf_raw + 1e-8), X_u).fit().resid
                st4_raw = st4.loc[sh_u, "displacement"].values
                st4_res = sm.OLS(np.log10(st4_raw + 1e-9), X_u).fit().resid
                st1_raw = st1.loc[sh_u, "displacement"].values
                st1_res = sm.OLS(np.log10(st1_raw + 1e-9), X_u).fit().resid
                coex_u = _coexpr_baseline(E_core_df, [tg], sh_u).values

                candidates = [
                    ("Geneformer-V2 (raw)", gf_raw, univ_label, "|z|_vs_|z|"),
                    ("Geneformer-V2 (3-cov resid)", gf_res, univ_label, "|z|_vs_|z|"),
                    ("scTenifoldKnk-450 (raw)", st4_raw, univ_label, "|z|_vs_|z|"),
                    ("scTenifoldKnk-450 (3-cov resid)", st4_res, univ_label, "|z|_vs_|z|"),
                    ("scTenifoldKnk-1000 (raw)", st1_raw, univ_label, "|z|_vs_|z|"),
                    ("scTenifoldKnk-1000 (3-cov resid)", st1_res, univ_label, "|z|_vs_|z|"),
                    ("Baseline: -mean_expr", -mean_expr_core.loc[sh_u].values, univ_label, "|z|_vs_|z|"),
                    ("Baseline: grn_out_deg", deg_450.loc[sh_u].values, univ_label, "|z|_vs_|z|"),
                    ("Baseline: |co-expression|", coex_u, univ_label, "|z|_vs_|z|"),
                    ("Empirical Romidepsin (|z|)", drug_vecs["romidepsin"].loc[sh_u].abs().values, univ_label, "|z|_vs_|z|"),
                    ("Empirical Ruxolitinib (|z|)", drug_vecs["ruxolitinib"].loc[sh_u].abs().values, univ_label, "|z|_vs_|z|"),
                ]
                for mname, vec, univ, comp_type in candidates:
                    rv, pv = stats.spearmanr(vec, cr_abs)
                    emp_p_cand = float((1 + sum(r >= rv for r in cb)) / (1 + len(cb)))
                    align_rows.append({
                        "crispr_target": tg, "method": mname, "universe": univ,
                        "n_genes": int(len(sh_u)), "comparison": comp_type,
                        "spearman_rho": float(rv), "p_value": float(pv),
                        "emp_p_vs_104_crossKO_null": emp_p_cand,
                        "cross_ko_null_median": cross_ko_med, "cross_ko_null_p95": cross_ko_p95,
                    })

            # Full 12,328-gene L1000 empirical drug comparisons (both |z| vs |z| and signed z vs z)
            sh_l = cr_s.index.intersection(drug_vecs["romidepsin"].index)
            for dg in ["romidepsin", "dacinostat", "JNJ-26481585", "ruxolitinib"]:
                r_a, p_a = stats.spearmanr(drug_vecs[dg].loc[sh_l].abs(), cr_s.loc[sh_l].abs())
                r_s, p_s = stats.spearmanr(drug_vecs[dg].loc[sh_l], cr_s.loc[sh_l])
                align_rows.append({
                    "crispr_target": tg, "method": f"Empirical {dg} (|z|)", "universe": "L1000_full",
                    "n_genes": int(len(sh_l)), "comparison": "|z|_vs_|z|",
                    "spearman_rho": float(r_a), "p_value": float(p_a),
                    "emp_p_vs_104_crossKO_null": np.nan,
                    "cross_ko_null_median": np.nan, "cross_ko_null_p95": np.nan,
                })
                align_rows.append({
                    "crispr_target": tg, "method": f"Empirical {dg} (signed z)", "universe": "L1000_full",
                    "n_genes": int(len(sh_l)), "comparison": "signed_z_vs_signed_z",
                    "spearman_rho": float(r_s), "p_value": float(p_s),
                    "emp_p_vs_104_crossKO_null": np.nan,
                    "cross_ko_null_median": np.nan, "cross_ko_null_p95": np.nan,
                })

    align_df = pd.DataFrame(align_rows)
    align_df.to_csv(os.path.join(OUT, "same_outcome_crispr_alignment.csv"), index=False)

    ind_summary = {
        "common450_and_1000": diag_rows,
        "residualized_component_breakdown": comp_rows,
        "simple_baselines": base_rows,
        "same_outcome_crispr_alignment": align_rows,
    }
    json.dump(ind_summary, open(os.path.join(OUT, "inductive_bias_summary.json"), "w"), indent=2)
    print("\n=== Common 450-Cell vs 1,000-Cell Cross-Method & 3-Covariate Residualization ===")
    print(diag_df[["pert", "rho_GF_vs_expr_core450", "rho_ST450_vs_outdeg", "rho_cross_raw_core450", "rho_cross_resid_3cov_core450", "rho_cross_resid_3cov_1000"]].round(4).to_string(index=False))
    print("\n=== Same-Outcome |z| vs |z| Alignment on All Shared Universe (n=1,550) ===")
    print(align_df[align_df["universe"] == "shared_universe"].pivot(index="method", columns="crispr_target", values="spearman_rho").round(4))
    print("\n=== Same-Outcome |z| vs |z| Alignment on Direct Shared Landmarks (n=208-209) ===")
    print(align_df[align_df["universe"] == "shared_landmarks"].pivot(index="method", columns="crispr_target", values="spearman_rho").round(4))
    sec_covs = _compute_secondary_pool_covs(X, genes, barcodes, meta)
    return mean_expr_core, det_rate_core, deg_450, sec_covs


def _residualize_series(gser, me_ser, dr_ser, deg_ser):
    """Apply 3-cov OLS (log10 expr, det rate, log10 GRN |out-deg|) on GRN-shared genes, unresid GRN-shared rank, and 2-cov all-gene OLS."""
    sh3 = gser.index.intersection(deg_ser.index).intersection(me_ser.index)
    unres_pct3 = gser.loc[sh3].rank(pct=True) * 100.0
    X3 = sm.add_constant(np.column_stack([
        np.log10(me_ser.loc[sh3].values + 1e-4),
        dr_ser.loc[sh3].values,
        np.log10(deg_ser.loc[sh3].values + 1e-4),
    ]))
    r3 = pd.Series(sm.OLS(np.log10(gser.loc[sh3].values + 1e-8), X3).fit().resid, index=sh3)
    pct3 = r3.rank(pct=True) * 100.0

    sh2 = gser.index.intersection(me_ser.index)
    X2 = sm.add_constant(np.column_stack([
        np.log10(me_ser.loc[sh2].values + 1e-4),
        dr_ser.loc[sh2].values,
    ]))
    r2 = pd.Series(sm.OLS(np.log10(gser.loc[sh2].values + 1e-8), X2).fit().resid, index=sh2)
    pct2 = r2.rank(pct=True) * 100.0
    return pct3, pct2, unres_pct3


def run_stage2_residualized_null_calibration(mean_expr_core, det_rate_core, deg_450, sec_covs):
    """Calibrate residualized Geneformer-V2-104M APP4, HK4, and component percentiles against 275 matched nulls."""
    nv_dir = os.path.join(GF_DIR, "null_gene_vectors")
    oe_null_df = pd.read_csv(os.path.join(nv_dir, "OE_shared_null_gene_shifts.csv.gz"))

    cal_rows = []
    comp_null_rows = []
    run275_rows = []
    sec_rows = []

    for pname in PERTS_13:
        df = pd.read_csv(os.path.join(nv_dir, f"{pname}_cal_and_null_gene_shifts.csv.gz"))
        cal_df = df[df["run_type"] == "cal_target"]
        null_df = oe_null_df if pname.startswith("oe_") else df[df["run_type"] == "matched_null"]

        cal_ser = cal_df.set_index("gene")["mean_shift"]
        cal_raw_a4 = float((cal_df.set_index("gene")["raw_pct"] * 100.0).reindex(APP4).dropna().mean())
        cal_p3, cal_p2, cal_up3 = _residualize_series(cal_ser, mean_expr_core, det_rate_core, deg_450)
        cal_a4_3 = float(cal_p3.reindex(APP4).dropna().mean())
        cal_a4_u3 = float(cal_up3.reindex(APP4).dropna().mean())
        cal_hk_3 = float(cal_p3.reindex(HK4).dropna().mean())
        cal_a4_2 = float(cal_p2.reindex(APP4).dropna().mean())

        n_a4_3, n_a4_u3, n_hk_3, n_a4_2 = [], [], [], []
        n_comp = {g: [] for g in TRACK_COMP}
        n_comp_u = {g: [] for g in TRACK_COMP}
        for nidx, grp in null_df.groupby("null_idx"):
            gser = grp.set_index("gene")["mean_shift"]
            rlabel = str(grp["run_targets"].iloc[0])
            p3, p2, up3 = _residualize_series(gser, mean_expr_core, det_rate_core, deg_450)
            a4_3 = float(p3.reindex(APP4).dropna().mean())
            a4_u3 = float(up3.reindex(APP4).dropna().mean())
            hk_3 = float(p3.reindex(HK4).dropna().mean())
            a4_2 = float(p2.reindex(APP4).dropna().mean())
            n_a4_3.append(a4_3)
            n_a4_u3.append(a4_u3)
            n_hk_3.append(hk_3)
            n_a4_2.append(a4_2)
            for g in TRACK_COMP:
                if g in p3.index:
                    n_comp[g].append(float(p3[g]))
                    n_comp_u[g].append(float(up3[g]))
            if not pname.startswith("oe_") or pname == "oe_STAT1":
                run275_rows.append({
                    "target_pert": "OE_shared" if pname.startswith("oe_") else pname,
                    "null_idx": int(nidx),
                    "targets": rlabel,
                    "resid3_app4_pct": a4_3 / 100.0,
                    "resid3_hk4_pct": hk_3 / 100.0,
                    "resid3_HLA_A_pct": float(p3.get("HLA-A", np.nan)) / 100.0,
                    "resid3_B2M_pct": float(p3.get("B2M", np.nan)) / 100.0,
                    "resid3_TAP1_pct": float(p3.get("TAP1", np.nan)) / 100.0,
                    "resid3_PSMB8_pct": float(p3.get("PSMB8", np.nan)) / 100.0,
                    "resid2_app4_pct": a4_2 / 100.0,
                })

        n_arr3 = np.asarray(n_a4_3, float)
        n_arru3 = np.asarray(n_a4_u3, float)
        mu3, sd3 = float(np.mean(n_arr3)), float(np.std(n_arr3, ddof=1))
        k3 = int(np.sum(n_arr3 >= cal_a4_3))
        p3_emp = float((1 + k3) / (1 + len(n_arr3)))
        ku3 = int(np.sum(n_arru3 >= cal_a4_u3))
        pu3_emp = float((1 + ku3) / (1 + len(n_arru3)))
        kh3 = int(np.sum(np.asarray(n_hk_3) >= cal_hk_3))
        ph3 = float((1 + kh3) / (1 + len(n_hk_3)))
        k2 = int(np.sum(np.asarray(n_a4_2) >= cal_a4_2))
        p2_emp = float((1 + k2) / (1 + len(n_a4_2)))

        cal_rows.append({
            "perturbation": pname,
            "n_cal": int(cal_df["n_cells"].max()),
            "cal_raw_APP4_pct": cal_raw_a4,
            "cal_unresid_grnsh_APP4_pct": cal_a4_u3,
            "null_unresid_grnsh_APP4_mean": float(np.mean(n_arru3)),
            "exceed_unresid_grnsh_APP4": ku3,
            "p_unresid_grnsh_APP4": pu3_emp,
            "cal_resid3_APP4_pct": cal_a4_3,
            "null_resid3_APP4_mean": mu3,
            "null_resid3_APP4_sd": sd3,
            "null_resid3_APP4_p05": float(np.percentile(n_arr3, 5)),
            "null_resid3_APP4_p95": float(np.percentile(n_arr3, 95)),
            "z_null_resid3_APP4": (cal_a4_3 - mu3) / sd3 if sd3 > 0 else np.nan,
            "exceed_resid3_APP4": k3,
            "p_resid3_APP4": p3_emp,
            "cal_resid3_HK4_pct": cal_hk_3,
            "null_resid3_HK4_mean": float(np.mean(n_hk_3)),
            "p_resid3_HK4": ph3,
            "cal_resid2_APP4_pct": cal_a4_2,
            "null_resid2_APP4_mean": float(np.mean(n_a4_2)),
            "p_resid2_APP4": p2_emp,
        })

        for g in TRACK_COMP:
            cv = float(cal_p3.get(g, np.nan))
            nv = np.asarray(n_comp[g], float)
            mu_g, sd_g = float(np.mean(nv)), float(np.std(nv, ddof=1))
            kg = int(np.sum(nv >= cv))
            cv_u = float(cal_up3.get(g, np.nan))
            nv_u = np.asarray(n_comp_u[g], float)
            mu_gu, sd_gu = float(np.mean(nv_u)), float(np.std(nv_u, ddof=1))
            kgu = int(np.sum(nv_u >= cv_u))
            comp_null_rows.append({
                "perturbation": pname,
                "gene": g,
                "cal_unresid_grnsh_pct": cv_u,
                "null_unresid_grnsh_mean": mu_gu,
                "null_unresid_grnsh_sd": sd_gu,
                "z_null_unresid_grnsh": (cv_u - mu_gu) / sd_gu if sd_gu > 0 else np.nan,
                "exceed_unresid_grnsh": kgu,
                "p_unresid_grnsh": float((1 + kgu) / (1 + len(nv_u))),
                "cal_resid3_pct": cv,
                "null_resid3_mean": mu_g,
                "null_resid3_sd": sd_g,
                "z_null_resid3": (cv - mu_g) / sd_g if sd_g > 0 else np.nan,
                "exceed_resid3": kg,
                "p_resid3": float((1 + kg) / (1 + len(nv))),
            })

        if pname in sec_covs:
            me_s, dr_s = sec_covs[pname]
            cal_s3, _, _ = _residualize_series(cal_ser, me_s, dr_s, deg_450)
            sec_null = {"APP4_composite": [], **{g: [] for g in APP4}}
            for _, grp in null_df.groupby("null_idx"):
                p_s3, _, _ = _residualize_series(grp.set_index("gene")["mean_shift"], me_s, dr_s, deg_450)
                sec_null["APP4_composite"].append(float(p_s3.reindex(APP4).dropna().mean()))
                for g in APP4:
                    if g in p_s3.index:
                        sec_null[g].append(float(p_s3[g]))
            for label in ["APP4_composite"] + APP4:
                c_val = float(cal_s3.reindex(APP4).dropna().mean()) if label == "APP4_composite" else float(cal_s3.get(label, np.nan))
                n_arr_s = np.asarray(sec_null[label], float)
                mu_s, sd_s = float(np.mean(n_arr_s)), float(np.std(n_arr_s, ddof=1))
                ks = int(np.sum(n_arr_s >= c_val))
                sec_rows.append({
                    "perturbation": pname,
                    "gene_or_composite": label,
                    "cal_resid3_secpool_pct": c_val,
                    "null_resid3_secpool_mean": mu_s,
                    "null_resid3_secpool_sd": sd_s,
                    "z_null_resid3_secpool": (c_val - mu_s) / sd_s if sd_s > 0 else np.nan,
                    "exceed_resid3_secpool": ks,
                    "p_resid3_secpool": float((1 + ks) / (1 + len(n_arr_s))),
                })

    cal_df_out = pd.DataFrame(cal_rows)
    cal_df_out["q_resid3_APP4"] = multipletests(cal_df_out["p_resid3_APP4"], method="fdr_bh")[1]
    cal_df_out["q_resid3_HK4"] = multipletests(cal_df_out["p_resid3_HK4"], method="fdr_bh")[1]
    cal_df_out["q_resid2_APP4"] = multipletests(cal_df_out["p_resid2_APP4"], method="fdr_bh")[1]
    cal_df_out.to_csv(os.path.join(OUT, "gf_residualized_null_calibration.csv"), index=False)

    comp_df_out = pd.DataFrame(comp_null_rows)
    comp_df_out["q_resid3_all65"] = multipletests(comp_df_out["p_resid3"], method="fdr_bh")[1]
    comp_df_out["q_resid3_app4_52"] = np.nan
    m_a4 = comp_df_out["gene"].isin(APP4)
    comp_df_out.loc[m_a4, "q_resid3_app4_52"] = multipletests(comp_df_out.loc[m_a4, "p_resid3"], method="fdr_bh")[1]
    comp_df_out.to_csv(os.path.join(OUT, "gf_residualized_null_component_breakdown.csv"), index=False)

    pd.DataFrame(run275_rows).to_csv(os.path.join(OUT, "gf_residualized_null_runs_275.csv"), index=False)
    sec_df_out = pd.DataFrame(sec_rows)
    sec_df_out.to_csv(os.path.join(OUT, "gf_residualized_secpool_sensitivity.csv"), index=False)

    print("\n=== Stage 2 Residualized Matched-Null Calibration (13 Perturbations, 275 Nulls) ===")
    print(cal_df_out[["perturbation", "cal_raw_APP4_pct", "cal_unresid_grnsh_APP4_pct", "cal_resid3_APP4_pct", "null_resid3_APP4_mean", "z_null_resid3_APP4", "exceed_resid3_APP4", "p_resid3_APP4", "q_resid3_APP4"]].round(3).to_string(index=False))
    print("\n=== Secondary-Pool Covariate Sensitivity (del_JAK2 & del_JAK1_JAK2) ===")
    print(sec_df_out.round(3).to_string(index=False))


def compute_uncertainty_and_meta(seed=20261119, B=1000):
    rng = np.random.default_rng(seed)
    rows = []

    wu_st = json.load(open(os.path.join(ST1, "wu_epithelial_stats.json")))
    pal_st = json.load(open(os.path.join(ST1, "pal_epithelial_stats.json")))
    wu_pb = pd.read_csv(os.path.join(ST1, "wu_epithelial_pseudobulk.csv"))
    wu_f = wu_pb[wu_pb["passes_ge20_filter"]]
    paired_wu = set(wu_st["paired_normal_er_donors"])

    wu_norm_ind = wu_f[(wu_f["celltype"] == "Normal Epithelial") & (~wu_f["patient"].isin(paired_wu))]["APP4"].values
    wu_er_ind = wu_f[(wu_f["celltype"] == "Cancer Epithelial") & (wu_f["subtype"] == "ER+") & (~wu_f["patient"].isin(paired_wu))]["APP4"].values
    wu_er_all = wu_f[(wu_f["celltype"] == "Cancer Epithelial") & (wu_f["subtype"] == "ER+")]["APP4"].values
    wu_tn_all = wu_f[(wu_f["celltype"] == "Cancer Epithelial") & (wu_f["subtype"] == "TNBC")]["APP4"].values

    pal_pb = pd.read_csv(os.path.join(ST1, "pal_donor_pseudobulk.csv"))
    ov_ne = set(pal_st["primary_non_brca1"]["overlapping_donors_normal_er"])
    ov_et = set(pal_st["primary_non_brca1"]["overlapping_donors_er_tnbc"])

    pal_norm_ind = pal_pb[(pal_pb["group"] == "Normal") & (~pal_pb["donor_id"].isin(ov_ne))]["APP4"].values
    pal_er_ind_ne = pal_pb[(pal_pb["group"] == "ER+") & (~pal_pb["donor_id"].isin(ov_ne))]["APP4"].values
    pal_er_ind_et = pal_pb[(pal_pb["group"] == "ER+") & (~pal_pb["donor_id"].isin(ov_et))]["APP4"].values
    pal_tn_ind = pal_pb[(pal_pb["group"] == "TNBC") & (~pal_pb["donor_id"].isin(ov_et))]["APP4"].values

    # 1A. Strictly independent non-overlapping-donor meta-analysis (Hedges' g)
    g_wu_i, v_wu_i = _hedges_g(wu_er_ind, wu_norm_ind)
    g_pal_i, v_pal_i = _hedges_g(pal_er_ind_ne, pal_norm_ind)
    meta_ind_ne = _meta_dl([g_wu_i, g_pal_i], [v_wu_i, v_pal_i])

    g_wu_t, v_wu_t = _hedges_g(wu_er_all, wu_tn_all)
    g_pal_t, v_pal_t = _hedges_g(pal_er_ind_et, pal_tn_ind)
    meta_ind_et = _meta_dl([g_wu_t, g_pal_t], [v_wu_t, v_pal_t])

    # 1B. Pairing-aware LMM/clustered-OLS fixed-effect meta-analysis (beta on log1p CP10K)
    wu_lmm = wu_st["comparisons"]["APP4"]["lmm_er_vs_normal"]
    pal_lmm = pal_st["primary_non_brca1"]["comparisons"]["APP4"]["lmm_normal_vs_er"]
    meta_lmm_ne = _meta_dl([wu_lmm["beta"], pal_lmm["beta"]], [wu_lmm["se"] ** 2, pal_lmm["se"] ** 2])

    wu_d_i, wu_lo_i, wu_hi_i = _boot_diff(wu_er_ind, wu_norm_ind, rng, B)
    pal_d_i, pal_lo_i, pal_hi_i = _boot_diff(pal_er_ind_ne, pal_norm_ind, rng, B)

    rows.extend([
        {"category": "Epithelial_Bootstrap", "comparison": "Wu independent ER+ vs Normal APP4 diff",
         "n_info": f"n={len(wu_er_ind)} vs {len(wu_norm_ind)}", "metric": "Mean diff (ln(CP10K+1))",
         "estimate": wu_d_i, "ci_95_low": wu_lo_i, "ci_95_high": wu_hi_i, "p_value": np.nan, "heterogeneity_I2_pct": np.nan},
        {"category": "Epithelial_Bootstrap", "comparison": "Pal independent non-BRCA1 ER+ vs Normal APP4 diff",
         "n_info": f"n={len(pal_er_ind_ne)} vs {len(pal_norm_ind)}", "metric": "Mean diff (ln(CP10K+1))",
         "estimate": pal_d_i, "ci_95_low": pal_lo_i, "ci_95_high": pal_hi_i, "p_value": np.nan, "heterogeneity_I2_pct": np.nan},
        {"category": "Cross_Cohort_Meta", "comparison": "Wu + Pal independent-donor ER+ vs Normal APP4 (RE Hedges g)",
         "n_info": f"n={len(wu_er_ind)+len(pal_er_ind_ne)} vs {len(wu_norm_ind)+len(pal_norm_ind)}", "metric": "Pooled Hedges g (RE)",
         "estimate": meta_ind_ne["re_est"], "ci_95_low": meta_ind_ne["re_ci_lo"], "ci_95_high": meta_ind_ne["re_ci_hi"],
         "p_value": meta_ind_ne["p_re"], "heterogeneity_I2_pct": meta_ind_ne["I2_pct"]},
        {"category": "Cross_Cohort_Meta", "comparison": "Wu + Pal pairing-adjusted ER+ vs Normal APP4 (RE beta)",
         "n_info": "Wu LMM (n=19) + Pal clustered-OLS (n=35)", "metric": "Pooled beta (ln(CP10K+1))",
         "estimate": meta_lmm_ne["re_est"], "ci_95_low": meta_lmm_ne["re_ci_lo"], "ci_95_high": meta_lmm_ne["re_ci_hi"],
         "p_value": meta_lmm_ne["p_re"], "heterogeneity_I2_pct": meta_lmm_ne["I2_pct"]},
        {"category": "Cross_Cohort_Meta", "comparison": "Wu + Pal non-BRCA1 independent ER+ vs TNBC APP4 (RE Hedges g)",
         "n_info": f"n={len(wu_er_all)+len(pal_er_ind_et)} vs {len(wu_tn_all)+len(pal_tn_ind)}", "metric": "Pooled Hedges g (RE)",
         "estimate": meta_ind_et["re_est"], "ci_95_low": meta_ind_et["re_ci_lo"], "ci_95_high": meta_ind_et["re_ci_hi"],
         "p_value": meta_ind_et["p_re"], "heterogeneity_I2_pct": meta_ind_et["I2_pct"]},
    ])

    # 2. LINCS L1000 Bootstrap 95% CIs
    xpr = pd.read_csv(os.path.join(L4_DIR, "mcf7_crispr_53_app.csv"))
    cp_all = pd.read_csv(os.path.join(L4_DIR, "mcf7_compounds_1760_app.csv"))
    cp_24h = pd.read_csv(os.path.join(L4_DIR, "mcf7_compounds_24h_app.csv"))
    cr_h = xpr[xpr["pert_iname"].isin(["HDAC1", "HDAC2", "HDAC3"])]
    cr_o = xpr[~xpr["pert_iname"].isin(["HDAC1", "HDAC2", "HDAC3"])]
    ca_d, ca_lo, ca_hi = _boot_diff(cr_h["APP4"], cr_o["APP4"], rng, B)
    cp_d, cp_lo, cp_hi = _boot_diff(cr_h["PSMB8"], cr_o["PSMB8"], rng, B)
    da_d, da_lo, da_hi = _boot_diff(cp_all[cp_all["drug_class"] == "HDACi"]["APP4"], cp_all[cp_all["drug_class"] == "Other"]["APP4"], rng, B)
    d24_d, d24_lo, d24_hi = _boot_diff(cp_24h[cp_24h["drug_class"] == "HDACi"]["APP4"], cp_24h[cp_24h["drug_class"] == "Other"]["APP4"], rng, B)

    rows.extend([
        {"category": "LINCS_Bootstrap", "comparison": "24 h-matched HDACi vs Other APP4 lift", "n_info": "n=8 vs 1,715", "metric": "Mean MODZ diff",
         "estimate": d24_d, "ci_95_low": d24_lo, "ci_95_high": d24_hi, "p_value": np.nan, "heterogeneity_I2_pct": np.nan},
        {"category": "LINCS_Bootstrap", "comparison": "All-timepoint HDACi vs Other APP4 lift", "n_info": "n=9 vs 1,742", "metric": "Mean MODZ diff",
         "estimate": da_d, "ci_95_low": da_lo, "ci_95_high": da_hi, "p_value": np.nan, "heterogeneity_I2_pct": np.nan},
        {"category": "LINCS_Bootstrap", "comparison": "CRISPR HDAC1/2/3 vs 50 KOs APP4 lift", "n_info": "n=3 vs 50", "metric": "Mean MODZ diff",
         "estimate": ca_d, "ci_95_low": ca_lo, "ci_95_high": ca_hi, "p_value": np.nan, "heterogeneity_I2_pct": np.nan},
        {"category": "LINCS_Bootstrap", "comparison": "CRISPR HDAC1/2/3 vs 50 KOs PSMB8 (LM) lift", "n_info": "n=3 vs 50", "metric": "Mean MODZ diff",
         "estimate": cp_d, "ci_95_low": cp_lo, "ci_95_high": cp_hi, "p_value": np.nan, "heterogeneity_I2_pct": np.nan},
    ])

    # 3. Common 450-cell Cross-method & Inductive-Bias Bootstrap 95% CIs
    diag = pd.read_csv(os.path.join(OUT, "cross_method_common450_and_1000.csv"))
    for p in diag["pert"].tolist():
        gf = pd.read_csv(os.path.join(GF_DIR, f"gf_{p}_gene_shifts.csv")).set_index("gene")
        st4 = pd.read_csv(os.path.join(ST_DIR, f"st_core450_{p}_gene_shifts.csv")).set_index("gene")
        sh = gf.index.intersection(st4.index)
        r_cr, lo_cr, hi_cr = _boot_spearman(gf.loc[sh, "mean_shift"], st4.loc[sh, "displacement"], rng, B)
        rows.append({
            "category": "Cross_Method_Common450_Bootstrap", "comparison": f"{p} Geneformer vs scTenifoldKnk-450 (raw)",
            "n_info": f"n={len(sh)} shared genes", "metric": "Spearman rho",
            "estimate": r_cr, "ci_95_low": lo_cr, "ci_95_high": hi_cr, "p_value": np.nan, "heterogeneity_I2_pct": np.nan,
        })

    bias_ref = pd.read_csv(os.path.join(OUT, "del_HDAC2_bias_table.csv")).set_index("gene")
    for label, c1, c2 in [
        ("del_HDAC2 Geneformer vs Core450 mean expr", "gf_shift", "mean_expr_core450"),
        ("del_HDAC2 scTenifoldKnk-450 vs GRN out-degree", "st450_disp", "grn_abs_deg_core450"),
        ("del_HDAC2 Geneformer vs scTenifoldKnk-450 (3-cov resid)", "gf_resid_3cov", "st450_resid_3cov"),
    ]:
        r_v, lo_v, hi_v = _boot_spearman(bias_ref[c1], bias_ref[c2], rng, B)
        rows.append({
            "category": "Inductive_Bias_Common450_Bootstrap", "comparison": label,
            "n_info": f"n={len(bias_ref)} shared genes", "metric": "Spearman rho",
            "estimate": r_v, "ci_95_low": lo_v, "ci_95_high": hi_v, "p_value": np.nan, "heterogeneity_I2_pct": np.nan,
        })

    ci_df = pd.DataFrame(rows)
    ci_df.to_csv(os.path.join(OUT, "uncertainty_meta_and_ci.csv"), index=False)
    summary = {
        "seed": seed, "n_bootstrap": B,
        "meta_independent_er_vs_normal_app4": {"wu_g": g_wu_i, "wu_var": v_wu_i, "pal_g": g_pal_i, "pal_var": v_pal_i, **meta_ind_ne},
        "meta_pairing_adjusted_lmm_er_vs_normal_app4": meta_lmm_ne,
        "meta_independent_er_vs_tnbc_app4": {"wu_g": g_wu_t, "wu_var": v_wu_t, "pal_g": g_pal_t, "pal_var": v_pal_t, **meta_ind_et},
        "rows": rows,
    }
    json.dump(summary, open(os.path.join(OUT, "uncertainty_meta_summary.json"), "w"), indent=2)
    print(f"\nSaved uncertainty_meta_and_ci.csv ({len(ci_df)} rows)")
    print(f"  Meta (independent donors) ER+ vs Normal Hedges' g = {meta_ind_ne['re_est']:.3f} [{meta_ind_ne['re_ci_lo']:.3f}, {meta_ind_ne['re_ci_hi']:.3f}], P={meta_ind_ne['p_re']:.4f}, I2={meta_ind_ne['I2_pct']:.1f}%")
    print(f"  Meta (pairing-adjusted LMM/cluster) ER+ vs Normal beta = {meta_lmm_ne['re_est']:.3f} [{meta_lmm_ne['re_ci_lo']:.3f}, {meta_lmm_ne['re_ci_hi']:.3f}], P={meta_lmm_ne['p_re']:.3e}")
    print(f"  Meta (independent donors, non-BRCA1) ER+ vs TNBC g = {meta_ind_et['re_est']:.3f} [{meta_ind_et['re_ci_lo']:.3f}, {meta_ind_et['re_ci_hi']:.3f}], P={meta_ind_et['p_re']:.4f}, I2={meta_ind_et['I2_pct']:.1f}%")


if __name__ == "__main__":
    mean_expr_core, det_rate_core, deg_450, sec_covs = run_inductive_bias_diagnostics()
    run_stage2_residualized_null_calibration(mean_expr_core, det_rate_core, deg_450, sec_covs)
    compute_uncertainty_and_meta()
    print("=== Stage 5 Complete ===")
