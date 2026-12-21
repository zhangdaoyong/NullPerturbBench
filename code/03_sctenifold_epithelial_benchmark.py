#!/usr/bin/env python3
"""Stage 3: Null-controlled scTenifoldKnk virtual knockouts in ER+
breast cancer epithelium with:
  1. Primary 1,000-cell patient-balanced pool (1,984 genes, dense |W| pcNets,
     CP-ALS rank-5 denoising, outgoing-row KO, directed joint Laplacian d=2 & d=30,
     100 out-degree- and target-size-matched nulls per KO [1,000 alignments],
     exceedance counts, HK4 calibration, and BH-FDR across 10 KOs)
  2. Reference-specification comparison on the exact same 1,000-cell input
     (per-pcNet q=0.95 top-5% hard-thresholding + Box-Cox dRegulation under both
      |W| and shifted W+1 affinities)
  3. Common-input 450-cell Core Pool scTenifoldKnk (identical cells to Geneformer)
  4. Multi-seed (3 seeds on 1,000-cell pool) and Leave-One-Donor-Out (9 donor folds
     on 450-cell Core Pool) stability evaluation

Outputs under results/stage3_sctenifold/:
  - st_grn_denoised.npy, st_gene_names.npy
  - st_<pert_name>_gene_shifts.csv
  - st_core450_grn_denoised.npy, st_core450_gene_names.npy
  - st_core450_<pert_name>_gene_shifts.csv, st_core450_summary.json
  - st_reference_spec_comparison.csv
  - st_stability_seeds_and_lodo.csv
  - st_null_summary.csv
  - st_perturbation_summary.json
"""
import json
import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import mmread
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigs
from statsmodels.stats.multitest import multipletests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WU = os.path.join(ROOT, "data/processed/scrna_wu/Wu_etal_2021_BRCA_scRNASeq")
GF_DIR = os.path.join(ROOT, "results/stage2_geneformer")
OUT = os.path.join(ROOT, "results/stage3_sctenifold")
os.makedirs(OUT, exist_ok=True)

SEED = 20261119
N_CELLS = 1000
N_GENES = 2000
N_NET = 10
N_SUB_CELLS = 500
NPC = 3
Q_EDGE = 0.95
CP_RANK = 5
CP_ITER = 25
MA_DIM = 2
N_PERM = 100

APP4 = ["HLA-A", "B2M", "TAP1", "PSMB8"]
APP13 = [
    "HLA-A", "HLA-B", "HLA-C", "HLA-DRB1", "HLA-DRB5", "HLA-DPA1",
    "HLA-DPB1", "CD74", "PSMB9", "PSMB8", "TAP1", "TAP2", "B2M"
]
HK_GENES = ["ACTB", "GAPDH", "RPLP0", "HPRT1"]
FORCED_GENES = sorted(set(APP13 + HK_GENES + [
    "HDAC1", "HDAC2", "HDAC3", "HDAC6", "ESR1", "FOXA1", "GATA3",
    "JAK1", "JAK2", "STAT1", "IRF1", "NLRC5", "CIITA"
]))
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


def build_pcnet_exact(E, nPC=NPC, q_thresh=None):
    """Exact directed principal-component regression GRN via Gram downdate.
    If q_thresh is None, retains continuous scaled edge weights (primary dense spec);
    if q_thresh is set (e.g., 0.95), retains only top (1-q_thresh) |edges| matching Osorio et al.
    """
    n_cells, n_genes = E.shape
    std = E.std(axis=0)
    Ec = (E - E.mean(axis=0)) / np.where(std > 1e-8, std, 1.0)
    G_all = (Ec @ Ec.T).astype(np.float64)
    W = np.zeros((n_genes, n_genes), dtype=np.float32)
    for g in range(n_genes):
        eg = Ec[:, g].astype(np.float64)
        Gg = G_all - np.outer(eg, eg)
        evals, U = eigh(Gg, subset_by_index=[n_cells - nPC, n_cells - 1])
        evals = np.maximum(evals, 1e-12)
        w_vec = U @ ((U.T @ eg) / evals)
        beta = Ec.T @ w_vec
        beta[g] = 0.0
        W[g, :] = beta.astype(np.float32)
    mx = float(np.max(np.abs(W)))
    if mx > 0:
        W /= mx
    if q_thresh is not None:
        thr = float(np.quantile(np.abs(W), q_thresh))
        W = np.where(np.abs(W) > thr, W, 0.0).astype(np.float32)
    return W


def cp_als_tensor_denoise(net_list, rank=CP_RANK, n_iter=CP_ITER, seed=SEED):
    rng_c = np.random.default_rng(seed)
    T = np.stack(net_list, axis=2).astype(np.float64)
    G, _, K = T.shape
    A = rng_c.standard_normal((G, rank))
    B = rng_c.standard_normal((G, rank))
    C = rng_c.standard_normal((K, rank))
    A /= (np.linalg.norm(A, axis=0, keepdims=True) + 1e-12)
    B /= (np.linalg.norm(B, axis=0, keepdims=True) + 1e-12)
    eye_r = 1e-8 * np.eye(rank)
    for _ in range(n_iter):
        M1 = np.einsum("ijk,jr,kr->ir", T, B, C)
        A = np.linalg.solve((B.T @ B) * (C.T @ C) + eye_r, M1.T).T
        A /= (np.linalg.norm(A, axis=0, keepdims=True) + 1e-12)

        M2 = np.einsum("ijk,ir,kr->jr", T, A, C)
        B = np.linalg.solve((A.T @ A) * (C.T @ C) + eye_r, M2.T).T
        B /= (np.linalg.norm(B, axis=0, keepdims=True) + 1e-12)

        M3 = np.einsum("ijk,ir,jr->kr", T, A, B)
        C = np.linalg.solve((A.T @ A) * (B.T @ B) + eye_r, M3.T).T

    c_mean = C.mean(axis=0)
    W_hat = (A * c_mean[None, :]) @ B.T
    np.fill_diagonal(W_hat, 0.0)
    mx = float(np.max(np.abs(W_hat)))
    if mx > 0:
        W_hat /= mx
    return W_hat


def manifold_alignment_ko(W_wt, ko_positions, d_dim=MA_DIM, affinity_mode="abs"):
    """Joint directed graph Laplacian manifold alignment.
    affinity_mode='abs' uses |W|; 'shifted' uses W + 1 (following Osorio et al. shifted affinity).
    """
    G = W_wt.shape[0]
    W_ko = W_wt.copy()
    for gp in ko_positions:
        W_ko[gp, :] = 0.0

    if affinity_mode == "abs":
        W1 = np.abs(W_wt).astype(np.float64)
        W2 = np.abs(W_ko).astype(np.float64)
    elif affinity_mode == "shifted":
        W1 = (W_wt + 1.0).astype(np.float64)
        W2 = (W_ko + 1.0).astype(np.float64)
    else:
        raise ValueError(affinity_mode)

    np.fill_diagonal(W1, 0.0)
    np.fill_diagonal(W2, 0.0)

    mu = 0.9 * (float(W1.sum()) + float(W2.sum())) / (2.0 * G)
    d1 = W1.sum(axis=1) + mu
    d2 = W2.sum(axis=1) + mu

    def matvec(v):
        v1 = v[:G]
        v2 = v[G:]
        return np.concatenate([
            d1 * v1 - (W1 @ v1) - mu * v2,
            d2 * v2 - (W2 @ v2) - mu * v1,
        ])

    op = LinearOperator((2 * G, 2 * G), matvec=matvec, dtype=np.float64)
    vals, vecs = eigs(op, k=d_dim + 2, which="SR", tol=1e-11, maxiter=1500)
    order = np.argsort(vals.real)
    vecs = vecs[:, order].real
    Y = vecs[:, 1: 1 + d_dim]
    return np.linalg.norm(Y[:G] - Y[G:], axis=1)


def d_regulation_stats(dist, keep_mask, use_boxcox=False):
    d_sub = dist[keep_mask]
    d2 = np.maximum(d_sub ** 2, 1e-30)
    if use_boxcox:
        try:
            d2_t, _ = stats.boxcox(d2)
            # Match standard chi2 scale via positive shift or z-score squared
            z = (d2_t - np.mean(d2_t)) / max(float(np.std(d2_t)), 1e-12)
            fc = np.maximum(d2 / max(float(np.mean(d2)), 1e-30), 1e-30)
            pvals = 2.0 * stats.norm.sf(np.abs(z))
            qvals = multipletests(pvals, method="fdr_bh")[1]
            return fc, pvals, qvals
        except Exception:
            pass
    fc = d2 / max(float(np.mean(d2)), 1e-30)
    pvals = stats.chi2.sf(fc, df=1)
    qvals = multipletests(pvals, method="fdr_bh")[1]
    return fc, pvals, qvals


def _eval_pert_on_W(W_wt, gene_names, gpos, pname, targets, affinity_mode="abs", use_boxcox=False, run_d30=True):
    t_pos = [gpos[g] for g in targets if g in gpos]
    d = manifold_alignment_ko(W_wt, t_pos, d_dim=MA_DIM, affinity_mode=affinity_mode)
    d30 = manifold_alignment_ko(W_wt, t_pos, d_dim=30, affinity_mode=affinity_mode) if run_d30 else d

    keep_mask = np.ones(len(gene_names), dtype=bool)
    for tp in t_pos:
        keep_mask[tp] = False
    fc, p_chi, q_chi = d_regulation_stats(d, keep_mask, use_boxcox=use_boxcox)
    ko_ranks = [int((d >= d[tp]).sum()) for tp in t_pos]

    df = pd.DataFrame({
        "gene": np.array(gene_names)[keep_mask],
        "displacement": d[keep_mask],
        "displacement_d30": d30[keep_mask],
        "FC": fc,
        "p_chi2": p_chi,
        "q_chi2": q_chi,
        "is_APP4": [gene_names[i] in APP4 for i in np.where(keep_mask)[0]],
        "is_APP13": [gene_names[i] in APP13 for i in np.where(keep_mask)[0]],
    }).sort_values("displacement", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["percentile"] = df["displacement"].rank(pct=True)
    df["percentile_d30"] = df["displacement_d30"].rank(pct=True)
    return df, ko_ranks


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    meta = pd.read_csv(os.path.join(WU, "metadata.csv"), index_col=0)
    genes = [l.strip() for l in open(os.path.join(WU, "count_matrix_genes.tsv"))]
    barcodes = [l.strip() for l in open(os.path.join(WU, "count_matrix_barcodes.tsv"))]
    X = mmread(os.path.join(WU, "count_matrix_sparse.mtx")).T.tocsr()

    core_df = pd.read_csv(os.path.join(GF_DIR, "er_core_pool_cells.csv"))
    core_bc = set(core_df["barcode"])
    er_all_idx = [i for i, b in enumerate(barcodes)
                  if b in meta.index and meta.loc[b, "celltype_major"] == "Cancer Epithelial"
                  and meta.loc[b, "subtype"] == "ER+"]
    core_idx = sorted([i for i in er_all_idx if barcodes[i] in core_bc])
    other_idx = [i for i in er_all_idx if barcodes[i] not in core_bc]

    need = max(0, N_CELLS - len(core_idx))
    by_pat = {}
    for i in other_idx:
        by_pat.setdefault(meta.loc[barcodes[i], "orig.ident"], []).append(i)
    for p in by_pat:
        rng.shuffle(by_pat[p])
    extra_idx = []
    pos = {p: 0 for p in sorted(by_pat.keys())}
    while len(extra_idx) < need:
        progressed = False
        for p in sorted(by_pat.keys()):
            if pos[p] < len(by_pat[p]) and len(extra_idx) < need:
                extra_idx.append(by_pat[p][pos[p]])
                pos[p] += 1
                progressed = True
        if not progressed:
            break
    sel_idx = sorted(core_idx + extra_idx)

    Xsub = X[sel_idx, :].T
    lib_all = np.asarray(X[sel_idx, :].sum(axis=1)).ravel().astype(np.float32)
    lib_all[lib_all == 0] = 1.0
    det = np.asarray((Xsub > 0).mean(axis=1)).ravel()
    cand = np.where(det >= 0.05)[0]
    g2i = {g: i for i, g in enumerate(genes)}
    forced_idx = {g2i[g] for g in FORCED_GENES if g in g2i}
    var_needed = N_GENES - len(forced_idx)
    sub_dense = Xsub[cand, :].toarray().astype(np.float32)
    logs = np.log1p(sub_dense / lib_all[None, :] * 1e4)
    top = cand[np.argsort(-logs.var(axis=1))[:var_needed]]
    gene_idx = np.array(sorted(set(top.tolist()) | forced_idx))
    gene_names = [genes[i] for i in gene_idx]
    gpos = {g: i for i, g in enumerate(gene_names)}

    block = Xsub[gene_idx, :].toarray().astype(np.float32)
    E_full = np.log1p(block / lib_all[None, :] * 1e4).T  # 1000 x G

    # === 1. Primary 1,000-cell GRN + Reference-Spec q=0.95 GRN on SAME subsamples ===
    print(f"Building primary dense & q=0.95 sparse pcNets ({N_NET} subsamples of {N_SUB_CELLS} cells, {len(gene_names)} genes)...")
    nets_dense, nets_q95 = [], []
    sub_choices = []
    for k in range(N_NET):
        sub_c = rng.choice(len(sel_idx), size=N_SUB_CELLS, replace=False)
        sub_choices.append(sub_c)
        W_d = build_pcnet_exact(E_full[sub_c], nPC=NPC, q_thresh=None)
        nets_dense.append(W_d)
        thr = float(np.quantile(np.abs(W_d), Q_EDGE))
        nets_q95.append(np.where(np.abs(W_d) > thr, W_d, 0.0).astype(np.float32))

    W_wt = cp_als_tensor_denoise(nets_dense, rank=CP_RANK, n_iter=CP_ITER, seed=SEED)
    W_wt_q95 = cp_als_tensor_denoise(nets_q95, rank=CP_RANK, n_iter=CP_ITER, seed=SEED)
    np.save(os.path.join(OUT, "st_grn_denoised.npy"), W_wt.astype(np.float32))
    np.save(os.path.join(OUT, "st_gene_names.npy"), np.array(gene_names))
    out_deg = np.abs(W_wt).sum(axis=1)
    out_deg_q95 = np.abs(W_wt_q95).sum(axis=1)

    results = {}
    ref_rows = []
    for pname, targets in PERTS:
        df, ko_ranks = _eval_pert_on_W(W_wt, gene_names, gpos, pname, targets, affinity_mode="abs", use_boxcox=False, run_d30=True)
        df.to_csv(os.path.join(OUT, f"st_{pname}_gene_shifts.csv"), index=False)

        # Reference-spec comparisons on identical 1,000-cell input
        df_q95_abs, _ = _eval_pert_on_W(W_wt_q95, gene_names, gpos, pname, targets, affinity_mode="abs", use_boxcox=True, run_d30=False)
        df_q95_shf, _ = _eval_pert_on_W(W_wt_q95, gene_names, gpos, pname, targets, affinity_mode="shifted", use_boxcox=True, run_d30=False)

        m_abs = df[["gene", "displacement"]].merge(df_q95_abs[["gene", "displacement"]], on="gene", suffixes=("_dense", "_q95_abs"))
        m_shf = df[["gene", "displacement"]].merge(df_q95_shf[["gene", "displacement"]], on="gene", suffixes=("_dense", "_q95_shf"))
        rho_q95_abs, _ = stats.spearmanr(m_abs["displacement_dense"], m_abs["displacement_q95_abs"])
        rho_q95_shf, _ = stats.spearmanr(m_shf["displacement_dense"], m_shf["displacement_q95_shf"])

        deg_q_df = pd.Series(out_deg_q95, index=gene_names)
        rho_q95_deg_abs, _ = stats.spearmanr(df_q95_abs["displacement"].values, deg_q_df.loc[df_q95_abs["gene"]].values)
        rho_q95_deg_shf, _ = stats.spearmanr(df_q95_shf["displacement"].values, deg_q_df.loc[df_q95_shf["gene"]].values)

        gmap = df.set_index("gene")
        gm_q_abs = df_q95_abs.set_index("gene")
        gm_q_shf = df_q95_shf.set_index("gene")
        app4_pct_d2 = float(gmap.loc[APP4, "percentile"].mean())
        app4_pct_d30 = float(gmap.loc[APP4, "percentile_d30"].mean())
        hk_pct_d2 = float(gmap.loc[HK_GENES, "percentile"].mean())
        top100_set = set(df.head(100)["gene"])
        app13_hits = len(top100_set & set(APP13))
        app13_hyper_p = float(stats.hypergeom.sf(app13_hits - 1, len(df), len(set(APP13) & set(df["gene"])), 100)) if app13_hits > 0 else 1.0

        gf_file = os.path.join(GF_DIR, f"gf_{pname}_gene_shifts.csv")
        rho_gf, p_gf, jacc_gf = np.nan, np.nan, np.nan
        if os.path.exists(gf_file):
            gf_df = pd.read_csv(gf_file)
            merged = df[["gene", "displacement"]].merge(gf_df[["gene", "mean_shift"]], on="gene")
            rho_gf, p_gf = stats.spearmanr(merged["displacement"], merged["mean_shift"])
            top100_gf = set(gf_df.nlargest(100, "mean_shift")["gene"])
            jacc_gf = len(top100_set & top100_gf) / max(1, len(top100_set | top100_gf))

        ref_rows.append({
            "perturbation": pname,
            "dense_absW_app4_pct_d2": app4_pct_d2,
            "dense_absW_app4_pct_d30": app4_pct_d30,
            "delta_d30_minus_d2_pct": app4_pct_d30 - app4_pct_d2,
            "q95_sparse_absW_app4_pct": float(gm_q_abs.loc[APP4, "percentile"].mean()),
            "q95_sparse_Wplus1_app4_pct": float(gm_q_shf.loc[APP4, "percentile"].mean()),
            "rho_dense_vs_q95_absW": float(rho_q95_abs),
            "rho_dense_vs_q95_Wplus1": float(rho_q95_shf),
            "rho_q95_absW_vs_outdeg": float(rho_q95_deg_abs),
            "rho_q95_Wplus1_vs_outdeg": float(rho_q95_deg_shf),
        })

        results[pname] = {
            "targets": targets,
            "target_ko_self_ranks": ko_ranks,
            "target_abs_out_degrees": [float(out_deg[gpos[g]]) for g in targets if g in gpos],
            "app4_mean_disp": float(gmap.loc[APP4, "displacement"].mean()),
            "app4_mean_pct": app4_pct_d2,
            "app4_mean_pct_d30": app4_pct_d30,
            "delta_d30_d2_pct": app4_pct_d30 - app4_pct_d2,
            "app13_mean_disp": float(gmap.loc[APP13, "displacement"].mean()),
            "app13_mean_pct": float(gmap.loc[APP13, "percentile"].mean()),
            "hk_mean_disp": float(gmap.loc[HK_GENES, "displacement"].mean()),
            "hk_mean_pct": hk_pct_d2,
            "per_gene_app4_pct": {g: float(gmap.loc[g, "percentile"]) for g in APP4},
            "app13_top100_hits": app13_hits,
            "app13_hyper_p": app13_hyper_p,
            "n_dreg_fdr05": int((df["q_chi2"] < 0.05).sum()),
            "spearman_vs_geneformer": float(rho_gf) if not np.isnan(rho_gf) else None,
            "spearman_p_vs_geneformer": float(p_gf) if not np.isnan(p_gf) else None,
            "top100_jaccard_vs_geneformer": float(jacc_gf) if not np.isnan(jacc_gf) else None,
        }
    pd.DataFrame(ref_rows).to_csv(os.path.join(OUT, "st_reference_spec_comparison.csv"), index=False)

    # === 2. 100 Out-Degree-Matched Nulls per KO (1,000 manifold alignments) ===
    print(f"Running {N_PERM} out-degree-matched random KO nulls per perturbation...")
    bg_indices = [i for i, g in enumerate(gene_names)
                  if g not in set(APP13) and g not in set(HK_GENES)
                  and g not in {"HDAC1", "HDAC2", "HDAC3", "JAK1", "JAK2", "STAT1", "ESR1", "NLRC5", "IRF1"}]
    app4_idx = [gpos[g] for g in APP4]
    hk_idx = [gpos[g] for g in HK_GENES]

    null_rows = []
    for pname, targets in PERTS:
        t_pos = [gpos[g] for g in targets]
        t_degs = [out_deg[gp] for gp in t_pos]
        elig_pools = []
        for td in t_degs:
            pool_g = [gi for gi in bg_indices if 0.75 * td <= out_deg[gi] <= 1.25 * td]
            if len(pool_g) < 30:
                pool_g = sorted(bg_indices, key=lambda gi: abs(out_deg[gi] - td))[:40]
            elig_pools.append(pool_g)

        n_disp_vals, n_pct_vals, n_hk_pct_vals = [], [], []
        for k in range(N_PERM):
            picked = []
            for pl in elig_pools:
                cands = [gi for gi in pl if gi not in picked]
                picked.append(int(rng.choice(cands)))
            d_n = manifold_alignment_ko(W_wt, picked, d_dim=MA_DIM, affinity_mode="abs")
            km = np.ones(len(gene_names), dtype=bool)
            for gp in picked:
                km[gp] = False
            ranks_n = pd.Series(d_n[km], index=np.where(km)[0]).rank(pct=True)
            a4_d = float(np.mean([d_n[gi] for gi in app4_idx]))
            a4_p = float(np.mean([ranks_n.loc[gi] for gi in app4_idx]))
            hk_p = float(np.mean([ranks_n.loc[gi] for gi in hk_idx]))
            n_disp_vals.append(a4_d)
            n_pct_vals.append(a4_p)
            n_hk_pct_vals.append(hk_p)
            null_rows.append({
                "pert": pname, "null_iter": k,
                "null_genes": "+".join(gene_names[gi] for gi in picked),
                "null_mean_outdeg": float(np.mean([out_deg[gi] for gi in picked])),
                "app4_mean_disp": a4_d, "app4_mean_pct": a4_p, "hk_mean_pct": hk_p,
            })

        obs_d = results[pname]["app4_mean_disp"]
        obs_p = results[pname]["app4_mean_pct"]
        obs_hk = results[pname]["hk_mean_pct"]
        k_disp = int(np.sum(np.array(n_disp_vals) >= obs_d))
        k_pct = int(np.sum(np.array(n_pct_vals) >= obs_p))
        k_hk = int(np.sum(np.array(n_hk_pct_vals) >= obs_hk))
        results[pname]["exceed_app4_disp"] = k_disp
        results[pname]["exceed_app4_pct"] = k_pct
        results[pname]["exceed_hk_pct"] = k_hk
        results[pname]["null_p_app4_disp"] = float((1 + k_disp) / (1 + N_PERM))
        results[pname]["null_p_app4_pct"] = float((1 + k_pct) / (1 + N_PERM))
        results[pname]["null_p_hk_pct"] = float((1 + k_hk) / (1 + N_PERM))
        results[pname]["null_app4_disp_mean"] = float(np.mean(n_disp_vals))
        results[pname]["null_app4_pct_mean"] = float(np.mean(n_pct_vals))
        results[pname]["null_hk_pct_mean"] = float(np.mean(n_hk_pct_vals))
        print(f"  {pname:23s}: APP4={obs_p*100:4.1f}% (d30={results[pname]['app4_mean_pct_d30']*100:4.1f}%, P={results[pname]['null_p_app4_pct']:.4f}) | HK4={obs_hk*100:4.1f}% (P={results[pname]['null_p_hk_pct']:.4f}) | rho_GF={results[pname]['spearman_vs_geneformer']}")

    pkeys = [p for p, _ in PERTS]
    for pk, qk in [
        ("null_p_app4_disp", "null_q_app4_disp"),
        ("null_p_app4_pct", "null_q_app4_pct"),
        ("null_p_hk_pct", "null_q_hk_pct"),
        ("app13_hyper_p", "app13_hyper_q"),
    ]:
        qs = multipletests([results[p][pk] for p in pkeys], method="fdr_bh")[1]
        for p, qv in zip(pkeys, qs):
            results[p][qk] = float(qv)

    pd.DataFrame(null_rows).to_csv(os.path.join(OUT, "st_null_summary.csv"), index=False)

    # === 3. Common-Input 450-Cell Core Pool scTenifoldKnk ===
    print("\nRunning scTenifoldKnk on Common-Input 450-Cell Core Pool...")
    X_core = X[core_idx, :].T
    lib_core = np.asarray(X[core_idx, :].sum(axis=1)).ravel().astype(np.float32)
    lib_core[lib_core == 0] = 1.0
    block_c = X_core[gene_idx, :].toarray().astype(np.float32)
    E_core450 = np.log1p(block_c / lib_core[None, :] * 1e4).T  # 450 x G

    nets_450 = [
        build_pcnet_exact(E_core450[rng.choice(len(core_idx), size=250, replace=False)], nPC=NPC, q_thresh=None)
        for _ in range(N_NET)
    ]
    W_450 = cp_als_tensor_denoise(nets_450, rank=CP_RANK, n_iter=CP_ITER, seed=SEED)
    np.save(os.path.join(OUT, "st_core450_grn_denoised.npy"), W_450.astype(np.float32))
    np.save(os.path.join(OUT, "st_core450_gene_names.npy"), np.array(gene_names))

    core450_summary = {}
    for pname, targets in PERTS:
        df450, ko_r450 = _eval_pert_on_W(W_450, gene_names, gpos, pname, targets, affinity_mode="abs", use_boxcox=False, run_d30=True)
        df450.to_csv(os.path.join(OUT, f"st_core450_{pname}_gene_shifts.csv"), index=False)
        gm450 = df450.set_index("gene")
        gf_file = os.path.join(GF_DIR, f"gf_{pname}_gene_shifts.csv")
        rho_gf450 = np.nan
        if os.path.exists(gf_file):
            gf_df = pd.read_csv(gf_file)
            m450 = df450[["gene", "displacement"]].merge(gf_df[["gene", "mean_shift"]], on="gene")
            rho_gf450 = float(stats.spearmanr(m450["displacement"], m450["mean_shift"]).statistic)
        core450_summary[pname] = {
            "app4_mean_pct_d2": float(gm450.loc[APP4, "percentile"].mean()),
            "app4_mean_pct_d30": float(gm450.loc[APP4, "percentile_d30"].mean()),
            "hk4_mean_pct": float(gm450.loc[HK_GENES, "percentile"].mean()),
            "spearman_vs_geneformer": rho_gf450,
            "target_ko_self_ranks": ko_r450,
        }
    json.dump(core450_summary, open(os.path.join(OUT, "st_core450_summary.json"), "w"), indent=2)

    # === 4. Stability Analysis: 3 Random Seeds (1000-cell) + 9 LODO Donors (450-cell Core Pool) ===
    print("Running 3-seed stability (1,000-cell) & 9-donor LODO stability (450-cell Core Pool)...")
    stab_rows = []
    gf_h2 = pd.read_csv(os.path.join(GF_DIR, "gf_del_HDAC2_gene_shifts.csv")).set_index("gene")["mean_shift"]
    gf_h3 = pd.read_csv(os.path.join(GF_DIR, "gf_del_HDAC1_HDAC2_HDAC3_gene_shifts.csv")).set_index("gene")["mean_shift"]

    def _eval_stab_W(W_s, label_type, label_id):
        odeg_s = np.abs(W_s).sum(axis=1)
        deg_ser = pd.Series(odeg_s, index=gene_names)
        for pn, tgts, gf_ref in [
            ("del_HDAC2", ["HDAC2"], gf_h2),
            ("del_HDAC1_HDAC2_HDAC3", ["HDAC1", "HDAC2", "HDAC3"], gf_h3),
            ("del_JAK1", ["JAK1"], None),
        ]:
            df_s, _ = _eval_pert_on_W(W_s, gene_names, gpos, pn, tgts, affinity_mode="abs", use_boxcox=False, run_d30=False)
            gm_s = df_s.set_index("gene")
            r_deg = float(stats.spearmanr(df_s["displacement"].values, deg_ser.loc[df_s["gene"]].values).statistic)
            r_gf = np.nan
            if gf_ref is not None:
                sh = df_s["gene"][df_s["gene"].isin(gf_ref.index)]
                r_gf = float(stats.spearmanr(gm_s.loc[sh, "displacement"], gf_ref.loc[sh]).statistic)
            stab_rows.append({
                "stability_axis": label_type, "fold_or_seed": str(label_id),
                "perturbation": pn,
                "app4_mean_pct": float(gm_s.loc[APP4, "percentile"].mean()),
                "rho_vs_outdeg": r_deg,
                "rho_vs_geneformer": r_gf,
            })

    # Seed 20261119 = primary W_wt
    _eval_stab_W(W_wt, "seed_1000cell", SEED)
    for sd in [20261120, 20261121]:
        r_sd = np.random.default_rng(sd)
        n_sd = [build_pcnet_exact(E_full[r_sd.choice(len(sel_idx), size=N_SUB_CELLS, replace=False)], nPC=NPC) for _ in range(N_NET)]
        W_sd = cp_als_tensor_denoise(n_sd, rank=CP_RANK, n_iter=CP_ITER, seed=sd)
        _eval_stab_W(W_sd, "seed_1000cell", sd)

    # 9 LODO folds on Core 450 cells
    core_pats_arr = np.array([meta.loc[barcodes[i], "orig.ident"] for i in core_idx])
    for pat_out in sorted(pd.unique(core_pats_arr)):
        keep_lodo = np.where(core_pats_arr != pat_out)[0]
        E_lodo = E_core450[keep_lodo]
        r_ld = np.random.default_rng(SEED + abs(hash(pat_out)) % 1000)
        n_ld = [build_pcnet_exact(E_lodo[r_ld.choice(len(E_lodo), size=250, replace=False)], nPC=NPC) for _ in range(N_NET)]
        W_ld = cp_als_tensor_denoise(n_ld, rank=CP_RANK, n_iter=CP_ITER, seed=SEED)
        _eval_stab_W(W_ld, "LODO_450cell", f"drop_{pat_out}")

    pd.DataFrame(stab_rows).to_csv(os.path.join(OUT, "st_stability_seeds_and_lodo.csv"), index=False)

    meta_out = {
        "algorithm": "scTenifoldKnk (10-subsample pcNet [n=500, nPC=3] + CP-ALS rank=5 + outgoing-row KO + directed Laplacian |W| alignment [d=2 and d=30])",
        "reference_spec_compared": "q=0.95 top-5% per-pcNet edge thresholding + Box-Cox dRegulation under |W| and W+1",
        "n_cells_primary": len(sel_idx),
        "n_cells_common_core": len(core_idx),
        "n_genes": len(gene_names),
        "n_perm": N_PERM,
        "p_min_floor": 1.0 / (1 + N_PERM),
    }
    flat_out = dict(results)
    flat_out["_meta"] = meta_out
    json.dump(flat_out, open(os.path.join(OUT, "st_perturbation_summary.json"), "w"), indent=2)
    print(f"\n=== Stage 3 Complete in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
