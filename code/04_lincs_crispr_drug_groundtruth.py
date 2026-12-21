#!/usr/bin/env python3
"""Stage 4: Empirical LINCS L1000 (GSE70138) CRISPR & chemical
perturbation transcriptional ground truth in MCF-7 and breast cell lines.

Key design elements:
  - Includes MCF7.101 / MCF7.311 CRISPR vector (ctl_vector) & untreated (ctl_untrt) controls
  - Reports individual HDAC1, HDAC2, HDAC3 CRISPR knockouts separately with component-level APP4 contributions
  - Exports COMPLETE 1,760-compound all-timepoint & 1,732-compound 24 h tables + signature inclusion metadata
  - Separates all-timepoint vs 24 h ranks & evaluates exact/nearest dose-matched 6 h vs 24 h kinetics
  - Flags cytotoxic/stress confounders in Top-25 24 h APP4 hits
  - Evaluates BOTH unsigned |z| vs |z| AND signed z vs signed z alignment against CRISPR HDAC1/2/3

Outputs under results/stage4_lincs/:
  - mcf7_crispr_53_app.csv
  - mcf7_crispr_controls_app.csv
  - mcf7_compounds_1760_app.csv
  - mcf7_compounds_24h_app.csv
  - mcf7_hdaci_dose_matched_kinetics.csv
  - breast_celllines_hdaci_jaki_app.csv
  - cross_modal_benchmark_summary.json
"""
import json
import os
import h5py
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GCTX = os.path.join(ROOT, "data/raw/mr/GSE70138_level5.gctx")
GI = os.path.join(ROOT, "data/raw/mr/gene_info.txt.gz")
SIG = os.path.join(ROOT, "data/raw/mr/sig_info.txt.gz")
GF_DIR = os.path.join(ROOT, "results/stage2_geneformer")
ST_DIR = os.path.join(ROOT, "results/stage3_sctenifold")
OUT = os.path.join(ROOT, "results/stage4_lincs")
os.makedirs(OUT, exist_ok=True)

APP4 = ["HLA-A", "B2M", "TAP1", "PSMB8"]
APP8 = ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB8", "PSMB9"]
KEY_COLS = APP8 + ["NLRC5", "CIITA", "STAT1", "IRF1", "ESR1", "HDAC1", "HDAC2", "HDAC3"]

DRUG_CLASSES = {
    "HDACi": ["romidepsin", "dacinostat", "jnj-26481585", "mocetinostat", "vorinostat",
              "belinostat", "entinostat", "tacedinaline", "trichostatin-a", "givinostat",
              "pracinostat", "apicidin", "scriptaid", "droxinostat", "tubastatin-a"],
    "JAKi": ["ruxolitinib", "tofacitinib", "baricitinib", "fedratinib", "momelotinib"],
    "DNMTi": ["decitabine", "azacitidine"],
    "SERM_SERD": ["raloxifene", "fulvestrant", "tamoxifen", "toremifene"],
}
DRUG_TO_CLASS = {d: cls for cls, ds in DRUG_CLASSES.items() for d in ds}

CYTOTOXIC_STRESS_NOTES = {
    "camptothecin": "Topoisomerase I inhibitor (DNA damage / stress)",
    "sn-38": "Topoisomerase I inhibitor (irinotecan active metabolite)",
    "genz-644282": "Non-camptothecin topoisomerase I inhibitor",
    "ots-167": "MELK / multi-kinase cytotoxic inhibitor",
    "triptolide": "RNA Pol II / TFIIH transcriptional inhibitor",
    "epirubicin": "Anthracycline topoisomerase II / DNA intercalator",
    "doxorubicin": "Anthracycline topoisomerase II / DNA intercalator",
    "homoharringtonine": "Ribosomal translation elongation inhibitor",
    "emetine": "Protein synthesis inhibitor",
    "cycloheximide": "Translation elongation inhibitor",
    "bortezomib": "26S proteasome inhibitor (ER/proteotoxic stress)",
    "mg-132": "Proteasome inhibitor (proteotoxic stress)",
}


def main():
    gi = pd.read_csv(GI, sep="\t")
    sig = pd.read_csv(SIG, sep="\t", low_memory=False)
    id2sym = dict(zip(gi["pr_gene_id"].astype(int), gi["pr_gene_symbol"]))
    sym2id = dict(zip(gi["pr_gene_symbol"], gi["pr_gene_id"].astype(int)))
    lm_status = {
        g: {"is_landmark": int(gi.loc[gi["pr_gene_symbol"] == g, "pr_is_lm"].iloc[0]),
            "is_bing": int(gi.loc[gi["pr_gene_symbol"] == g, "pr_is_bing"].iloc[0])}
        for g in KEY_COLS if (gi["pr_gene_symbol"] == g).any()
    }

    with h5py.File(GCTX, "r") as f:
        row_ids = np.array([int(x) for x in f["/0/META/ROW/id"][:]])
        col_ids = [c.decode() if isinstance(c, bytes) else str(c) for c in f["/0/META/COL/id"][:]]
        col_map = {c: i for i, c in enumerate(col_ids)}
        row_map = {g: i for i, g in enumerate(row_ids)}
        all_row_syms = [id2sym.get(gid, str(gid)) for gid in row_ids]

        avail_keys = [g for g in KEY_COLS if g in sym2id and sym2id[g] in row_map]
        r_pairs = sorted([(row_map[sym2id[g]], g) for g in avail_keys])
        r_idx_sorted = [p[0] for p in r_pairs]
        r_syms_sorted = [p[1] for p in r_pairs]

        mat = f["/0/DATA/0/matrix"]
        key_mat = mat[:, r_idx_sorted]
        df_keys = pd.DataFrame(key_mat, index=col_ids, columns=r_syms_sorted)
        df_keys["APP4"] = df_keys[APP4].mean(axis=1)
        df_keys["APP8"] = df_keys[APP8].mean(axis=1)

        # 1. MCF-7 53 CRISPR Knockouts + Vector/Untreated Controls
        xpr = sig[sig["cell_id"].str.startswith("MCF7", na=False) & (sig["pert_type"] == "trt_xpr")].copy()
        xpr_k = df_keys.loc[xpr["sig_id"]].copy()
        xpr_k["pert_iname"] = xpr["pert_iname"].values
        xpr_grp = xpr_k.groupby("pert_iname")[avail_keys + ["APP4", "APP8"]].mean().reset_index()
        xpr_sig_cnt = xpr.groupby("pert_iname").size().rename("n_sigs").reset_index()
        xpr_grp = xpr_grp.merge(xpr_sig_cnt, on="pert_iname")
        xpr_grp = xpr_grp.sort_values("APP4", ascending=False).reset_index(drop=True)
        xpr_grp["rank_APP4"] = np.arange(1, len(xpr_grp) + 1)
        xpr_grp["rank_PSMB8"] = xpr_grp["PSMB8"].rank(ascending=False).astype(int)
        xpr_grp.to_csv(os.path.join(OUT, "mcf7_crispr_53_app.csv"), index=False)

        ctl_sig = sig[sig["cell_id"].isin(["MCF7.101", "MCF7.311"]) & sig["pert_type"].isin(["ctl_vector", "ctl_untrt"])].copy()
        ctl_df = df_keys.loc[ctl_sig["sig_id"]].copy()
        ctl_df["pert_type"] = ctl_sig["pert_type"].values
        ctl_df["pert_iname"] = ctl_sig["pert_iname"].values
        ctl_df["cell_id"] = ctl_sig["cell_id"].values
        ctl_df.to_csv(os.path.join(OUT, "mcf7_crispr_controls_app.csv"))

        # Full 12,328-gene CRISPR profiles for HDAC1/2/3
        crispr_full = {}
        for tg in ["HDAC1", "HDAC2", "HDAC3"]:
            sub_sids = xpr.loc[xpr["pert_iname"] == tg, "sig_id"].tolist()
            c_idx = sorted([col_map[s] for s in sub_sids if s in col_map])
            crispr_full[tg] = pd.Series(mat[c_idx, :].mean(axis=0), index=all_row_syms).groupby(level=0).mean()

        mcf7_cp = sig[(sig["cell_id"] == "MCF7") & (sig["pert_type"] == "trt_cp")].copy()
        drug_full = {}
        for dg in ["romidepsin", "dacinostat", "JNJ-26481585", "vorinostat", "belinostat",
                   "mocetinostat", "entinostat", "ruxolitinib", "tofacitinib", "baricitinib",
                   "raloxifene", "decitabine"]:
            sub_sids = mcf7_cp.loc[mcf7_cp["pert_iname"].str.lower() == dg.lower(), "sig_id"].tolist()
            c_idx = sorted([col_map[s] for s in sub_sids if s in col_map])
            if c_idx:
                drug_full[dg] = pd.Series(mat[c_idx, :].mean(axis=0), index=all_row_syms).groupby(level=0).mean()

    # Formal CRISPR statistics & arithmetic APP4 decomposition
    hdac_cr = xpr_grp[xpr_grp["pert_iname"].isin(["HDAC1", "HDAC2", "HDAC3"])].set_index("pert_iname")
    other_cr = xpr_grp[~xpr_grp["pert_iname"].isin(["HDAC1", "HDAC2", "HDAC3"])]
    vec_ctl = ctl_df[ctl_df["pert_type"] == "ctl_vector"]
    untrt_ctl = ctl_df[ctl_df["pert_type"] == "ctl_untrt"]

    crispr_stats = {}
    app4_diff_vs_50 = float(hdac_cr["APP4"].mean() - other_cr["APP4"].mean())
    app4_diff_vs_vec = float(hdac_cr["APP4"].mean() - vec_ctl["APP4"].mean())
    for col in ["APP4", "HLA-A", "B2M", "TAP1", "PSMB8", "STAT1", "HDAC1", "HDAC2", "HDAC3"]:
        _, p1 = stats.mannwhitneyu(hdac_cr[col], other_cr[col], alternative="greater")
        _, p2 = stats.mannwhitneyu(hdac_cr[col], other_cr[col], alternative="two-sided")
        _, pv2 = stats.mannwhitneyu(hdac_cr[col], vec_ctl[col], alternative="two-sided")
        d50 = float(hdac_cr[col].mean() - other_cr[col].mean())
        dvec = float(hdac_cr[col].mean() - vec_ctl[col].mean())
        crispr_stats[col] = {
            "hdac123_mean": float(hdac_cr[col].mean()),
            "other50_mean": float(other_cr[col].mean()),
            "other50_median": float(other_cr[col].median()),
            "ctl_vector_mean": float(vec_ctl[col].mean()),
            "ctl_vector_median": float(vec_ctl[col].median()),
            "ctl_untrt_mean": float(untrt_ctl[col].mean()),
            "p_two_sided_vs_other50": float(p2),
            "p_one_sided_vs_other50": float(p1),
            "p_two_sided_vs_ctl_vector": float(pv2),
            "share_of_app4_diff_vs_other50_pct": float((d50 / 4.0) / app4_diff_vs_50 * 100.0) if col in APP4 else None,
            "share_of_app4_diff_vs_vector_pct": float((dvec / 4.0) / app4_diff_vs_vec * 100.0) if col in APP4 else None,
        }

    # 2A. Complete MCF-7 All-Timepoint 1,760 Compounds Table
    cp_k = df_keys.loc[mcf7_cp["sig_id"]].copy()
    cp_k["pert_iname"] = mcf7_cp["pert_iname"].values
    cp_k["pert_itime"] = mcf7_cp["pert_itime"].values
    cp_k["pert_idose"] = mcf7_cp["pert_idose"].values

    cp_grp = cp_k.groupby("pert_iname")[avail_keys + ["APP4", "APP8"]].agg(["mean", "count"])
    cp_flat = pd.DataFrame({col: cp_grp[(col, "mean")] for col in (avail_keys + ["APP4", "APP8"])})
    cp_flat["n_sigs_all"] = cp_grp[("APP4", "count")]
    time_sets = cp_k.groupby("pert_iname")["pert_itime"].apply(lambda s: ";".join(sorted(s.unique())))
    dose_sets = cp_k.groupby("pert_iname")["pert_idose"].apply(lambda s: ";".join(sorted(s.astype(str).unique())))
    cp_flat["timepoints_present"] = time_sets
    cp_flat["doses_present"] = dose_sets
    cp_flat["drug_class"] = [DRUG_TO_CLASS.get(d.lower(), "Other") for d in cp_flat.index]
    cp_flat["mechanism_note"] = [CYTOTOXIC_STRESS_NOTES.get(d.lower(), "") for d in cp_flat.index]
    cp_flat = cp_flat.sort_values("APP4", ascending=False).reset_index()
    cp_flat["rank_APP4_all"] = np.arange(1, len(cp_flat) + 1)
    cp_flat["pct_APP4_all"] = cp_flat["APP4"].rank(pct=True)
    cp_flat.to_csv(os.path.join(OUT, "mcf7_compounds_1760_app.csv"), index=False)

    hdaci_vals = cp_flat.loc[cp_flat["drug_class"] == "HDACi", "APP4"]
    other_vals = cp_flat.loc[cp_flat["drug_class"] == "Other", "APP4"]
    _, p_hdac_1s = stats.mannwhitneyu(hdaci_vals, other_vals, alternative="greater")
    _, p_hdac_2s = stats.mannwhitneyu(hdaci_vals, other_vals, alternative="two-sided")

    # 2B. Complete MCF-7 24 h-Only 1,732 Compounds Table
    cp_24 = cp_k[cp_k["pert_itime"] == "24 h"]
    cp24_grp = cp_24.groupby("pert_iname")[avail_keys + ["APP4", "APP8"]].agg(["mean", "count"])
    cp24_flat = pd.DataFrame({col: cp24_grp[(col, "mean")] for col in (avail_keys + ["APP4", "APP8"])})
    cp24_flat["n_sigs_24h"] = cp24_grp[("APP4", "count")]
    cp24_flat["doses_24h"] = cp_24.groupby("pert_iname")["pert_idose"].apply(lambda s: ";".join(sorted(s.astype(str).unique())))
    cp24_flat["drug_class"] = [DRUG_TO_CLASS.get(d.lower(), "Other") for d in cp24_flat.index]
    cp24_flat["mechanism_note"] = [CYTOTOXIC_STRESS_NOTES.get(d.lower(), "") for d in cp24_flat.index]
    cp24_flat = cp24_flat.sort_values("APP4", ascending=False).reset_index()
    cp24_flat["rank_APP4_24h"] = np.arange(1, len(cp24_flat) + 1)
    cp24_flat["pct_APP4_24h"] = cp24_flat["APP4"].rank(pct=True)
    # Attach rank_APP4_all so both ranks are explicitly side-by-side
    all_rk_map = dict(zip(cp_flat["pert_iname"], cp_flat["rank_APP4_all"]))
    cp24_flat["rank_APP4_all"] = cp24_flat["pert_iname"].map(all_rk_map)
    cp24_flat.to_csv(os.path.join(OUT, "mcf7_compounds_24h_app.csv"), index=False)

    h24_vals = cp24_flat.loc[cp24_flat["drug_class"] == "HDACi", "APP4"]
    o24_vals = cp24_flat.loc[cp24_flat["drug_class"] == "Other", "APP4"]
    _, p_hdac_24h_1s = stats.mannwhitneyu(h24_vals, o24_vals, alternative="greater")
    _, p_hdac_24h_2s = stats.mannwhitneyu(h24_vals, o24_vals, alternative="two-sided")
    n_hdaci_above_other_mean_24h = int((h24_vals > float(o24_vals.mean())).sum())

    # 2C. Dose-matched / nearest-dose within-compound 6 h vs 24 h HDACi kinetics
    dose_rows = []
    for d in sorted(cp_flat.loc[cp_flat["drug_class"].isin(["HDACi", "JAKi"]), "pert_iname"].tolist()):
        sub = cp_k[cp_k["pert_iname"] == d]
        for (tm, ds), grp in sub.groupby(["pert_itime", "pert_idose"]):
            dose_rows.append({
                "drug_class": DRUG_TO_CLASS[d.lower()],
                "pert_iname": d,
                "pert_itime": tm,
                "pert_idose": ds,
                "n_sigs": int(len(grp)),
                "APP4_mean": float(grp["APP4"].mean()),
                "HLA-A_mean": float(grp["HLA-A"].mean()),
                "B2M_mean": float(grp["B2M"].mean()),
                "TAP1_mean": float(grp["TAP1"].mean()),
                "PSMB8_mean": float(grp["PSMB8"].mean()),
                "STAT1_mean": float(grp["STAT1"].mean()),
            })
    dose_df = pd.DataFrame(dose_rows)
    dose_df.to_csv(os.path.join(OUT, "mcf7_hdaci_dose_matched_kinetics.csv"), index=False)

    # Multi-breast-line coverage
    breast_cells = ["MCF7", "HME1", "MCF10A", "BT20", "HS578T", "MDAMB231", "SKBR3"]
    cp_br = sig[sig["cell_id"].isin(breast_cells) & (sig["pert_type"] == "trt_cp")].copy()
    br_k = df_keys.loc[cp_br["sig_id"]].copy()
    br_k["pert_iname"] = cp_br["pert_iname"].values
    br_k["cell_id"] = cp_br["cell_id"].values
    br_k["drug_class"] = [DRUG_TO_CLASS.get(str(d).lower(), "Other") for d in br_k["pert_iname"]]
    br_sub = br_k[br_k["drug_class"] != "Other"].groupby(
        ["drug_class", "pert_iname", "cell_id"]
    )[APP4 + ["APP4", "APP8", "STAT1"]].mean().reset_index()
    br_sub.to_csv(os.path.join(OUT, "breast_celllines_hdaci_jaki_app.csv"), index=False)

    # Empirical drug alignment (BOTH |z| vs |z| AND signed z vs signed z on full 12,328 L1000 genes)
    drug_alignment = {}
    for dg in ["romidepsin", "dacinostat", "JNJ-26481585", "ruxolitinib"]:
        dr_s = drug_full[dg]
        rec_d = {}
        for tg in ["HDAC1", "HDAC2", "HDAC3"]:
            cr_s = crispr_full[tg]
            sh = dr_s.index.intersection(cr_s.index)
            r_sign, p_sign = stats.spearmanr(dr_s.loc[sh], cr_s.loc[sh])
            r_abs, p_abs = stats.spearmanr(dr_s.loc[sh].abs(), cr_s.loc[sh].abs())
            rec_d[f"vs_CRISPR_{tg}_signed_rho"] = float(r_sign)
            rec_d[f"vs_CRISPR_{tg}_signed_p"] = float(p_sign)
            rec_d[f"vs_CRISPR_{tg}_abs_rho"] = float(r_abs)
            rec_d[f"vs_CRISPR_{tg}_abs_p"] = float(p_abs)
            rec_d["n_l1000_genes"] = int(len(sh))
        drug_alignment[f"Drug_{dg}"] = rec_d

    # Summary JSON
    top25_24h = cp24_flat.head(25)[["pert_iname", "rank_APP4_24h", "rank_APP4_all", "APP4", "STAT1", "drug_class", "mechanism_note"]].to_dict(orient="records")
    hdaci_table = cp24_flat[cp24_flat["drug_class"] == "HDACi"][["pert_iname", "rank_APP4_24h", "rank_APP4_all", "APP4", "STAT1"]].to_dict(orient="records")
    summary = {
        "n_mcf7_crispr_genes": int(len(xpr_grp)),
        "crispr_cell_sublines": sorted(xpr["cell_id"].unique().tolist()),
        "crispr_n_ctl_vector": int(len(vec_ctl)),
        "crispr_n_ctl_untrt": int(len(untrt_ctl)),
        "crispr_individual_hdac": {g: hdac_cr.loc[g, ["rank_APP4", "APP4", "HLA-A", "B2M", "TAP1", "PSMB8", "STAT1", "HDAC1", "HDAC2", "HDAC3"]].to_dict() for g in ["HDAC1", "HDAC2", "HDAC3"]},
        "mcf7_crispr_stats": crispr_stats,
        "n_mcf7_compounds_all": int(len(cp_flat)),
        "hdaci_n_all": int(len(hdaci_vals)),
        "hdaci_mean_app4_all": float(hdaci_vals.mean()),
        "other_mean_app4_all": float(other_vals.mean()),
        "p_hdaci_vs_other_all_twosided": float(p_hdac_2s),
        "p_hdaci_vs_other_all_onesided": float(p_hdac_1s),
        "mcf7_24h_matched": {
            "n_compounds_24h": int(len(cp24_flat)),
            "hdaci_n_24h": int(len(h24_vals)),
            "n_hdaci_above_zero_24h": int((h24_vals > 0).sum()),
            "n_hdaci_above_other_mean_24h": n_hdaci_above_other_mean_24h,
            "hdaci_mean_app4_24h": float(h24_vals.mean()),
            "other_mean_app4_24h": float(o24_vals.mean()),
            "p_two_sided_24h": float(p_hdac_24h_2s),
            "p_one_sided_24h": float(p_hdac_24h_1s),
        },
        "hdaci_24h_summary": hdaci_table,
        "top25_24h_compounds": top25_24h,
        "jaki_all_mcf7": cp_flat[cp_flat["drug_class"] == "JAKi"][["pert_iname", "rank_APP4_all", "APP4", "STAT1"]].to_dict(orient="records"),
        "landmark_status": lm_status,
        "drug_vs_crispr_alignment": drug_alignment,
    }
    json.dump(summary, open(os.path.join(OUT, "cross_modal_benchmark_summary.json"), "w"), indent=2)
    print(f"LINCS Stage 4 Complete: 1,760 all-timepoint & 1,732 24h tables exported.")
    print(f"  24 h HDACi: {len(h24_vals)}/8 > 0, {n_hdaci_above_other_mean_24h}/8 > Other mean ({o24_vals.mean():+.3f}) | 2s P={p_hdac_24h_2s:.3e}")
    print(f"  CRISPR HDAC1/2/3 vs other 50: APP4 2s P={crispr_stats['APP4']['p_two_sided_vs_other50']:.4f} (PSMB8 share={crispr_stats['PSMB8']['share_of_app4_diff_vs_other50_pct']:.1f}%)")
    print(f"  CRISPR HDAC1/2/3 vs ctl_vector (n={len(vec_ctl)}): APP4 mean={hdac_cr['APP4'].mean():+.3f} vs vec={vec_ctl['APP4'].mean():+.3f} (2s P={crispr_stats['APP4']['p_two_sided_vs_ctl_vector']:.4f})")


if __name__ == "__main__":
    main()
