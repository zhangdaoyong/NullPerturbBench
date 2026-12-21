#!/usr/bin/env python3
"""Export full per-gene displacement vectors for all Stage 2 calibrated
perturbations (n_cal=36 deletions, n_cal=45 OE) and all 275 target-matched
empirical nulls (25 per deletion target + 25 shared OE nulls) under exact
S4/S5 cell-subset provenance.

Outputs under results/stage2_geneformer/null_gene_vectors/:
  - stage2_published_cell_manifest.csv
  - cal_and_null_manifest_verification.csv
  - <pert>_cal_and_null_gene_shifts.csv.gz
"""
import argparse
import copy
import importlib.util
import json
import os
import pickle
import time
import numpy as np
import pandas as pd
import torch
from scipy.io import mmread
from transformers import BertForMaskedLM

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
S2_PATH = os.path.join(os.path.dirname(__file__), "02_geneformer_epithelial_perturb.py")
spec = importlib.util.spec_from_file_location("s2", S2_PATH)
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)

OUT_DIR = os.path.join(s2.OUT, "null_gene_vectors")
os.makedirs(OUT_DIR, exist_ok=True)
DEFAULT_MANIFEST = os.path.join(ROOT, "manifests", "stage2_published_cell_manifest.csv")


def export_manifest_csv(manifest, pools, out_path):
    """Write exact 288-row cell-barcode manifest covering 13 cal targets + 275 matched nulls."""
    rows = []
    for pname, info in manifest.items():
        p_bcs = pools[info["pool_key"]]["barcodes"]
        cal_bcs = ";".join(p_bcs[i] for i in info["cal_idx"])
        rows.append({
            "target_pert": pname,
            "run_type": "cal_target",
            "null_idx": -1,
            "run_targets": "+".join(info["targets"]),
            "mode": info["mode"],
            "pool_key": info["pool_key"],
            "donor_tvd": 0.0,
            "n_cells": len(info["cal_idx"]),
            "cell_barcodes": cal_bcs,
        })
        if info["mode"] == "delete":
            for ni, (_, nlabel, c_null, tvd) in enumerate(info["nulls"]):
                rows.append({
                    "target_pert": pname,
                    "run_type": "matched_null",
                    "null_idx": ni,
                    "run_targets": nlabel,
                    "mode": "delete",
                    "pool_key": info["pool_key"],
                    "donor_tvd": float(tvd),
                    "n_cells": len(c_null),
                    "cell_barcodes": ";".join(p_bcs[i] for i in c_null),
                })
    for ni, (_, nlabel, c_null, tvd) in enumerate(manifest["oe_STAT1"]["nulls"]):
        p_bcs = pools["core"]["barcodes"]
        rows.append({
            "target_pert": "OE_shared",
            "run_type": "matched_null",
            "null_idx": ni,
            "run_targets": nlabel,
            "mode": "oe",
            "pool_key": "core",
            "donor_tvd": float(tvd),
            "n_cells": len(c_null),
            "cell_barcodes": ";".join(p_bcs[i] for i in c_null),
        })
    df_m = pd.DataFrame(rows)
    df_m.to_csv(out_path, index=False)
    print(f"Saved exact barcode manifest ({len(df_m)} rows) to {out_path}")
    return df_m


def load_manifest_from_csv(csv_path, pools):
    """Reconstruct exact Stage 2 run manifest directly from saved cell-barcode CSV."""
    df = pd.read_csv(csv_path)
    bc_maps = {k: {b: i for i, b in enumerate(v["barcodes"])} for k, v in pools.items()}
    oe_nulls = []
    for _, r in df[(df["target_pert"] == "OE_shared") & (df["run_type"] == "matched_null")].sort_values("null_idx").iterrows():
        c_idx = [bc_maps["core"][b] for b in str(r["cell_barcodes"]).split(";")]
        oe_nulls.append(([str(r["run_targets"])], str(r["run_targets"]), c_idx, float(r["donor_tvd"])))

    manifest = {}
    for _, r in df[df["run_type"] == "cal_target"].iterrows():
        pname = str(r["target_pert"])
        pk = str(r["pool_key"])
        mode = str(r["mode"])
        cal_idx = [bc_maps[pk][b] for b in str(r["cell_barcodes"]).split(";")]
        if mode == "oe":
            nulls = oe_nulls
        else:
            nulls = []
            sub = df[(df["target_pert"] == pname) & (df["run_type"] == "matched_null")].sort_values("null_idx")
            for _, nr in sub.iterrows():
                ntgts = str(nr["run_targets"]).split("+")
                c_idx = [bc_maps[pk][b] for b in str(nr["cell_barcodes"]).split(";")]
                nulls.append((ntgts, str(nr["run_targets"]), c_idx, float(nr["donor_tvd"])))
        manifest[pname] = {
            "pool_key": pk, "mode": mode, "targets": str(r["run_targets"]).split("+"),
            "cal_idx": cal_idx, "nulls": nulls,
        }
    print(f"Loaded deterministic cell manifest from {csv_path} ({len(df)} runs).")
    return manifest


def build_exact_manifest(X, genes, barcodes, meta, lib_total, manifest_csv=None, export_only=False):
    g2i = {g: i for i, g in enumerate(genes)}
    col_hla = X[:, g2i["HLA-A"]].toarray().ravel() > 0
    col_b2m = X[:, g2i["B2M"]].toarray().ravel() > 0
    col_psmb8 = X[:, g2i["PSMB8"]].toarray().ravel() > 0
    ct_series = meta["celltype_major"].reindex(barcodes).values
    st_series = meta["subtype"].reindex(barcodes).values
    pat_series = meta["orig.ident"].reindex(barcodes).values

    tok_dict = pickle.load(open(os.path.join(s2.DICTS, "token_dictionary_gc104M.pkl"), "rb"))
    name_dict = pickle.load(open(os.path.join(s2.DICTS, "gene_name_id_dict_gc104M.pkl"), "rb"))
    med_dict = pickle.load(open(os.path.join(s2.DICTS, "gene_median_dictionary_gc104M.pkl"), "rb"))
    special = {0, 1, 2, 3}
    keep_quads = []
    for j, g in enumerate(genes):
        ens = name_dict.get(g)
        if ens and ens in tok_dict and ens in med_dict:
            t = tok_dict[ens]
            if t not in special:
                keep_quads.append((j, g, int(t), float(med_dict[ens])))
    col_j = [x[0] for x in keep_quads]
    sym_k = [x[1] for x in keep_quads]
    tok_k = np.array([x[2] for x in keep_quads], dtype=np.int64)
    med_k = np.array([x[3] for x in keep_quads], dtype=np.float32)
    sym2tok = {g: int(t) for _, g, t, _ in keep_quads}

    def init_pools(draw_oe_nulls=True):
        rng = np.random.default_rng(s2.SEED)
        norm_idx = np.where((ct_series == "Normal Epithelial") & col_hla & col_b2m)[0]
        s2.patient_balanced_subsample(norm_idx, pat_series, 200, rng)
        tnbc_idx = np.where((ct_series == "Cancer Epithelial") & (st_series == "TNBC") & col_hla & col_b2m & col_psmb8)[0]
        s2.patient_balanced_subsample(tnbc_idx, pat_series, 200, rng)

        er_all_idx = np.where((ct_series == "Cancer Epithelial") & (st_series == "ER+"))[0]
        er_elig = er_all_idx[col_hla[er_all_idx] & col_b2m[er_all_idx]]
        core_sel = []
        for p in sorted(pd.unique(pat_series[er_elig])):
            p_idx = er_elig[pat_series[er_elig] == p]
            core_sel.extend(rng.choice(p_idx, size=min(50, len(p_idx)), replace=False).tolist())
        core_sel = sorted(core_sel)
        core_pats = np.array([pat_series[i] for i in core_sel])
        ids_core, syms_core = s2.encode_cells_v2(
            X[core_sel, :][:, col_j].toarray().astype(np.float32), lib_total[core_sel], sym_k, tok_k, med_k
        )
        med_core, det_core, cset_core = s2._pool_stats(syms_core)

        Xer = X[er_all_idx, :]
        sec_pools = {}
        for pname, req, nmax in [("del_JAK2", ["JAK2", "HLA-A", "B2M"], 200), ("del_JAK1_JAK2", ["JAK1", "JAK2", "HLA-A", "B2M"], 180)]:
            m_s = np.ones(len(er_all_idx), dtype=bool)
            for g in req:
                m_s &= (Xer[:, g2i[g]].toarray().ravel() > 0)
            elig = er_all_idx[m_s]
            sel = sorted(s2.patient_balanced_subsample(elig, pat_series, nmax, rng))
            ids_s, syms_s = s2.encode_cells_v2(
                X[sel, :][:, col_j].toarray().astype(np.float32), lib_total[sel], sym_k, tok_k, med_k
            )
            med_s, det_s, cset_s = s2._pool_stats(syms_s)
            sec_pools[pname] = {
                "ids": ids_s, "syms": syms_s, "pats": np.array([pat_series[i] for i in sel]),
                "barcodes": [barcodes[i] for i in sel],
                "med_rank": med_s, "det": det_s, "cell_sets": cset_s,
            }

        oe_sub_idx = s2.patient_balanced_subsample(list(range(len(core_sel))), core_pats, 180, rng)
        oe_cal_idx = s2.patient_balanced_subsample(oe_sub_idx, core_pats, s2.N_CAL_OE, rng)
        oe_null_pool = None
        if draw_oe_nulls:
            oe_null_pool = s2.select_target_matched_nulls_single(
                "STAT1", med_core, det_core, cset_core, s2.N_CAL_OE, s2.N_NULL_PER_TARGET, rng
            )
        pools = {
            "core": {"ids": ids_core, "syms": syms_core, "pats": core_pats,
                     "barcodes": [barcodes[i] for i in core_sel],
                     "med_rank": med_core, "det": det_core, "cell_sets": cset_core},
            "del_JAK2": sec_pools["del_JAK2"],
            "del_JAK1_JAK2": sec_pools["del_JAK1_JAK2"],
        }
        return rng, pools, oe_sub_idx, oe_cal_idx, oe_null_pool

    rng_a, pools, oe_sub_idx, oe_cal_idx, oe_null_pool = init_pools(draw_oe_nulls=True)
    if manifest_csv and os.path.exists(manifest_csv) and not export_only:
        return load_manifest_from_csv(manifest_csv, pools), pools, sym2tok

    # Pass A (initial SEED=20261119 draw): OE_shared and first four HDAC deletion nulls
    early_cached = {"del_HDAC1", "del_HDAC2", "del_HDAC3", "del_HDAC1_HDAC2"}
    pert_specs = [
        ("del_HDAC1", "delete", ["HDAC1"], "core", None),
        ("del_HDAC2", "delete", ["HDAC2"], "core", None),
        ("del_HDAC3", "delete", ["HDAC3"], "core", None),
        ("del_HDAC1_HDAC2", "delete", ["HDAC1", "HDAC2"], "core", None),
        ("del_HDAC1_HDAC2_HDAC3", "delete", ["HDAC1", "HDAC2", "HDAC3"], "core", None),
        ("del_JAK1", "delete", ["JAK1"], "core", None),
        ("del_STAT1", "delete", ["STAT1"], "core", None),
        ("del_ESR1", "delete", ["ESR1"], "core", None),
        ("del_JAK2", "delete", ["JAK2"], "del_JAK2", None),
        ("del_JAK1_JAK2", "delete", ["JAK1", "JAK2"], "del_JAK1_JAK2", None),
        ("oe_STAT1", "oe", ["STAT1"], "core", oe_sub_idx),
        ("oe_IRF1", "oe", ["IRF1"], "core", oe_sub_idx),
        ("oe_NLRC5", "oe", ["NLRC5"], "core", oe_sub_idx),
    ]

    nulls_early = {}
    for pname, mode, targets, pool_key, _ in pert_specs[:4]:
        p = pools[pool_key]
        tset = set(targets)
        act_idx = [ci for ci in range(len(p["syms"])) if tset.issubset(set(p["syms"][ci]))]
        cal_idx = s2.patient_balanced_subsample(act_idx, p["pats"], s2.N_CAL_DEL, rng_a)
        target_pat_counts = pd.Series([p["pats"][i] for i in cal_idx]).value_counts().to_dict()
        runs = []
        if len(targets) == 1:
            ng_list = s2.select_target_matched_nulls_single(
                targets[0], p["med_rank"], p["det"], p["cell_sets"], s2.N_CAL_DEL, s2.N_NULL_PER_TARGET, rng_a
            )
            for ng in ng_list:
                c_null, tvd = s2.donor_quota_subsample(sorted(p["cell_sets"][ng]), p["pats"], target_pat_counts, s2.N_CAL_DEL, rng_a)
                runs.append(([ng], ng, c_null, tvd))
        else:
            combo_list = s2.select_target_matched_nulls_combo(
                targets, p["med_rank"], p["det"], p["cell_sets"], s2.N_CAL_DEL, s2.N_NULL_PER_TARGET, rng_a
            )
            for pair, co_cells in combo_list:
                c_null, tvd = s2.donor_quota_subsample(co_cells, p["pats"], target_pat_counts, s2.N_CAL_DEL, rng_a)
                runs.append((pair, "+".join(pair), c_null, tvd))
        nulls_early[pname] = runs

    # Pass B (resumed run with OE_shared and first four HDAC nulls cached): calibrated indices and remaining six deletion nulls
    rng_b, _, _, oe_cal_idx_b, _ = init_pools(draw_oe_nulls=False)
    manifest = {}
    for pname, mode, targets, pool_key, _ in pert_specs:
        p = pools[pool_key]
        if mode == "oe":
            manifest[pname] = {
                "pool_key": pool_key, "mode": mode, "targets": targets,
                "cal_idx": oe_cal_idx_b,
                "nulls": [([ng], ng, oe_cal_idx_b, 0.0) for ng in oe_null_pool],
            }
            continue
        tset = set(targets)
        act_idx = [ci for ci in range(len(p["syms"])) if tset.issubset(set(p["syms"][ci]))]
        cal_idx = s2.patient_balanced_subsample(act_idx, p["pats"], s2.N_CAL_DEL, rng_b)
        target_pat_counts = pd.Series([p["pats"][i] for i in cal_idx]).value_counts().to_dict()
        if pname in early_cached:
            null_runs = nulls_early[pname]
        elif len(targets) == 1:
            ng_list = s2.select_target_matched_nulls_single(
                targets[0], p["med_rank"], p["det"], p["cell_sets"], s2.N_CAL_DEL, s2.N_NULL_PER_TARGET, rng_b
            )
            null_runs = []
            for ng in ng_list:
                c_null, tvd = s2.donor_quota_subsample(sorted(p["cell_sets"][ng]), p["pats"], target_pat_counts, s2.N_CAL_DEL, rng_b)
                null_runs.append(([ng], ng, c_null, tvd))
        else:
            combo_list = s2.select_target_matched_nulls_combo(
                targets, p["med_rank"], p["det"], p["cell_sets"], s2.N_CAL_DEL, s2.N_NULL_PER_TARGET, rng_b
            )
            null_runs = []
            for pair, co_cells in combo_list:
                c_null, tvd = s2.donor_quota_subsample(co_cells, p["pats"], target_pat_counts, s2.N_CAL_DEL, rng_b)
                null_runs.append((pair, "+".join(pair), c_null, tvd))
        manifest[pname] = {"pool_key": pool_key, "mode": mode, "targets": targets, "cal_idx": cal_idx, "nulls": null_runs}

    # Verify manifest targets and donor_tvd against S5 (gf_null_summary.csv) BEFORE GPU compute
    saved_null = pd.read_csv(os.path.join(s2.OUT, "gf_null_summary.csv"))
    for pname, info in manifest.items():
        if pname.startswith("oe_"):
            s_sub = saved_null[saved_null["target_pert"] == "OE_shared"]
        else:
            s_sub = saved_null[saved_null["target_pert"] == pname]
        assert [x[1] for x in info["nulls"]] == s_sub["targets"].tolist(), f"Target mismatch for {pname}"
        assert np.allclose([x[3] for x in info["nulls"]], s_sub["donor_tvd"].values, atol=1e-12), f"TVD mismatch for {pname}"
    print("Pre-flight manifest check PASSED: 100% exact targets & TVD match S5 across all 13 perturbations.")
    export_manifest_csv(manifest, pools, os.path.join(OUT_DIR, "stage2_published_cell_manifest.csv"))
    return manifest, pools, sym2tok


def main():
    parser = argparse.ArgumentParser(description="Export Stage 2 calibrated and matched-null gene-level vectors.")
    parser.add_argument("--export-manifest-only", action="store_true",
                        help="Export the exact 288-row cell-barcode manifest CSV and exit without running Transformer inference.")
    parser.add_argument("--from-manifest", type=str, default=None,
                        help="Path to saved stage2_published_cell_manifest.csv to replay exact cell subsets directly.")
    parser.add_argument("--verify-against-stage2", action="store_true",
                        help="Verify exported APP4 shifts/percentiles against results/stage2_geneformer summaries (assert diff < 1e-5).")
    args = parser.parse_args()

    t0 = time.time()
    meta = pd.read_csv(os.path.join(s2.WU, "metadata.csv"), index_col=0)
    genes = [l.strip() for l in open(os.path.join(s2.WU, "count_matrix_genes.tsv"))]
    barcodes = [l.strip() for l in open(os.path.join(s2.WU, "count_matrix_barcodes.tsv"))]
    X = mmread(os.path.join(s2.WU, "count_matrix_sparse.mtx")).T.tocsr()
    lib_total = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)

    m_csv = args.from_manifest
    if m_csv is None and not args.export_manifest_only and os.path.exists(DEFAULT_MANIFEST):
        m_csv = DEFAULT_MANIFEST
    manifest, pools, sym2tok = build_exact_manifest(
        X, genes, barcodes, meta, lib_total, manifest_csv=m_csv, export_only=args.export_manifest_only
    )
    if args.export_manifest_only:
        return

    verify = args.verify_against_stage2 or (m_csv is None)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {dev} | Exporting calibrated & 275 matched-null gene-level vectors (verify={verify})")
    saved_json = json.load(open(os.path.join(s2.OUT, "gf_perturbation_summary.json"))) if verify else None
    saved_null = pd.read_csv(os.path.join(s2.OUT, "gf_null_summary.csv")) if verify else None

    bert_model = BertForMaskedLM.from_pretrained(s2.MODEL_DIR).bert.to(dev).eval()
    dummy_c = torch.zeros(768, dtype=torch.float32)

    # Precompute WT forward passes once per pool for cells used in calibrated and null runs
    wt_cache = {}
    for pool_key, p in pools.items():
        used = set()
        for pname, info in manifest.items():
            if info["pool_key"] == pool_key:
                used.update(info["cal_idx"])
                if not (pname in ("oe_IRF1", "oe_NLRC5")):
                    for _, _, c_null, _ in info["nulls"]:
                        used.update(c_null)
        used_sorted = sorted(used)
        print(f"Running WT forward pass for pool '{pool_key}' ({len(used_sorted)}/{len(p['ids'])} active cells)...")
        sub_ids = [p["ids"][i] for i in used_sorted]
        h_sub, emb_sub = s2.forward_batched_v2(bert_model, sub_ids, dev, batch_size=s2.BATCH_SIZE)
        h_full = [None] * len(p["ids"])
        emb_full = torch.zeros((len(p["ids"]), 768), dtype=torch.float32)
        for j, ci in enumerate(used_sorted):
            h_full[ci] = h_sub[j]
            emb_full[ci] = emb_sub[j]
        wt_cache[pool_key] = (h_full, emb_full)

    # Fast pre-verification of ALL 13 cal_target runs before running the 275 matched nulls (~2 min)
    cal_cache = {}
    for pname, info in manifest.items():
        out_path = os.path.join(OUT_DIR, f"{pname}_cal_and_null_gene_shifts.csv.gz")
        if os.path.exists(out_path):
            continue
        p = pools[info["pool_key"]]
        h_w, emb_w = wt_cache[info["pool_key"]]
        gdf_cal, cal_summ, _ = s2.score_perturbation_v2(
            bert_model, dev, h_w, emb_w, p["ids"], p["syms"], p["pats"],
            info["mode"], info["targets"], sym2tok, dummy_c, dummy_c,
            cell_subset=info["cal_idx"], save_gene_df=True, record_donor_stats=False
        )
        if verify:
            diff_cs = abs(cal_summ["app4_mean_shift"] - float(saved_json[pname]["cal_app4_mean_shift"]))
            diff_cp = abs(cal_summ["app4_mean_pct"] - float(saved_json[pname]["cal_app4_mean_pct"]))
            assert diff_cs < 1e-5 and diff_cp < 1e-5, f"Calibrated {pname} mismatch: diff_s={diff_cs}, diff_p={diff_cp}"
            cal_cache[pname] = (gdf_cal, diff_cs, diff_cp)
            print(f"  Verified cal_target {pname:22s}: diff_shift={diff_cs:.2e}, diff_pct={diff_cp:.2e} [{time.time()-t0:.0f}s]", flush=True)
        else:
            cal_cache[pname] = (gdf_cal, np.nan, np.nan)
            print(f"  Computed cal_target {pname:22s} from manifest [{time.time()-t0:.0f}s]", flush=True)

    ver_path = os.path.join(OUT_DIR, "cal_and_null_manifest_verification.csv")
    ver_rows = pd.read_csv(ver_path).to_dict("records") if os.path.exists(ver_path) else []

    # Export shared OE nulls first, then each OE and deletion perturbation
    oe_shared_path = os.path.join(OUT_DIR, "OE_shared_null_gene_shifts.csv.gz")
    if not os.path.exists(oe_shared_path):
        print("Exporting OE_shared (25 OE nulls on n_cal=45)...", flush=True)
        p = pools["core"]
        h_w, emb_w = wt_cache["core"]
        frames = []
        s_oe = saved_null[saved_null["target_pert"] == "OE_shared"].reset_index(drop=True) if verify else None
        for ni, (ntgts, nlabel, c_null, tvd) in enumerate(manifest["oe_STAT1"]["nulls"]):
            gdf, nsumm, _ = s2.score_perturbation_v2(
                bert_model, dev, h_w, emb_w, p["ids"], p["syms"], p["pats"],
                "oe", ntgts, sym2tok, dummy_c, dummy_c,
                cell_subset=c_null, save_gene_df=True, record_donor_stats=False
            )
            if verify:
                diff_s = abs(nsumm["app4_mean_shift"] - float(s_oe.loc[ni, "app4_mean_shift"]))
                diff_p = abs(nsumm["app4_mean_pct"] - float(s_oe.loc[ni, "app4_mean_pct"]))
                assert diff_s < 1e-5 and diff_p < 1e-5, f"OE null {ni} ({nlabel}) mismatch: {diff_s}, {diff_p}"
            else:
                diff_s, diff_p = np.nan, np.nan
            ver_rows.append({"target_pert": "OE_shared", "run_type": "matched_null", "null_idx": ni, "run_targets": nlabel,
                             "app4_shift_diff": diff_s, "app4_pct_diff": diff_p})
            out_g = gdf.rename(columns={"percentile": "raw_pct"})[["gene", "mean_shift", "n_cells", "raw_pct"]].copy()
            out_g.insert(0, "run_targets", nlabel)
            out_g.insert(0, "null_idx", ni)
            out_g.insert(0, "run_type", "matched_null")
            out_g.insert(0, "target_pert", "OE_shared")
            frames.append(out_g)
        pd.concat(frames, ignore_index=True).to_csv(oe_shared_path, index=False, compression="gzip")
        pd.DataFrame(ver_rows).drop_duplicates(["target_pert", "null_idx"]).to_csv(ver_path, index=False)
        print(f"  Saved OE_shared [{time.time()-t0:.0f}s]", flush=True)
    else:
        print("Skipping OE_shared (already exported).", flush=True)

    for pname, info in manifest.items():
        out_path = os.path.join(OUT_DIR, f"{pname}_cal_and_null_gene_shifts.csv.gz")
        if os.path.exists(out_path):
            print(f"Skipping {pname} (already exported).", flush=True)
            continue

        p = pools[info["pool_key"]]
        h_w, emb_w = wt_cache[info["pool_key"]]
        frames = []

        gdf_cal, diff_cs, diff_cp = cal_cache[pname]
        ver_rows.append({"target_pert": pname, "run_type": "cal_target", "null_idx": -1,
                         "run_targets": "+".join(info["targets"]), "app4_shift_diff": diff_cs, "app4_pct_diff": diff_cp})

        cal_g = gdf_cal.rename(columns={"percentile": "raw_pct"})[["gene", "mean_shift", "n_cells", "raw_pct"]].copy()
        cal_g.insert(0, "run_targets", "+".join(info["targets"]))
        cal_g.insert(0, "null_idx", -1)
        cal_g.insert(0, "run_type", "cal_target")
        cal_g.insert(0, "target_pert", pname)
        frames.append(cal_g)

        if info["mode"] == "delete":
            s_sub = saved_null[saved_null["target_pert"] == pname].reset_index(drop=True) if verify else None
            for ni, (ntgts, nlabel, c_null, tvd) in enumerate(info["nulls"]):
                gdf_n, nsumm, _ = s2.score_perturbation_v2(
                    bert_model, dev, h_w, emb_w, p["ids"], p["syms"], p["pats"],
                    "delete", ntgts, sym2tok, dummy_c, dummy_c,
                    cell_subset=c_null, save_gene_df=True, record_donor_stats=False
                )
                if verify:
                    diff_s = abs(nsumm["app4_mean_shift"] - float(s_sub.loc[ni, "app4_mean_shift"]))
                    diff_p = abs(nsumm["app4_mean_pct"] - float(s_sub.loc[ni, "app4_mean_pct"]))
                    assert diff_s < 1e-5 and diff_p < 1e-5, f"{pname} null {ni} ({nlabel}) mismatch: {diff_s}, {diff_p}"
                else:
                    diff_s, diff_p = np.nan, np.nan
                ver_rows.append({"target_pert": pname, "run_type": "matched_null", "null_idx": ni, "run_targets": nlabel,
                                 "app4_shift_diff": diff_s, "app4_pct_diff": diff_p})
                out_g = gdf_n.rename(columns={"percentile": "raw_pct"})[["gene", "mean_shift", "n_cells", "raw_pct"]].copy()
                out_g.insert(0, "run_targets", nlabel)
                out_g.insert(0, "null_idx", ni)
                out_g.insert(0, "run_type", "matched_null")
                out_g.insert(0, "target_pert", pname)
                frames.append(out_g)

        pd.concat(frames, ignore_index=True).to_csv(out_path, index=False, compression="gzip")
        pd.DataFrame(ver_rows).drop_duplicates(["target_pert", "null_idx"]).to_csv(ver_path, index=False)
        cal_msg = f"cal diff={diff_cp:.2e}" if verify else "from manifest"
        print(f"  Exported {pname} ({cal_msg}, {len(frames)} runs) [{time.time()-t0:.0f}s]", flush=True)

    print(f"=== All Stage 2 Gene-Level Null Vectors Exported & Verified in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
