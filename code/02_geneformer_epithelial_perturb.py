#!/usr/bin/env python3
"""Stage 2: Zero-shot Geneformer-V2-104M perturbations with
target-specific matched nulls (matched on pool, donor proportions, sample size,
V2 token rank, and detection rate), calibrated HK4 negative control,
per-donor stability summaries, and BH-FDR correction.

Outputs under results/stage2_geneformer/:
  - er_core_pool_cells.csv
  - gf_<pert_name>_gene_shifts.csv
  - gf_donor_stability.csv
  - gf_null_summary.csv
  - gf_perturbation_summary.json
"""
import json
import os
import pickle
import time
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.io import mmread
from statsmodels.stats.multitest import multipletests
from transformers import BertForMaskedLM

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WU = os.path.join(ROOT, "data/processed/scrna_wu/Wu_etal_2021_BRCA_scRNASeq")
DICTS = os.path.expanduser("~/.cache/geneformer/gf_dicts/geneformer")
MODEL_DIR = os.path.expanduser("~/.cache/geneformer/Geneformer-V2-104M")
OUT = os.path.join(ROOT, "results/stage2_geneformer")
os.makedirs(OUT, exist_ok=True)

SEED = 20261119
PAD_ID = 0
CLS_ID = 2
EOS_ID = 3
MAX_LEN = 4096
EMB_LAYER_IDX = -2
BATCH_SIZE = 8

N_NULL_PER_TARGET = 25
N_CAL_DEL = 36
N_CAL_OE = 45

APP4 = ["HLA-A", "B2M", "TAP1", "PSMB8"]
APP13 = [
    "HLA-A", "HLA-B", "HLA-C", "HLA-DRB1", "HLA-DRB5", "HLA-DPA1",
    "HLA-DPB1", "CD74", "PSMB9", "PSMB8", "TAP1", "TAP2", "B2M"
]
HK_GENES = ["ACTB", "GAPDH", "RPLP0", "HPRT1"]
EXCLUDE_NULL = set(APP13 + HK_GENES + [
    "HDAC1", "HDAC2", "HDAC3", "HDAC6", "HDAC4", "HDAC5", "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11",
    "ESR1", "FOXA1", "GATA3", "JAK1", "JAK2", "STAT1", "IRF1", "NLRC5", "CIITA"
])


def encode_cells_v2(C, lib_all, sym_k, tok_k, med_k, max_len=MAX_LEN):
    max_genes = max_len - 2
    ids_list, syms_list = [], []
    for i in range(C.shape[0]):
        row = C[i]
        nz = np.where(row > 0)[0]
        if len(nz) == 0:
            ids_list.append([CLS_ID, EOS_ID])
            syms_list.append([])
            continue
        norm_vals = (row[nz] / max(float(lib_all[i]), 1.0) * 1e4) / med_k[nz]
        order = nz[np.argsort(-norm_vals, kind="stable")][:max_genes]
        ids_list.append([CLS_ID] + [int(tok_k[k]) for k in order] + [EOS_ID])
        syms_list.append([sym_k[k] for k in order])
    return ids_list, syms_list


@torch.no_grad()
def forward_batched_v2(bert_model, token_lists, dev, batch_size=BATCH_SIZE):
    n = len(token_lists)
    order = sorted(range(n), key=lambda i: len(token_lists[i]))
    all_h = [None] * n
    cell_embs = [None] * n
    for s in range(0, n, batch_size):
        idxs = order[s: s + batch_size]
        mlen = max(len(token_lists[i]) for i in idxs)
        ids = torch.full((len(idxs), mlen), PAD_ID, dtype=torch.long, device=dev)
        mask = torch.zeros((len(idxs), mlen), dtype=torch.long, device=dev)
        for bi, ci in enumerate(idxs):
            seq = token_lists[ci]
            L = len(seq)
            ids[bi, :L] = torch.tensor(seq, dtype=torch.long, device=dev)
            mask[bi, :L] = 1
        out = bert_model(
            input_ids=ids, attention_mask=mask, output_hidden_states=True
        ).hidden_states[EMB_LAYER_IDX]
        for bi, ci in enumerate(idxs):
            L = len(token_lists[ci])
            h_seq = out[bi, :L].detach().cpu()
            all_h[ci] = h_seq
            cell_embs[ci] = h_seq[1:L - 1].mean(dim=0) if L > 2 else h_seq[0]
    return all_h, torch.stack(cell_embs, dim=0)


def apply_perturbation_v2(ids_wt, syms_wt, mode, targets, sym2tok, max_len=MAX_LEN):
    tset = set(targets)
    if mode == "delete":
        new_ids = [CLS_ID]
        new_syms = []
        for s, tid in zip(syms_wt, ids_wt[1:-1]):
            if s not in tset:
                new_ids.append(tid)
                new_syms.append(s)
        new_ids.append(EOS_ID)
        return new_ids, new_syms
    elif mode == "oe":
        rem_ids, rem_syms = [], []
        for s, tid in zip(syms_wt, ids_wt[1:-1]):
            if s not in tset:
                rem_ids.append(tid)
                rem_syms.append(s)
        ins_ids = [int(sym2tok[t]) for t in targets]
        ins_syms = list(targets)
        max_genes = max_len - 2
        comb_ids = (ins_ids + rem_ids)[:max_genes]
        comb_syms = (ins_syms + rem_syms)[:max_genes]
        return [CLS_ID] + comb_ids + [EOS_ID], comb_syms
    raise ValueError(mode)


def patient_balanced_subsample(indices, pats_arr, max_n, rng):
    if len(indices) <= max_n:
        return list(indices)
    by_pat = {}
    for idx in indices:
        by_pat.setdefault(pats_arr[idx], []).append(idx)
    for p in by_pat:
        rng.shuffle(by_pat[p])
    chosen = []
    pat_keys = sorted(by_pat.keys())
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


def donor_quota_subsample(cand_indices, pats_arr, target_counts, n_pick, rng):
    """Select n_pick indices matching donor distribution target_counts (minimizing TVD)."""
    by_pat = {}
    for ci in cand_indices:
        by_pat.setdefault(pats_arr[ci], []).append(ci)
    for p in by_pat:
        rng.shuffle(by_pat[p])

    tot_t = sum(target_counts.values())
    ideal = {p: target_counts.get(p, 0) / tot_t * n_pick for p in target_counts}
    quotas = {p: min(len(by_pat.get(p, [])), int(np.floor(ideal.get(p, 0.0)))) for p in by_pat}
    chosen = []
    used_pat = {}
    for p, q in quotas.items():
        if q > 0:
            chosen.extend(by_pat[p][:q])
            used_pat[p] = q
        else:
            used_pat[p] = 0

    # Fill remainder greedily prioritizing donors furthest below ideal share (or highest remaining capacity)
    while len(chosen) < n_pick:
        rem_pats = [p for p in by_pat if used_pat[p] < len(by_pat[p])]
        if not rem_pats:
            break
        rem_pats.sort(key=lambda p: (ideal.get(p, 0.0) - used_pat[p], len(by_pat[p]) - used_pat[p]), reverse=True)
        p_best = rem_pats[0]
        chosen.append(by_pat[p_best][used_pat[p_best]])
        used_pat[p_best] += 1

    chosen = sorted(chosen)
    obs_dist = pd.Series([pats_arr[i] for i in chosen]).value_counts(normalize=True).to_dict()
    tgt_dist = {p: c / tot_t for p, c in target_counts.items()}
    all_p = set(obs_dist) | set(tgt_dist)
    tvd = 0.5 * sum(abs(obs_dist.get(p, 0.0) - tgt_dist.get(p, 0.0)) for p in all_p)
    return chosen, float(tvd)


def score_perturbation_v2(
    bert_model, dev, h_wt_list, emb_wt, ids_wt_list, syms_wt_list, pats_arr,
    mode, targets, sym2tok, centroid_norm, centroid_tnbc,
    cell_subset=None, save_gene_df=True, record_donor_stats=False
):
    tset = set(targets)
    cand_indices = list(range(len(syms_wt_list))) if cell_subset is None else list(cell_subset)
    pt_ids_list, pt_syms_list, valid_idx = [], [], []
    for ci in cand_indices:
        syms = syms_wt_list[ci]
        if mode == "delete" and not tset.issubset(set(syms)):
            continue
        p_ids, p_syms = apply_perturbation_v2(ids_wt_list[ci], syms, mode, targets, sym2tok)
        pt_ids_list.append(p_ids)
        pt_syms_list.append(p_syms)
        valid_idx.append(ci)

    if not valid_idx:
        return None, None, []

    h_pt_list, emb_pt = forward_batched_v2(bert_model, pt_ids_list, dev)

    acc = {}
    donor_acc = {}
    t_cos_norm_wt, t_cos_norm_pt = [], []
    t_cos_tnbc_wt, t_cos_tnbc_pt = [], []

    for out_i, ci in enumerate(valid_idx):
        h_w = h_wt_list[ci]
        h_p = h_pt_list[out_i]
        ids_w = ids_wt_list[ci]
        syms_w = syms_wt_list[ci]
        ids_p = pt_ids_list[out_i]
        pat = pats_arr[ci]

        pt_pos = {}
        for pos in range(1, len(ids_p) - 1):
            tid = ids_p[pos]
            if tid not in pt_pos:
                pt_pos[tid] = pos

        w_idx, p_idx, g_syms = [], [], []
        for pos_w in range(1, len(ids_w) - 1):
            s = syms_w[pos_w - 1]
            if s in tset:
                continue
            tid = ids_w[pos_w]
            if tid in pt_pos:
                w_idx.append(pos_w)
                p_idx.append(pt_pos[tid])
                g_syms.append(s)

        if w_idx:
            cos_vals = torch.nn.functional.cosine_similarity(h_w[w_idx], h_p[p_idx], dim=1).numpy()
            shifts = 1.0 - cos_vals
            if record_donor_stats:
                dmap = donor_acc.setdefault(pat, {})
            for s, d in zip(g_syms, shifts):
                cur = acc.get(s)
                if cur is None:
                    acc[s] = [float(d), 1]
                else:
                    cur[0] += float(d)
                    cur[1] += 1
                if record_donor_stats:
                    dc = dmap.get(s)
                    if dc is None:
                        dmap[s] = [float(d), 1]
                    else:
                        dc[0] += float(d)
                        dc[1] += 1

        ew = emb_wt[ci]
        ep = emb_pt[out_i]
        t_cos_norm_wt.append(torch.nn.functional.cosine_similarity(ew, centroid_norm, dim=0).item())
        t_cos_norm_pt.append(torch.nn.functional.cosine_similarity(ep, centroid_norm, dim=0).item())
        t_cos_tnbc_wt.append(torch.nn.functional.cosine_similarity(ew, centroid_tnbc, dim=0).item())
        t_cos_tnbc_pt.append(torch.nn.functional.cosine_similarity(ep, centroid_tnbc, dim=0).item())

    gene_df = pd.DataFrame(
        [(g, v[0] / v[1], v[1]) for g, v in acc.items()],
        columns=["gene", "mean_shift", "n_cells"]
    ).sort_values("mean_shift", ascending=False).reset_index(drop=True)
    gene_df["percentile"] = gene_df["mean_shift"].rank(pct=True)

    g_map = gene_df.set_index("gene")
    app4_vals = [float(g_map.loc[g, "mean_shift"]) for g in APP4 if g in g_map.index]
    app4_pcts = [float(g_map.loc[g, "percentile"]) for g in APP4 if g in g_map.index]
    app13_vals = [float(g_map.loc[g, "mean_shift"]) for g in APP13 if g in g_map.index]
    app13_pcts = [float(g_map.loc[g, "percentile"]) for g in APP13 if g in g_map.index]
    hk_vals = [float(g_map.loc[g, "mean_shift"]) for g in HK_GENES if g in g_map.index]
    hk_pcts = [float(g_map.loc[g, "percentile"]) for g in HK_GENES if g in g_map.index]

    delta_norm = np.array(t_cos_norm_pt) - np.array(t_cos_norm_wt)
    delta_tnbc = np.array(t_cos_tnbc_pt) - np.array(t_cos_tnbc_wt)

    donor_rows = []
    if record_donor_stats:
        for pat in sorted(donor_acc.keys()):
            d_df = pd.DataFrame(
                [(g, v[0] / v[1], v[1]) for g, v in donor_acc[pat].items()],
                columns=["gene", "mean_shift", "n_cells"]
            )
            d_df["percentile"] = d_df["mean_shift"].rank(pct=True)
            dm = d_df.set_index("gene")
            a4_p = [float(dm.loc[g, "percentile"]) for g in APP4 if g in dm.index]
            a4_s = [float(dm.loc[g, "mean_shift"]) for g in APP4 if g in dm.index]
            hk_p = [float(dm.loc[g, "percentile"]) for g in HK_GENES if g in dm.index]
            donor_rows.append({
                "patient": pat,
                "n_active_cells": int(sum(pats_arr[ci] == pat for ci in valid_idx)),
                "app4_mean_shift": float(np.mean(a4_s)) if a4_s else np.nan,
                "app4_mean_pct": float(np.mean(a4_p)) if a4_p else np.nan,
                "hk_mean_pct": float(np.mean(hk_p)) if hk_p else np.nan,
            })

    summary = {
        "n_cells": len(valid_idx),
        "n_genes_scored": len(gene_df),
        "global_mean_shift": float(gene_df["mean_shift"].mean()),
        "app4_mean_shift": float(np.mean(app4_vals)) if app4_vals else np.nan,
        "app4_mean_pct": float(np.mean(app4_pcts)) if app4_pcts else np.nan,
        "app13_mean_shift": float(np.mean(app13_vals)) if app13_vals else np.nan,
        "app13_mean_pct": float(np.mean(app13_pcts)) if app13_pcts else np.nan,
        "hk_mean_shift": float(np.mean(hk_vals)) if hk_vals else np.nan,
        "hk_mean_pct": float(np.mean(hk_pcts)) if hk_pcts else np.nan,
        "per_gene_app4": {g: float(g_map.loc[g, "mean_shift"]) for g in APP4 if g in g_map.index},
        "per_gene_app4_pct": {g: float(g_map.loc[g, "percentile"]) for g in APP4 if g in g_map.index},
        "delta_cos_normal": float(delta_norm.mean()),
        "delta_cos_tnbc": float(delta_tnbc.mean()),
    }
    return (gene_df if save_gene_df else None), summary, donor_rows


def _pool_stats(syms_list):
    rank_lists = {}
    for syms in syms_list:
        for r_pos, g in enumerate(syms, 1):
            rank_lists.setdefault(g, []).append(r_pos)
    med_rank = {g: float(np.median(v)) for g, v in rank_lists.items()}
    det = {g: len(v) / len(syms_list) for g, v in rank_lists.items()}
    cell_sets = {g: set() for g in rank_lists}
    for ci, syms in enumerate(syms_list):
        for g in syms:
            if g in cell_sets:
                cell_sets[g].add(ci)
    return med_rank, det, cell_sets


def _is_clean_bg(g):
    if g in EXCLUDE_NULL:
        return False
    if g.startswith(("MT-", "RPL", "RPS", "MRPL", "MRPS")):
        return False
    return True


def select_target_matched_nulls_single(target_gene, med_rank, det, cell_sets, n_cal, n_null, rng, exclude_extra=None):
    """Find n_null clean background genes matched tightly to target_gene's V2 rank & detection."""
    r_t = med_rank[target_gene]
    d_t = det[target_gene]
    excl = exclude_extra or set()
    clean_cands = [
        g for g, r in med_rank.items()
        if _is_clean_bg(g) and g not in excl and len(cell_sets[g]) >= n_cal
    ]
    # Try progressively slightly wider rank/detection bands until >= max(n_null, 30) eligible
    chosen_pool = []
    for rw, dw in [(250, 0.20), (350, 0.28), (500, 0.35), (750, 0.50), (1500, 1.0)]:
        sub = [g for g in clean_cands if abs(med_rank[g] - r_t) <= rw and abs(det[g] - d_t) <= dw]
        if len(sub) >= max(n_null, 30) or rw == 1500:
            chosen_pool = sub
            break
    # Sort by closeness in normalized rank + detection distance, take top min(len, 60) then random sample n_null
    chosen_pool.sort(key=lambda g: abs(med_rank[g] - r_t) / max(r_t, 200.0) + 0.5 * abs(det[g] - d_t))
    top_band = chosen_pool[:max(n_null, min(len(chosen_pool), 60))]
    return list(rng.choice(top_band, size=n_null, replace=False))


def select_target_matched_nulls_combo(targets, med_rank, det, cell_sets, n_cal, n_null, rng):
    """Find n_null clean 2- or 3-gene null combos matching each target gene's V2 rank band & co-expression."""
    k = len(targets)
    t_ranks = [med_rank[t] for t in targets]
    clean_cands = [g for g in med_rank if _is_clean_bg(g) and len(cell_sets[g]) >= n_cal]
    per_slot = []
    for tr in t_ranks:
        slot = []
        for rw in (350, 500, 750, 1200):
            s = [g for g in clean_cands if abs(med_rank[g] - tr) <= rw]
            if len(s) >= 25 or rw == 1200:
                slot = s
                break
        per_slot.append(slot)

    combos = []
    seen = set()
    tried = 0
    while len(combos) < n_null and tried < 12000:
        tried += 1
        pick = [str(rng.choice(slot)) for slot in per_slot]
        if len(set(pick)) < k:
            continue
        key = tuple(sorted(pick))
        if key in seen:
            continue
        co = cell_sets[pick[0]]
        for g in pick[1:]:
            co = co & cell_sets[g]
        if len(co) >= n_cal:
            seen.add(key)
            combos.append((pick, sorted(co)))
    assert len(combos) == n_null, f"Only found {len(combos)}/{n_null} matched combo nulls for {targets}"
    return combos


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {dev} | Geneformer-V2-104M Target-Specific Matched Null Benchmark")

    meta = pd.read_csv(os.path.join(WU, "metadata.csv"), index_col=0)
    genes = [l.strip() for l in open(os.path.join(WU, "count_matrix_genes.tsv"))]
    barcodes = [l.strip() for l in open(os.path.join(WU, "count_matrix_barcodes.tsv"))]
    X = mmread(os.path.join(WU, "count_matrix_sparse.mtx")).T.tocsr()
    lib_total = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
    nfeat_total = np.asarray((X > 0).sum(axis=1)).ravel().astype(np.int32)
    g2i = {g: i for i, g in enumerate(genes)}

    tok_dict = pickle.load(open(os.path.join(DICTS, "token_dictionary_gc104M.pkl"), "rb"))
    name_dict = pickle.load(open(os.path.join(DICTS, "gene_name_id_dict_gc104M.pkl"), "rb"))
    med_dict = pickle.load(open(os.path.join(DICTS, "gene_median_dictionary_gc104M.pkl"), "rb"))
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

    bert_model = BertForMaskedLM.from_pretrained(MODEL_DIR).bert.to(dev).eval()

    col_hla = X[:, g2i["HLA-A"]].toarray().ravel() > 0
    col_b2m = X[:, g2i["B2M"]].toarray().ravel() > 0
    col_psmb8 = X[:, g2i["PSMB8"]].toarray().ravel() > 0
    ct_series = meta["celltype_major"].reindex(barcodes).values
    st_series = meta["subtype"].reindex(barcodes).values
    pat_series = meta["orig.ident"].reindex(barcodes).values

    # 1. Reference centroids
    norm_idx = np.where((ct_series == "Normal Epithelial") & col_hla & col_b2m)[0]
    norm_sel = patient_balanced_subsample(norm_idx, pat_series, 200, rng)
    ids_n, _ = encode_cells_v2(X[norm_sel, :][:, col_j].toarray().astype(np.float32), lib_total[norm_sel], sym_k, tok_k, med_k)
    _, emb_norm = forward_batched_v2(bert_model, ids_n, dev)
    centroid_norm = emb_norm.mean(dim=0)

    tnbc_idx = np.where((ct_series == "Cancer Epithelial") & (st_series == "TNBC") & col_hla & col_b2m & col_psmb8)[0]
    tnbc_sel = patient_balanced_subsample(tnbc_idx, pat_series, 200, rng)
    ids_t, _ = encode_cells_v2(X[tnbc_sel, :][:, col_j].toarray().astype(np.float32), lib_total[tnbc_sel], sym_k, tok_k, med_k)
    _, emb_tnbc = forward_batched_v2(bert_model, ids_t, dev)
    centroid_tnbc = emb_tnbc.mean(dim=0)

    # 2. 9-patient-balanced Core ER+ Pool (450 cells, 50/patient)
    er_all_idx = np.where((ct_series == "Cancer Epithelial") & (st_series == "ER+"))[0]
    er_elig = er_all_idx[col_hla[er_all_idx] & col_b2m[er_all_idx]]
    core_sel = []
    for p in sorted(pd.unique(pat_series[er_elig])):
        p_idx = er_elig[pat_series[er_elig] == p]
        core_sel.extend(rng.choice(p_idx, size=min(50, len(p_idx)), replace=False).tolist())
    core_sel = sorted(core_sel)
    core_pats = np.array([pat_series[i] for i in core_sel])

    ids_core, syms_core = encode_cells_v2(X[core_sel, :][:, col_j].toarray().astype(np.float32), lib_total[core_sel], sym_k, tok_k, med_k)
    h_wt_core, emb_wt_core = forward_batched_v2(bert_model, ids_core, dev)

    core_df = pd.DataFrame({
        "barcode": [barcodes[i] for i in core_sel],
        "mtx_idx": core_sel,
        "patient": core_pats,
        "n_umi": lib_total[core_sel].astype(int),
        "n_genes": nfeat_total[core_sel].astype(int),
        "seq_len": [len(s) for s in ids_core],
    })
    core_df.to_csv(os.path.join(OUT, "er_core_pool_cells.csv"), index=False)

    # Secondary Pools for del_JAK2 and del_JAK1_JAK2
    Xer = X[er_all_idx, :]
    sec_pools = {}
    for pname, req, nmax in [
        ("del_JAK2", ["JAK2", "HLA-A", "B2M"], 200),
        ("del_JAK1_JAK2", ["JAK1", "JAK2", "HLA-A", "B2M"], 180),
    ]:
        m_s = np.ones(len(er_all_idx), dtype=bool)
        for g in req:
            m_s &= (Xer[:, g2i[g]].toarray().ravel() > 0)
        elig = er_all_idx[m_s]
        sel = sorted(patient_balanced_subsample(elig, pat_series, nmax, rng))
        pats_s = np.array([pat_series[i] for i in sel])
        ids_s, syms_s = encode_cells_v2(X[sel, :][:, col_j].toarray().astype(np.float32), lib_total[sel], sym_k, tok_k, med_k)
        h_s, emb_s = forward_batched_v2(bert_model, ids_s, dev)
        med_s, det_s, cset_s = _pool_stats(syms_s)
        sec_pools[pname] = {
            "pool_name": f"patient_balanced_sec_{len(sel)}",
            "sel": sel, "pats": pats_s, "ids": ids_s, "syms": syms_s,
            "h_wt": h_s, "emb_wt": emb_s, "med_rank": med_s, "det": det_s, "cell_sets": cset_s,
        }

    med_core, det_core, cset_core = _pool_stats(syms_core)
    oe_sub_idx = patient_balanced_subsample(list(range(len(core_sel))), core_pats, 180, rng)
    oe_cal_idx = patient_balanced_subsample(oe_sub_idx, core_pats, N_CAL_OE, rng)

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

    results = {}
    donor_stab_rows = []
    null_rows = []

    # Optional safe resume of completed null batches (when partial file has exact N_NULL_PER_TARGET rows)
    partial_path = os.path.join(OUT, "gf_null_summary_partial.csv")
    cached_nulls = {}
    if os.path.exists(partial_path):
        try:
            p_prev = pd.read_csv(partial_path)
            for tp, grp in p_prev.groupby("target_pert"):
                if len(grp) == N_NULL_PER_TARGET:
                    cached_nulls[tp] = grp.to_dict("records")
            if cached_nulls:
                print(f"Resuming with cached target-matched null sets for: {sorted(cached_nulls.keys())}")
        except Exception:
            cached_nulls = {}

    # Shared OE nulls (evaluated on exact same 45 cells oe_cal_idx)
    if "OE_shared" in cached_nulls:
        oe_null_records = cached_nulls["OE_shared"]
        null_rows.extend(oe_null_records)
        print("Loaded 25 cached shared OE nulls.")
    else:
        oe_null_pool = select_target_matched_nulls_single("STAT1", med_core, det_core, cset_core, N_CAL_OE, N_NULL_PER_TARGET, rng)
        oe_null_records = []
        print("Running 25 shared OE nulls on n_cal=45 cells...")
        for ng in oe_null_pool:
            _, nsumm, _ = score_perturbation_v2(
                bert_model, dev, h_wt_core, emb_wt_core, ids_core, syms_core, core_pats,
                "oe", [ng], sym2tok, centroid_norm, centroid_tnbc,
                cell_subset=oe_cal_idx, save_gene_df=False
            )
            rec = {
                "target_pert": "OE_shared", "null_type": "oe", "targets": ng,
                "pool": "balanced_core_45", "donor_tvd": 0.0,
                "mean_v2_rank": med_core[ng], "det_in_pool": det_core[ng],
                **{k: nsumm[k] for k in [
                    "n_cells", "app4_mean_shift", "app4_mean_pct", "app13_mean_shift", "app13_mean_pct",
                    "hk_mean_shift", "hk_mean_pct", "delta_cos_normal", "delta_cos_tnbc", "global_mean_shift"
                ]}
            }
            oe_null_records.append(rec)
            null_rows.append(rec)

    for pname, mode, targets, pool_key, csub in pert_specs:
        if pool_key == "core":
            pool_name = "balanced_core_450" if csub is None else f"balanced_core_{len(csub)}"
            h_w, emb_w, ids_w, syms_w, pats_w = h_wt_core, emb_wt_core, ids_core, syms_core, core_pats
            med_r, det_r, cset_r = med_core, det_core, cset_core
        else:
            sp = sec_pools[pool_key]
            pool_name = sp["pool_name"]
            h_w, emb_w, ids_w, syms_w, pats_w = sp["h_wt"], sp["emb_wt"], sp["ids"], sp["syms"], sp["pats"]
            med_r, det_r, cset_r = sp["med_rank"], sp["det"], sp["cell_sets"]

        # 1. Full-pool run (for full gene shifts CSV + donor stability)
        gdf, full_summ, d_rows = score_perturbation_v2(
            bert_model, dev, h_w, emb_w, ids_w, syms_w, pats_w,
            mode, targets, sym2tok, centroid_norm, centroid_tnbc,
            cell_subset=csub, save_gene_df=True, record_donor_stats=True
        )
        gdf.to_csv(os.path.join(OUT, f"gf_{pname}_gene_shifts.csv"), index=False)
        for dr in d_rows:
            dr["perturbation"] = pname
            donor_stab_rows.append(dr)

        # 2. Target-specific matched calibration run (exact n_cal cells & donor proportions)
        if mode == "oe":
            cal_idx = oe_cal_idx
            cal_summ_tvd = 0.0
            _, cal_summ, _ = score_perturbation_v2(
                bert_model, dev, h_w, emb_w, ids_w, syms_w, pats_w,
                mode, targets, sym2tok, centroid_norm, centroid_tnbc,
                cell_subset=cal_idx, save_gene_df=False
            )
            t_null_df = pd.DataFrame(oe_null_records)
        else:
            tset = set(targets)
            act_idx = [ci for ci in range(len(syms_w)) if tset.issubset(set(syms_w[ci]))]
            cal_idx = patient_balanced_subsample(act_idx, pats_w, N_CAL_DEL, rng)
            target_pat_counts = pd.Series([pats_w[i] for i in cal_idx]).value_counts().to_dict()
            _, cal_summ, _ = score_perturbation_v2(
                bert_model, dev, h_w, emb_w, ids_w, syms_w, pats_w,
                mode, targets, sym2tok, centroid_norm, centroid_tnbc,
                cell_subset=cal_idx, save_gene_df=False
            )

            t_recs = []
            if pname in cached_nulls:
                t_recs = cached_nulls[pname]
                null_rows.extend(t_recs)
            elif len(targets) == 1:
                ng_list = select_target_matched_nulls_single(targets[0], med_r, det_r, cset_r, N_CAL_DEL, N_NULL_PER_TARGET, rng)
                for ng in ng_list:
                    c_null, tvd = donor_quota_subsample(sorted(cset_r[ng]), pats_w, target_pat_counts, N_CAL_DEL, rng)
                    _, nsumm, _ = score_perturbation_v2(
                        bert_model, dev, h_w, emb_w, ids_w, syms_w, pats_w,
                        "delete", [ng], sym2tok, centroid_norm, centroid_tnbc,
                        cell_subset=c_null, save_gene_df=False
                    )
                    rec = {
                        "target_pert": pname, "null_type": f"matched_{pname}", "targets": ng,
                        "pool": pool_name, "donor_tvd": tvd,
                        "mean_v2_rank": med_r[ng], "det_in_pool": det_r[ng],
                        **{k: nsumm[k] for k in [
                            "n_cells", "app4_mean_shift", "app4_mean_pct", "app13_mean_shift", "app13_mean_pct",
                            "hk_mean_shift", "hk_mean_pct", "delta_cos_normal", "delta_cos_tnbc", "global_mean_shift"
                        ]}
                    }
                    t_recs.append(rec)
                    null_rows.append(rec)
            else:
                combo_list = select_target_matched_nulls_combo(targets, med_r, det_r, cset_r, N_CAL_DEL, N_NULL_PER_TARGET, rng)
                for pair, co_cells in combo_list:
                    c_null, tvd = donor_quota_subsample(co_cells, pats_w, target_pat_counts, N_CAL_DEL, rng)
                    _, nsumm, _ = score_perturbation_v2(
                        bert_model, dev, h_w, emb_w, ids_w, syms_w, pats_w,
                        "delete", pair, sym2tok, centroid_norm, centroid_tnbc,
                        cell_subset=c_null, save_gene_df=False
                    )
                    rec = {
                        "target_pert": pname, "null_type": f"matched_{pname}", "targets": "+".join(pair),
                        "pool": pool_name, "donor_tvd": tvd,
                        "mean_v2_rank": float(np.mean([med_r[g] for g in pair])),
                        "det_in_pool": float(np.mean([det_r[g] for g in pair])),
                        **{k: nsumm[k] for k in [
                            "n_cells", "app4_mean_shift", "app4_mean_pct", "app13_mean_shift", "app13_mean_pct",
                            "hk_mean_shift", "hk_mean_pct", "delta_cos_normal", "delta_cos_tnbc", "global_mean_shift"
                        ]}
                    }
                    t_recs.append(rec)
                    null_rows.append(rec)
            t_null_df = pd.DataFrame(t_recs)

        n_null = len(t_null_df)
        k_shift = int((t_null_df["app4_mean_shift"] >= cal_summ["app4_mean_shift"]).sum())
        k_pct = int((t_null_df["app4_mean_pct"] >= cal_summ["app4_mean_pct"]).sum())
        k_hk_shift = int((t_null_df["hk_mean_shift"] >= cal_summ["hk_mean_shift"]).sum())
        k_hk_pct = int((t_null_df["hk_mean_pct"] >= cal_summ["hk_mean_pct"]).sum())
        k_dnorm = int((t_null_df["delta_cos_normal"] >= cal_summ["delta_cos_normal"]).sum())

        full_summ["pool"] = pool_name
        full_summ["mode"] = mode
        full_summ["targets"] = targets
        full_summ["target_median_v2_ranks"] = {t: med_r.get(t, None) for t in targets}
        full_summ["target_det_in_pool"] = {t: det_r.get(t, None) for t in targets}
        full_summ["n_cal"] = int(cal_summ["n_cells"])
        full_summ["cal_app4_mean_shift"] = float(cal_summ["app4_mean_shift"])
        full_summ["cal_app4_mean_pct"] = float(cal_summ["app4_mean_pct"])
        full_summ["cal_hk_mean_shift"] = float(cal_summ["hk_mean_shift"])
        full_summ["cal_hk_mean_pct"] = float(cal_summ["hk_mean_pct"])
        full_summ["cal_delta_cos_normal"] = float(cal_summ["delta_cos_normal"])
        full_summ["n_nulls"] = int(n_null)
        full_summ["p_min_floor"] = float(1.0 / (1 + n_null))
        full_summ["null_rank_min"] = float(t_null_df["mean_v2_rank"].min())
        full_summ["null_rank_median"] = float(t_null_df["mean_v2_rank"].median())
        full_summ["null_rank_max"] = float(t_null_df["mean_v2_rank"].max())
        full_summ["null_mean_donor_tvd"] = float(t_null_df["donor_tvd"].mean())
        full_summ["null_app4_shift_mean"] = float(t_null_df["app4_mean_shift"].mean())
        full_summ["null_app4_pct_mean"] = float(t_null_df["app4_mean_pct"].mean())
        full_summ["null_hk_shift_mean"] = float(t_null_df["hk_mean_shift"].mean())
        full_summ["null_hk_pct_mean"] = float(t_null_df["hk_mean_pct"].mean())
        full_summ["null_dnorm_mean"] = float(t_null_df["delta_cos_normal"].mean())
        full_summ["exceed_app4_shift"] = k_shift
        full_summ["exceed_app4_pct"] = k_pct
        full_summ["exceed_hk_shift"] = k_hk_shift
        full_summ["exceed_hk_pct"] = k_hk_pct
        full_summ["exceed_delta_normal"] = k_dnorm
        full_summ["null_p_app4_shift"] = float((1 + k_shift) / (1 + n_null))
        full_summ["null_p_app4_pct"] = float((1 + k_pct) / (1 + n_null))
        full_summ["null_p_hk_shift"] = float((1 + k_hk_shift) / (1 + n_null))
        full_summ["null_p_hk_pct"] = float((1 + k_hk_pct) / (1 + n_null))
        full_summ["null_p_delta_normal"] = float((1 + k_dnorm) / (1 + n_null))
        results[pname] = full_summ

        pd.DataFrame(null_rows).to_csv(os.path.join(OUT, "gf_null_summary_partial.csv"), index=False)
        print(
            f"  {pname:23s} [n={full_summ['n_cells']:3d}, cal={full_summ['n_cal']:2d}]: "
            f"APP4_pct={cal_summ['app4_mean_pct']*100:4.1f}% (null {full_summ['null_app4_pct_mean']*100:4.1f}%, P={full_summ['null_p_app4_pct']:.4f}) | "
            f"HK4_pct={cal_summ['hk_mean_pct']*100:4.1f}% (P={full_summ['null_p_hk_pct']:.4f}) | "
            f"TVD={full_summ['null_mean_donor_tvd']:.3f} [{time.time()-t0:.0f}s]"
        )

    # BH-FDR q-values across all 13 perturbations
    pnames_ord = [x[0] for x in pert_specs]
    for pkey, qkey in [
        ("null_p_app4_shift", "null_q_app4_shift"),
        ("null_p_app4_pct", "null_q_app4_pct"),
        ("null_p_hk_shift", "null_q_hk_shift"),
        ("null_p_hk_pct", "null_q_hk_pct"),
        ("null_p_delta_normal", "null_q_delta_normal"),
    ]:
        qvals = multipletests([results[pn][pkey] for pn in pnames_ord], method="fdr_bh")[1]
        for pn, qv in zip(pnames_ord, qvals):
            results[pn][qkey] = float(qv)

    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(os.path.join(OUT, "gf_null_summary.csv"), index=False)
    pd.DataFrame(donor_stab_rows).to_csv(os.path.join(OUT, "gf_donor_stability.csv"), index=False)

    # Compute BOTH rank vs APP4_shift and rank vs global_mean_shift across single-deletion nulls
    single_del_nulls = null_df[null_df["target_pert"].isin([
        "del_HDAC1", "del_HDAC2", "del_HDAC3", "del_JAK1", "del_JAK2", "del_STAT1", "del_ESR1"
    ])]
    r_app4_rk, p_app4_rk = stats.spearmanr(single_del_nulls["mean_v2_rank"], single_del_nulls["app4_mean_shift"])
    r_glob_rk, p_glob_rk = stats.spearmanr(single_del_nulls["mean_v2_rank"], single_del_nulls["global_mean_shift"])

    spec_meta = {
        "model": "Geneformer-V2-104M",
        "tokenization": "median_rescaled_CP10K",
        "special_tokens": ["<cls>", "<eos>"],
        "max_len": MAX_LEN,
        "emb_layer": "penultimate (hidden_states[-2], layer 11/12)",
        "oe_operator": "rank1_insertion",
        "core_pool_n": len(core_sel),
        "core_pool_n_patients": int(core_df["patient"].nunique()),
        "core_pool_max_patient_share": float(core_df["patient"].value_counts().max() / len(core_sel)),
        "core_pool_median_umi": int(core_df["n_umi"].median()),
        "all_er_median_umi": int(np.median(lib_total[er_all_idx])),
        "n_null_per_target": N_NULL_PER_TARGET,
        "n_cal_del": N_CAL_DEL,
        "n_cal_oe": N_CAL_OE,
        "single_null_rank_vs_app4_shift_rho": float(r_app4_rk),
        "single_null_rank_vs_app4_shift_p": float(p_app4_rk),
        "single_null_rank_vs_global_shift_rho": float(r_glob_rk),
        "single_null_rank_vs_global_shift_p": float(p_glob_rk),
        "key_gene_v2_median_ranks_core": {
            g: med_core.get(g, None)
            for g in ["B2M", "HLA-A", "TAP1", "PSMB8", "ESR1", "HDAC1", "HDAC2", "HDAC3", "JAK1", "STAT1"]
        },
    }
    flat_out = dict(results)
    flat_out["_meta"] = spec_meta
    json.dump(flat_out, open(os.path.join(OUT, "gf_perturbation_summary.json"), "w"), indent=2)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    print(f"\n=== Stage 2 Complete in {time.time()-t0:.1f}s ===")
    print(f"Single-del null rank correlations: vs APP4 shift rho={r_app4_rk:.3f} (P={p_app4_rk:.2e}) | vs global shift rho={r_glob_rk:.3f} (P={p_glob_rk:.2e})")


if __name__ == "__main__":
    main()
