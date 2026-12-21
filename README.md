# NullPerturbBench

**Null-controlled cross-modal benchmarking of single-cell foundation models (Geneformer-V2-104M) and tensor-denoised GRN manifold perturbation (scTenifoldKnk) against pairing-aware clinical multi-omics and empirical LINCS L1000 transcriptional ground truth in ER-positive breast cancer**

This repository provides the reproducible analysis, virtual perturbation, target-matched null calibration, common-input fairness diagnostic, and figure-generation source code accompanying the manuscript:

> *Null-controlled benchmarking characterizes opposing inductive biases in zero-shot virtual perturbation models and evaluates epigenetic antigen-presentation transcription in ER-positive breast cancer*

---

## Repository Structure

```text
NullPerturbBench/
├── code/
│   ├── 01_epithelial_app_multiomics.py       # Stage 1: Pairing-aware Wu & reconciled Pal (-B1 excl.) scRNA + GRCh37 TCGA 450K & SCAN-B
│   ├── 02_geneformer_epithelial_perturb.py   # Stage 2: Geneformer-V2-104M (median V2, 4096, <cls>/<eos>, L11) + 25 target-matched nulls/KO
│   ├── 02b_export_null_gene_vectors.py       # Stage 2b: Exports full per-gene vectors across 13 calibrated targets & 275 matched nulls
│   ├── 03_sctenifold_epithelial_benchmark.py # Stage 3: scTenifoldKnk (dense |W| d=2/30 vs q=0.95/W+1 ref spec, 100 nulls/KO, 3 seeds & 9 LODO)
│   ├── 04_lincs_crispr_drug_groundtruth.py   # Stage 4: Landmark-aware MCF-7 CRISPR (53 KOs + 54 controls), 1,760- & 1,732-drug tables & kinetics
│   ├── 05_diagnostics_and_consistency.py     # Stage 5: Common-450 3-cov OLS residualization, residualized null calibration, baselines & RE meta
│   └── 06_make_figures_and_tables.py         # Figures & Tables: Renders Figures 1–6 (300-dpi PNG/PDF) & 14-sheet Supplementary_Tables.xlsx
├── manifests/
│   └── stage2_published_cell_manifest.csv    # Exact 288-row cell-barcode manifest backing published Stage 2 Tables S4–S5 and S10
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

*(Complete derived source tables and panel provenance covering Stages 1–5 are compiled in `supplementary/Supplementary_Tables.xlsx` [packaged as `Additional_file_2_Supplementary_Tables.xlsx`], Sheets `S0_Panel_Source_Map`, `S1`–`S2`, `S3a`–`S3b`, `S4`–`S7`, `S8a`–`S8b`, and `S9`–`S11` [14 sheets total].)*

---

## Pipeline Reproduction

To reproduce the exact published Stage 2 calibrated and 275 matched-null gene-level displacement vectors, run `02b_export_null_gene_vectors.py --from-manifest manifests/stage2_published_cell_manifest.csv`, which replays the archived 288-row cell-barcode manifest directly without requiring RNG alignment with a fresh uncached `02` run (pass `--verify-against-stage2` only when validating against the archived Stage 2 summary files):

```bash
git clone https://github.com/zhangdaoyong/NullPerturbBench.git
cd NullPerturbBench
pip install -r requirements.txt

python code/01_epithelial_app_multiomics.py
python code/02_geneformer_epithelial_perturb.py
python code/02b_export_null_gene_vectors.py --from-manifest manifests/stage2_published_cell_manifest.csv
python code/03_sctenifold_epithelial_benchmark.py
python code/04_lincs_crispr_drug_groundtruth.py
python code/05_diagnostics_and_consistency.py
python code/06_make_figures_and_tables.py
```

### Public Data & Checkpoint Inputs

1. **Wu et al. (2021) Single-Cell Breast Cancer Atlas (GSE176078, GRCh38):** `data/processed/scrna_wu/Wu_etal_2021_BRCA_scRNASeq/` (`count_matrix_sparse.mtx`, `count_matrix_genes.tsv`, `count_matrix_barcodes.tsv`, `metadata.csv`).
2. **Pal et al. (2021) Human Breast Single-Cell Atlas (GSE161529, GRCh38):** Count matrices and `GSE161529_features.tsv.gz` reconciled to primary non-*BRCA1* specimens (4 `TN-B1` and other ineligible specimens audited separately) with coarse epithelial and stringent luminal molecular sensitivity gating (`KRT18/19 > 0`, `KRT5/14/ACTA2 == 0`, immune/stromal markers zero).
3. **TCGA-BRCA Multi-Omics (UCSC Xena, hg19 450K GPL16304) & SCAN-B (GSE96058 / GSE81538, GRCh38):** Harmonized RNA-seq, immune-adjusted `PTPRC` + quanTIseq CD8^+^ T-cell covariates, GRCh37 TSS `−1500` to `+500` bp promoter probe mapping (`grch37_tss_cache.json`), and SCAN-B expression matrix under `data/processed/` and `data/raw/`.
4. **LINCS L1000 Phase II Level 5 MODZ (GSE70138):** `GSE70138_level5.gctx`, `gene_info.txt.gz`, and `sig_info.txt.gz` under `data/raw/mr/`.
5. **Geneformer Pre-Trained Checkpoint & Dictionaries:** Pre-trained `ctheodoris/Geneformer` (`Geneformer-V2-104M`, `token_dictionary_gc104M.pkl`, `gene_name_id_dict_gc104M.pkl`, and `gene_median_dictionary_gc104M.pkl`) under `~/.cache/geneformer/`.

---

## Citation & License

Released under the MIT License (`LICENSE`). Data citations for all public cohorts (GSE176078, GSE161529, GSE70138, TCGA-BRCA, SCAN-B) and upstream frameworks (Geneformer, scTenifoldNet, scTenifoldKnk) are detailed in the accompanying manuscript.
