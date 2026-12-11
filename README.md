# Breast cancer recurrence risk from a few square millimetres of tissue

Code for the MIDL 2027 submission *Efficient Breast Cancer Recurrence Risk Prediction from Partial
Slides Using Cellular Graphs*.

Each H&E slide is reduced to $N$ regions of 1 × 1 mm. In every region, a GCN encodes the cell graph built
from HoVer-Net nuclei, and a frozen UNI2-h encoder embeds the 16 tiles. A learned scalar gate fuses the
two branches, and gated attention pools the regions into a high-versus-low 21-gene recurrence score (RS)
prediction. Region budgets are nested (N ∈ {1, 2, 4, 8, 16}, drawn from 32 regions per slide), so the
amount of tissue can vary while everything else stays fixed.

```
preprocessing/   regions from slides -> Swin2SR -> HoVer-Net -> UNI2-h tile embeddings -> cell graphs
labels/          CPTAC-BRCA surrogate RS from RNA-seq; external label tables
model/           region model, 5-fold training, internal/external evaluation, region-draw grid
analysis/        RS recipe validation on TCGA, morphological correlates of the RS
splits/odx/      the TCGA-BRCA 5-fold splits used for every model (patient-level, 7:1:2, seed 1)
manifests/       IDC series of the TCGA and CPTAC slides (SeriesInstanceUID, slide id, mpp)
checkpoints/     the paper's main model: gated, N = 2, d_g = 128, five fold models
examples/        one processed region per cohort (image, HoVer-Net JSON, graph, UNI2-h embedding)
third_party/     HoVer-Net setup script and compatibility patch
```

## Quick check (CPU, about a minute)

```bash
git clone https://github.com/JJLL7777/MIDL_RS.git && cd MIDL_RS
pip install -r requirements.txt
python examples/demo.py
```

The demo rebuilds the three example cell graphs from their HoVer-Net output, checks them against the
shipped graphs, and scores each example region with the five checkpoint models.

## Data

All three cohorts are public.

| Cohort | Role | Slides | Labels |
|---|---|---|---|
| TCGA-BRCA | training, 5-fold CV | DICOM from the [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov) (`manifests/tcga_idc_series.csv`) | research RS from RNA-seq, high risk = top 15% of HR+/HER2− (`odx85`, Howard et al., 2023), in `splits/odx/labels.csv` |
| CPTAC-BRCA | external | DICOM from IDC (`manifests/cptac_idc_series.csv`) | surrogate RS from [GDC](https://gdc.cancer.gov/about-gdc/contributed-genomic-data-cancer-research/clinical-proteomic-tumor-analysis-consortium-cptac) RNA-seq, high risk = RS_u ≥ 12.24 (`labels/cptac_slides.csv`) |
| UCH | external | Slideflow TFRecords, [Zenodo 7490381](https://doi.org/10.5281/zenodo.7490381) (`UCH_BRCA_RS.zip`) | clinical Oncotype DX, high risk = RS ≥ 26 |

The TCGA and UCH annotation tables (`tcga_brca_complete.csv`, `uch_brca_complete.csv`) are published by
Howard et al. in [fmhoward/DLRS](https://github.com/fmhoward/DLRS/tree/main/PROJECTS/UCH_RS). The analysis
scripts read them, and `labels/make_external_labels.py` builds `labels/uch_slides.csv` from the UCH table.
The CPTAC RNA-seq comes from the cBioPortal study
[`breast_cptac_gdc`](https://www.cbioportal.org/study/summary?id=breast_cptac_gdc), which is built from
GDC. Put downloads under `data/raw/`:

```bash
python labels/cptac_surrogate_rs.py --study data/raw/breast_cptac_gdc --out labels/cptac_surrogate_rs.csv
python labels/make_external_labels.py --uch data/raw/uch_brca_complete.csv \
    --cptac_rs labels/cptac_surrogate_rs.csv --cptac_series manifests/cptac_idc_series.csv
```

## Pre-processing

```bash
bash third_party/setup_hovernet.sh      # clones HoVer-Net, applies the patch; then fetch the PanNuke weights
huggingface-cli login                   # UNI2-h is gated: accept its terms at huggingface.co/MahmoodLab/UNI2-h
bash scripts/run_pipeline.sh tcga       # likewise cptac, uch
```

For each cohort this writes `data/<cohort>/{regions,hovernet/json,fm_emb,graphs}`:

1. **Regions** (`extract_regions_idc.py`, `extract_regions_uch.py`). Otsu tissue mask; 4096 px windows
   (1.02 mm) on a half-window stride with ≥ 60% tissue (30% if none qualifies); 32 non-overlapping
   windows drawn from one seeded shuffle per slide. The first k regions of the 32-region draw are exactly
   the k-region draw. TCGA and CPTAC slides are streamed from IDC one at a time.
2. **Resolution** (`sr_regions.py`). Swin2SR brings 20× regions (×2) and UCH regions (×4) to
   ~0.25 µm/px.
3. **Nuclei** (`run_hovernet.sh`). HoVer-Net with PanNuke weights on the whole region.
4. **Tile embeddings** (`embed_regions.py`). 4 × 4 tiles of 1024 px, each embedded as the mean over
   16 mini-patches of 256 px with UNI2-h (CLS ‖ mean patch token, 3072-d).
5. **Cell graphs** (`build_region_graphs.py`). 13-d nucleus descriptor (`graph_features.py`) and
   Delaunay edges. Regions with fewer than 4 nuclei are background and yield no graph.

## Training and evaluation

```bash
cd model
# main result: gated model at each budget (Figure 2); --mode img / graph for the single branches
for N in 1 2 4 8 16; do python train.py --data ../data/tcga --splits ../splits/odx --out ../runs --n_regions $N; done
# internal (fold mean ± SD) and external (5-fold ensemble, bootstrap CI)
python evaluate.py --run ../runs/n2_set0/odx_gated_dg128_L3_gcn --cohort tcga --data ../data/tcga --splits ../splits/odx
python evaluate.py --run ../runs/n2_set0/odx_gated_dg128_L3_gcn --cohort cptac --data ../data/cptac --labels ../labels/cptac_slides.csv
# region-draw experiment (Table 1): retrain on sets 1-3, then test every model on every set
for N in 1 2 4 8; do for k in 1 2 3; do python train.py --data ../data/tcga --splits ../splits/odx --out ../runs --n_regions $N --region_set $k; done; done
python train.py --data ../data/tcga --splits ../splits/odx --out ../runs --n_regions 16 --region_set 1
cd .. && python model/region_draw_grid.py --runs runs --data_root data
```

Analyses: `analysis/rs_recipe_check.py` (Appendix C, after `analysis/fetch_tcga_rna.py`) and
`analysis/morphology.py` (Figure 3, after `analysis/struct_feats.py` on each cohort's graphs).

## Reproducibility notes

* Seeds are fixed: the split seed is 1, the training seed is 42 + fold, and the region draw is seeded per
  slide. Rerunning gives the paper's numbers up to GPU non-determinism in training. Evaluating the shipped
  checkpoints with the released code gives the paper's N = 2 results exactly: TCGA 85.1 ± 3.9,
  CPTAC-BRCA 78.8 [68.6, 87.6], UCH 72.7 [66.0, 79.1].
* The CPTAC surrogate RS is not the clinical assay. It reproduces the TCGA research RS with Spearman
  ρ = 0.95 and 93% label agreement (`analysis/rs_recipe_check.py`). CD68 has near-zero TPM in this
  cohort, but its weight is small: dropping it changes 2 of 122 labels.
* UCH: two re-scans have irregular names (`UCH_BRCA_RS_19(2)`, `UCH_BRCA_RS_149  (2`) and count as
  separate patients in the external evaluation, as in the paper (417 patients).

## Citation

```bibtex
@inproceedings{lee2027rs,
  title     = {Efficient Breast Cancer Recurrence Risk Prediction from Partial Slides Using Cellular Graphs},
  author    = {Lee, Jungro and Manescu, Petru},
  booktitle = {Medical Imaging with Deep Learning (MIDL), under review},
  year      = {2027}
}
```

## Licence

The code, trained weights, labels, manifests and example data in this repository are released under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/);
see [LICENSE](LICENSE). Please cite the paper above when you use them.

Third-party components keep their own terms: HoVer-Net (MIT licence), UNI2-h (MahmoodLab terms of use on
Hugging Face), Swin2SR, and the TCGA, CPTAC and UCH cohort data.
