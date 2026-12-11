"""
Validation of the CPTAC surrogate RS (Appendix C): apply the same recipe unchanged to TCGA-BRCA RNA-seq
and compare it with the TCGA research RS the models are trained on (Howard et al., `odx_train`;
high-risk label `odx85`). Reports Spearman rho, and the label agreement / Cohen's kappa when the recipe
labels the same fraction of patients high risk.

Inputs: fetch_tcga_rna.py output, and tcga_brca_complete.csv from https://github.com/fmhoward/DLRS
(PROJECTS/UCH_RS/).

    python analysis/rs_recipe_check.py --rna data/raw/tcga_rsem_21genes.json --clinical data/raw/tcga_brca_complete.csv
"""
import argparse, json, os, sys
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labels"))
from cptac_surrogate_rs import recurrence_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rna", required=True)
    ap.add_argument("--clinical", required=True)
    a = ap.parse_args()
    m = pd.DataFrame(json.load(open(a.rna))).pivot_table(index="entrezGeneId", columns="sampleId", values="value")
    m = m[[c for c in m.columns if c.endswith("-01")]]                       # primary tumour
    r = recurrence_score(m); r.index = [c[:12] for c in r.index]
    lab = pd.read_csv(a.clinical).groupby("patient").first()
    x = r.join(lab[["odx_train", "odx85"]], how="inner").dropna(subset=["odx_train"])
    x["high_label"] = (x.odx85 == "H").astype(int)
    frac = x.high_label.mean()
    x["high_recipe"] = (x.RS_unscaled >= x.RS_unscaled.quantile(1 - frac)).astype(int)
    rho = spearmanr(x.RS_unscaled, x.odx_train)[0]
    print(f"n = {len(x)}  Spearman rho = {rho:.3f}  agreement = {(x.high_label == x.high_recipe).mean():.3f}  "
          f"kappa = {cohen_kappa_score(x.high_label, x.high_recipe):.3f}")


if __name__ == "__main__":
    main()
