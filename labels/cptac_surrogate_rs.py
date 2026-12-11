"""
Surrogate 21-gene recurrence score for CPTAC-BRCA from RNA sequencing (Appendix C of the paper).

CPTAC-BRCA has no clinical Oncotype DX assay, so the score is computed from RNA-seq TPM:
  1. log2(TPM + 1) of the 16 cancer genes minus the mean of the 5 reference genes
     (ACTB, GAPDH, RPLP0, GUSB, TFRC)
  2. each gene min-max scaled to 0-15 across the cohort
  3. group scores with the floors of Paik et al. (2004):
       HER2     = max(8,   0.9 GRB7 + 0.1 ERBB2)
       ER       = (0.8 ESR1 + 1.2 PGR + BCL2 + SCUBE2) / 4
       Prolif   = max(6.5, mean(MKI67, AURKA, BIRC5, CCNB1, MYBL2))
       Invasion = mean(CTSL2, MMP11)
  4. RS_u = 0.47 HER2 - 0.34 ER + 1.04 Prolif + 0.10 Invasion + 0.05 CD68 - 0.08 GSTM1 - 0.07 BAG1
A patient is high risk if RS_u >= 12.24 (fixed before any model was applied: the TCGA
high-risk fraction among the CPTAC patients with slides).

Input: the cBioPortal study `breast_cptac_gdc` (data_mrna_seq_tpm.txt, data_clinical_sample.txt),
built from the NCI GDC CPTAC data. Download it from https://www.cbioportal.org/study/summary?id=breast_cptac_gdc

    python labels/cptac_surrogate_rs.py --study data/raw/breast_cptac_gdc --out labels/cptac_surrogate_rs.csv
"""
import argparse, os
import numpy as np, pandas as pd

GENES = {"MKI67": 4288, "AURKA": 6790, "BIRC5": 332, "CCNB1": 891, "MYBL2": 4605, "MMP11": 4320,
         "CTSL2": 1515, "GRB7": 2886, "ERBB2": 2064, "ESR1": 2099, "PGR": 5241, "BCL2": 596,
         "SCUBE2": 57758, "GSTM1": 2944, "CD68": 968, "BAG1": 573}          # symbol: Entrez id
REFS = {"ACTB": 60, "GAPDH": 2597, "RPLP0": 6175, "GUSB": 2990, "TFRC": 7037}
CUTOFF = 12.24


def recurrence_score(expr):
    """expr: Entrez id x samples, linear TPM -> DataFrame (samples) of RS_u and group scores."""
    log = np.log2(expr.loc[list(GENES.values()) + list(REFS.values())] + 1)
    g = log.loc[list(GENES.values())].sub(log.loc[list(REFS.values())].mean(), axis=1)
    g.index = list(GENES); g = g.T
    g = 15 * (g - g.min()) / (g.max() - g.min())
    prolif = g[["MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2"]].mean(1).clip(lower=6.5)
    inv = g[["CTSL2", "MMP11"]].mean(1)
    her2 = (0.9 * g["GRB7"] + 0.1 * g["ERBB2"]).clip(lower=8)
    er = (0.8 * g["ESR1"] + 1.2 * g["PGR"] + g["BCL2"] + g["SCUBE2"]) / 4
    rsu = 0.47 * her2 - 0.34 * er + 1.04 * prolif + 0.10 * inv + 0.05 * g["CD68"] - 0.08 * g["GSTM1"] \
        - 0.07 * g["BAG1"]
    return pd.DataFrame({"RS_unscaled": rsu, "proliferation": prolif, "invasion": inv, "her2": her2,
                         "estrogen": er})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, help="folder of the cBioPortal study breast_cptac_gdc")
    ap.add_argument("--out", default="labels/cptac_surrogate_rs.csv")
    a = ap.parse_args()
    tpm = pd.read_csv(os.path.join(a.study, "data_mrna_seq_tpm.txt"), sep="\t", index_col=0)
    tpm = tpm[~tpm.index.duplicated()]
    out = recurrence_score(tpm)
    out["RS"] = (20 * (out.RS_unscaled - 6.7)).clip(0, 100)      # 0-100 scale (not used for the label)
    out.index.name = "SAMPLE_ID"
    clin = pd.read_csv(os.path.join(a.study, "data_clinical_sample.txt"), sep="\t", comment="#")
    out = out.join(clin.set_index("SAMPLE_ID")["PATIENT_ID"]).reset_index()
    out = out[["PATIENT_ID", "SAMPLE_ID"] + [c for c in out.columns if c not in ("PATIENT_ID", "SAMPLE_ID")]]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} samples -> {a.out}; RS_u >= {CUTOFF}: {(out.RS_unscaled >= CUTOFF).sum()}")


if __name__ == "__main__":
    main()
