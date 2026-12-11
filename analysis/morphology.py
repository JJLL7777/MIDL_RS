"""
Morphological correlates of the recurrence score (Figure 3 of the paper): Spearman rho between
patient-mean region descriptors of the N = 2 regions (r0, r1) and the continuous RS, with
Benjamini-Hochberg q-values within each cohort.

Descriptors per region (HoVer-Net nuclei of the whole 4096 px region at 0.25 um/px, plus the
structural features of struct_feats.py in the same node order):
  composition   nuclei / mm^2; fraction of neoplastic, inflammatory, connective, necrotic and
                non-neoplastic epithelial nuclei
  nuclear       neoplastic nuclei: median area (um^2), area CV, median aspect ratio, median convexity
  architecture  median Delaunay triangle side (um), median clustering coefficient,
                median nuclei within 30 um, Voronoi-area CV
Continuous RS: TCGA research RS (`odx_train` of tcga_brca_complete.csv), UCH clinical RS
(uch_brca_complete.csv; both from https://github.com/fmhoward/DLRS, PROJECTS/UCH_RS/),
CPTAC surrogate RS_u (labels/cptac_slides.csv).

    python analysis/struct_feats.py --graphs data/tcga/graphs --out data/tcga/struct_feats.pt   # per cohort
    python analysis/morphology.py --data_root data --tcga_clinical data/raw/tcga_brca_complete.csv \
        --uch_annotations data/raw/uch_brca_complete.csv --out results/morphology.csv
"""
import argparse, os, sys, glob, re
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocessing"))
from graph_features import load_nuclei

PX_UM = 0.25
MM2 = (4096 * PX_UM / 1000) ** 2
FEATS = ["density", "f_neo", "f_inf", "f_con", "f_nec", "f_epi", "neo_area", "neo_area_cv",
         "neo_aspect", "neo_convex", "tri_side", "clustering", "crowd30", "vor_cv"]
_S = {}


def region(job):
    cohort, jp = job
    stem = os.path.basename(jp)[:-5]
    s = _S[cohort]["feat"].get(stem)
    if s is None:
        return None
    _, t, _, m = load_nuclei(jp)
    s = s.numpy()
    if len(t) != len(s) or len(t) < 10:
        return None
    col = {n: i for i, n in enumerate(_S[cohort]["names"])}
    neo = t == 1
    a = m[neo, 0] * PX_UM ** 2 if neo.sum() >= 5 else np.array([np.nan])
    va = s[:, col["vor_area"]][s[:, col["boundary"]] == 0]
    return dict(region=stem, slide=stem.split("__")[0], density=len(t) / MM2,
                f_neo=neo.mean(), f_inf=(t == 2).mean(), f_con=(t == 3).mean(), f_nec=(t == 4).mean(),
                f_epi=(t == 5).mean(), neo_area=np.median(a), neo_area_cv=np.std(a) / np.mean(a),
                neo_aspect=np.median(m[neo, 2]) if neo.sum() >= 5 else np.nan,
                neo_convex=np.median(m[neo, 3]) if neo.sum() >= 5 else np.nan,
                tri_side=np.median(s[:, col["tri_side_mean"]]) * PX_UM,
                clustering=np.median(s[:, col["clustering"]]), crowd30=np.median(s[:, col["dens_30um"]]),
                vor_cv=va.std() / va.mean())


def regions(root, cohort, workers):
    _S[cohort] = torch.load(os.path.join(root, "struct_feats.pt"), weights_only=False)
    jobs = [(cohort, p) for p in sorted(glob.glob(os.path.join(root, "hovernet/json/*.json")))
            if re.search(r"__r[01]_", os.path.basename(p))]
    with Pool(workers) as pool:
        d = pd.DataFrame([x for x in pool.imap_unordered(region, jobs, chunksize=4) if x])
    # Several descriptors (e.g. the median clustering coefficient) take few distinct values, so
    # Spearman ranks have many ties. Rounding makes the ties exact: a 1-ulp change (e.g. from a CSV
    # round-trip) would otherwise break them and shift rho.
    return d.round({f: 10 for f in FEATS})


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1)
    return out


def assoc(pat, target):
    rows = []
    for f in FEATS:
        d = pat[[f, target]].dropna()
        rho, p = spearmanr(d[f], d[target]); rows.append((f, rho, p, len(d)))
    d = pd.DataFrame(rows, columns=["feature", "rho", "p", "n"]); d["q"] = bh(d.p)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--tcga_clinical", required=True)
    ap.add_argument("--uch_annotations", required=True)
    ap.add_argument("--cptac_labels", default="labels/cptac_slides.csv")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/morphology.csv")
    a = ap.parse_args()
    res = []
    t = regions(os.path.join(a.data_root, "tcga"), "tcga", a.workers); t["patient"] = t.slide.str[:12]
    clin = pd.read_csv(a.tcga_clinical)[["patient", "odx_train"]].drop_duplicates("patient").set_index("patient")
    res.append(assoc(t.groupby("patient")[FEATS].mean().join(clin), "odx_train").assign(cohort="TCGA"))
    u = regions(os.path.join(a.data_root, "uch"), "uch", a.workers)
    uc = pd.read_csv(a.uch_annotations); uc["slide"] = uc.slide.astype(str)
    u = u.merge(uc[["slide", "patient", "RS"]], on="slide")
    up = u.groupby("patient")[FEATS].mean().join(u.groupby("patient")[["RS"]].first())
    res.append(assoc(up, "RS").assign(cohort="UCH"))
    k = regions(os.path.join(a.data_root, "cptac"), "cptac", a.workers)
    cl = pd.read_csv(a.cptac_labels)
    k = k.merge(cl[["slide_id", "patient", "rs"]], left_on="slide", right_on="slide_id")
    kp = k.groupby("patient")[FEATS].mean().join(k.groupby("patient")[["rs"]].first())
    res.append(assoc(kp, "rs").assign(cohort="CPTAC-BRCA"))
    d = pd.concat(res); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); d.to_csv(a.out, index=False)
    print(d.pivot(index="feature", columns="cohort", values="rho").loc[FEATS].round(2).to_string())


if __name__ == "__main__":
    main()
