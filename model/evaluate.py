"""
Evaluate trained 5-fold models on one region set of a cohort.

  internal (TCGA-BRCA) : each fold model on its own test patients; mean +/- SD of the fold AUROCs
  external (UCH, CPTAC): the five fold models as an ensemble (mean of their slide probabilities),
                         no retraining or recalibration; patient AUROC with a 95% CI from 2,000
                         patient bootstrap resamples
A patient's score is the mean of their slide scores.

    python model/evaluate.py --run runs/n2_set0/odx_gated_dg128_L3_gcn --cohort tcga  --data data/tcga  --n_regions 2
    python model/evaluate.py --run runs/n2_set0/odx_gated_dg128_L3_gcn --cohort uch   --data data/uch   --n_regions 2
    python model/evaluate.py --run runs/n2_set0/odx_gated_dg128_L3_gcn --cohort cptac --data data/cptac --n_regions 2
    # region-draw experiment: test the same models on another set of regions
    python model/evaluate.py --run runs/n2_set1/odx_gated_dg128_L3_gcn --cohort uch --data data/uch --n_regions 2 --test_set 3
"""
import os, re, argparse, json
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

from data import load_cohort, batches, tcga_patient, boot_auc
from region_model import RegionModel

TAG = re.compile(r"^odx_(gated|img|graph)(?:_dg(\d+))?_L(\d+)_([a-z]+)$")


def load_models(run, dev, d_img=128):
    mode, dg, L, gnn = TAG.match(os.path.basename(run.rstrip("/"))).groups()
    models = []
    for f in range(5):
        m = RegionModel(in_dim=13, d_g=int(dg or 64), d_img=d_img, gnn_layers=int(L), gnn_type=gnn, mode=mode).to(dev)
        m.load_state_dict(torch.load(os.path.join(run, f"fold{f}_model.pt"), map_location=dev))
        models.append(m.eval())
    return models


@torch.no_grad()
def predict(model, items, dev):
    out = {}
    for g, im, r2s, _, sd in batches(items, 4, False, None):
        out.update(zip(sd, torch.sigmoid(model(g.to(dev), im.to(dev), r2s.to(dev), len(sd))).cpu().tolist()))
    return out


def evaluate(run, cohort, data, n_regions, test_set, labels, splits, dev):
    models = load_models(run, dev)
    regions = load_cohort(data, n_regions, test_set)
    if cohort == "tcga":
        lab = pd.read_csv(os.path.join(splits, "labels.csv"))
        lmap = dict(zip(lab.slide_id.astype(str), lab.label))
        aucs = []
        for f, m in enumerate(models):
            test = set(pd.read_csv(os.path.join(splits, f"splits_{f}.csv")).test.dropna())
            items = [(s, r, int(lmap[s])) for s, r in regions.items() if s in lmap and tcga_patient(s) in test]
            p = predict(m, items, dev)
            d = pd.DataFrame({"patient": [tcga_patient(s) for s in p], "label": [lmap[s] for s in p],
                              "prob": list(p.values())}).groupby("patient").agg(label=("label", "first"),
                                                                                prob=("prob", "mean"))
            aucs.append(roc_auc_score(d.label, d.prob))
        return dict(cohort=cohort, n_regions=n_regions, test_set=test_set, auroc=float(np.mean(aucs)),
                    sd=float(np.std(aucs, ddof=1)), fold_aurocs=[round(x, 4) for x in aucs])
    lab = pd.read_csv(labels); lab["slide_id"] = lab.slide_id.astype(str)
    lmap = dict(zip(lab.slide_id, lab.label))
    items = [(s, r, int(lmap[s])) for s, r in sorted(regions.items()) if s in lmap]
    preds = [predict(m, items, dev) for m in models]
    sl = lab[lab.slide_id.isin(preds[0])].copy()
    sl["score"] = sl.slide_id.map(lambda s: np.mean([p[s] for p in preds]))
    pat = sl.groupby("patient").agg(label=("label", "first"), score=("score", "mean"))
    lo, hi = boot_auc(pat.label.values, pat.score.values)
    return dict(cohort=cohort, n_regions=n_regions, test_set=test_set, n_patients=len(pat),
                n_pos=int(pat.label.sum()), auroc=float(roc_auc_score(pat.label, pat.score)),
                ci=[round(lo, 4), round(hi, 4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder with fold{0..4}_model.pt")
    ap.add_argument("--cohort", required=True, choices=["tcga", "uch", "cptac"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--n_regions", type=int, default=2)
    ap.add_argument("--test_set", type=int, default=0)
    ap.add_argument("--labels", default=None, help="external: labels/<cohort>_slides.csv")
    ap.add_argument("--splits", default="splits/odx")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"
    labels = a.labels or f"labels/{a.cohort}_slides.csv"
    r = evaluate(a.run, a.cohort, a.data, a.n_regions, a.test_set, labels, a.splits, dev)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
