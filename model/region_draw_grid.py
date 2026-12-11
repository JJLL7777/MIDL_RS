"""
Region-draw experiment (Table 1 of the paper): models trained on each of the first four
non-overlapping region sets are tested on each of the four sets, giving 4 x 4 = 16
train/test combinations per budget N (2 x 2 for N = 16, where 32 regions allow two sets).

Needs the gated models runs/n{N}_set{k}/odx_gated_dg128_L3_gcn for k = 0..3 (train.py --region_set k).
Prints and writes mean +/- SD over the combinations per cohort and budget.

    python model/region_draw_grid.py --data_root data --out runs/region_draw_grid.csv
"""
import argparse, os
import numpy as np, pandas as pd, torch

from evaluate import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--cohorts", nargs="+", default=["tcga", "cptac", "uch"])
    ap.add_argument("--out", default="runs/region_draw_grid.csv")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"
    rows = []
    for N in a.ns:
        n_sets = min(4, 32 // N)
        for k_tr in range(n_sets):
            run = os.path.join(a.runs, f"n{N}_set{k_tr}", "odx_gated_dg128_L3_gcn")
            if not all(os.path.exists(os.path.join(run, f"fold{f}_model.pt")) for f in range(5)):
                print(f"missing {run}, skipped"); continue
            for c in a.cohorts:
                for k_te in range(n_sets):
                    r = evaluate(run, c, os.path.join(a.data_root, c), N, k_te, f"labels/{c}_slides.csv",
                                 "splits/odx", dev)
                    rows.append(dict(cohort=c, N=N, train_set=k_tr, test_set=k_te, auroc=r["auroc"]))
                    print(rows[-1], flush=True)
    d = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); d.to_csv(a.out, index=False)
    s = d.groupby(["cohort", "N"]).auroc.agg(combos="count", mean="mean", sd="std").reset_index()
    print((s.assign(mean=100 * s["mean"], sd=100 * s["sd"])).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
