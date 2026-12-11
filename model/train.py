"""
Train the region model on TCGA-BRCA under the 5-fold protocol of Guo et al. (2026):
patient-level, label-stratified, 7:1:2 train/validation/test per fold (splits/odx/).

Per fold: AdamW (lr 1e-4, weight decay 1e-3), cosine annealing to 1e-6, 60 epochs, batch of
4 slides, class-weighted BCE (pos_weight = n_neg / n_pos over training slides). The checkpoint
with the best patient-level validation AUROC is applied to the test fold. A patient's score is the
mean of their slide probabilities.

    python model/train.py --data data/tcga --mode gated --n_regions 2              # main model, N = 2
    python model/train.py --data data/tcga --mode img   --n_regions 2              # image-only ablation
    python model/train.py --data data/tcga --mode gated --n_regions 4 --region_set 1   # region-draw set 1

Output: <out>/<tag>/fold{k}_{model.pt,result.csv,test_preds.csv,history.csv}, folds.csv, summary.txt
"""
import os, copy, argparse, time, glob, random
from collections import defaultdict
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import load_cohort, batches, tcga_patient, metrics
from region_model import RegionModel


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def run(model, items, dev, crit, opt=None, bs=4, rng=None):
    model.train(opt is not None)
    out, ys, sids, tot = [], [], [], 0.0
    with torch.set_grad_enabled(opt is not None):
        for g, im, r2s, y, sd in batches(items, bs, opt is not None, rng):
            g = g.to(dev)
            logit = model(g, im.to(dev), r2s.to(dev), len(sd))
            loss = crit(logit, y.to(dev))
            if opt is not None:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(sd)
            out += torch.sigmoid(logit).detach().cpu().tolist(); ys += y.tolist(); sids += sd
    return tot / len(ys), np.array(ys), np.array(out), sids


def to_patient(sids, ys, ps):
    d = pd.DataFrame({"patient": [tcga_patient(s) for s in sids], "label": ys, "prob": ps})
    return d.groupby("patient").agg(label=("label", "first"), prob=("prob", "mean")).reset_index()


def run_tag(a):
    tag = f"odx_{a.mode}" + (f"_dg{a.d_g}" if a.mode != "img" else "") + f"_L{a.gnn_layers}_{a.gnn_type}"
    return os.path.join(a.out, f"n{a.n_regions}_set{a.region_set}", tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tcga", help="cohort folder with graphs/ and fm_emb/")
    ap.add_argument("--splits", default="splits/odx", help="labels.csv + splits_{0..4}.csv")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--mode", default="gated", choices=["gated", "img", "graph"])
    ap.add_argument("--n_regions", type=int, default=2, help="region budget N")
    ap.add_argument("--region_set", type=int, default=0, help="k: use regions r[kN]..r[(k+1)N-1]")
    ap.add_argument("--d_g", type=int, default=128)
    ap.add_argument("--d_img", type=int, default=128)
    ap.add_argument("--gnn_layers", type=int, default=3)
    ap.add_argument("--gnn_type", default="gcn")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--fold", type=int, default=-1, help="-1 = all five")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"

    out = run_tag(a); os.makedirs(out, exist_ok=True); tag = os.path.basename(out)
    lab = pd.read_csv(os.path.join(a.splits, "labels.csv"))
    lab_map = dict(zip(lab.slide_id.astype(str), lab.label))
    cohort = load_cohort(a.data, a.n_regions, a.region_set)
    by_pat = defaultdict(list)
    for sid, regs in cohort.items():
        if sid in lab_map:
            by_pat[tcga_patient(sid)].append((sid, regs, int(lab_map[sid])))
    print(f"[{tag}] N={a.n_regions} set {a.region_set}: {sum(map(len, by_pat.values()))} slides / "
          f"{len(by_pat)} patients with regions", flush=True)

    for f in (range(5) if a.fold < 0 else [a.fold]):
        res = os.path.join(out, f"fold{f}_result.csv")
        if os.path.exists(res):
            continue
        set_seed(a.seed + f); rng = np.random.RandomState(a.seed + f); t0 = time.time()
        sp = pd.read_csv(os.path.join(a.splits, f"splits_{f}.csv"))
        part = {c: [it for p in sp[c].dropna() for it in by_pat.get(p, [])] for c in sp.columns}
        model = RegionModel(in_dim=13, d_g=a.d_g, d_img=a.d_img, gnn_layers=a.gnn_layers, gnn_type=a.gnn_type,
                            mode=a.mode, dropout=a.dropout).to(dev)
        npos = max(1, sum(y for _, _, y in part["train"]))
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(part["train"]) - npos) / npos], device=dev))
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.01)
        best, state, hist = -1, None, []
        for ep in range(1, a.epochs + 1):
            trl, *_ = run(model, part["train"], dev, crit, opt, a.batch_size, rng)
            vl, ys, ps, sids = run(model, part["val"], dev, crit, bs=a.batch_size)
            pv = to_patient(sids, ys, ps); va = roc_auc_score(pv.label, pv.prob)
            sched.step(); hist.append((ep, trl, vl, va))
            if va > best:
                best, state = va, copy.deepcopy(model.state_dict())
            if ep % 10 == 0:
                print(f"[{tag} f{f}] ep {ep} train {trl:.3f} val {vl:.3f}/{va:.3f} best {best:.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        model.load_state_dict(state)
        torch.save(state, os.path.join(out, f"fold{f}_model.pt"))
        pd.DataFrame(hist, columns=["epoch", "train_loss", "val_loss", "val_auc"]).to_csv(
            os.path.join(out, f"fold{f}_history.csv"), index=False)
        _, ys, ps, sids = run(model, part["test"], dev, crit, bs=a.batch_size)
        pt = to_patient(sids, ys, ps); pt.to_csv(os.path.join(out, f"fold{f}_test_preds.csv"), index=False)
        m = metrics(pt.label, pt.prob)
        m.update(fold=f, val_auc=best, n_test=len(pt),
                 img_gate=float(model.img_gate.detach()) if a.mode == "gated" else np.nan)
        pd.DataFrame([m]).to_csv(res, index=False)
        print(f"[{tag} f{f}] TEST auc {m['auc']:.3f} gate {m['img_gate']:.2f} ({time.time() - t0:.0f}s)", flush=True)

    rs = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(out, "fold*_result.csv")))]
    if len(rs) == 5:
        r = pd.concat(rs); r.to_csv(os.path.join(out, "folds.csv"), index=False)
        s = " ".join(f"{c} {100 * r[c].mean():.1f}±{100 * r[c].std():.1f}" for c in ["auc", "acc", "f1_pos"]) + \
            (f" gate {r.img_gate.mean():.2f}" if a.mode == "gated" else "")
        print(f"[{tag}] 5-fold: {s}"); open(os.path.join(out, "summary.txt"), "w").write(s + "\n")


if __name__ == "__main__":
    main()
