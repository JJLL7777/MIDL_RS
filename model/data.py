"""
Loading region graphs + tile embeddings, batching slides, and metrics.

Data layout of one cohort (what preprocessing/ writes):
    <root>/graphs/<slide_id>__r<i>_....pt     one cell graph per region (torch_geometric Data)
    <root>/fm_emb/*.pt                        UNI2-h caches {"stems", "emb": [R, 16, 3072]}
A region enters the model only if it has both a graph and an embedding.
"""
import os, re, glob
from collections import defaultdict
import numpy as np, pandas as pd, torch
from torch_geometric.data import Batch
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

RIDX = re.compile(r"__r(\d+)_")


def region_index(stem):
    return int(RIDX.search(stem).group(1))


def load_cohort(root, n_regions=2, region_set=0):
    """-> {slide_id: [(region_stem, graph, img [16, D]), ...]}

    Uses the regions r[k N] .. r[(k+1) N - 1] of each slide (N = n_regions, k = region_set), for
    slides that have region r0 or r1, i.e. the cohort of the two-region budget. Set 0 is the draw
    reported in the main results; sets k > 0 are the non-overlapping draws of the region-draw
    experiment. A slide with no region in a set is left out of that set.
    """
    lo, hi = region_set * n_regions, (region_set + 1) * n_regions
    fms = [torch.load(p) for p in sorted(glob.glob(os.path.join(root, "fm_emb", "*.pt")))]
    idx = {s: (fm, i) for fm in fms for i, s in enumerate(fm["stems"])}
    paths = sorted(glob.glob(os.path.join(root, "graphs", "*.pt")), key=os.path.basename)
    stems = [os.path.basename(p)[:-3] for p in paths]
    base = {rs.split("__")[0] for rs in stems if rs in idx and region_index(rs) < 2}
    slides = defaultdict(list)
    for p, rs in zip(paths, stems):
        sid = rs.split("__")[0]
        if sid in base and rs in idx and lo <= region_index(rs) < hi:
            fm, i = idx[rs]
            im = fm["emb"][i]
            slides[sid].append((rs, torch.load(p, weights_only=False), im.view(-1, im.shape[-1])))
    return dict(slides)


def batches(items, bs, shuffle, rng):
    """items: [(slide_id, regions, label)] -> (graph batch, tile embeddings, region->slide, labels, slide ids)."""
    order = rng.permutation(len(items)) if shuffle else np.arange(len(items))
    for s in range(0, len(order), bs):
        chunk = [items[i] for i in order[s:s + bs]]
        graphs, imgs, r2s, ys, sids = [], [], [], [], []
        for k, (sid, regs, y) in enumerate(chunk):
            for _, g, im in regs:
                graphs.append(g); imgs.append(im); r2s.append(k)
            ys.append(y); sids.append(sid)
        yield (Batch.from_data_list(graphs), torch.stack(imgs), torch.tensor(r2s),
               torch.tensor(ys, dtype=torch.float), sids)


def tcga_patient(slide_id):
    """TCGA patient barcode, e.g. TCGA-S3-AA15."""
    return slide_id[:12]


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p); pred = (p >= 0.5).astype(int)
    return dict(auc=roc_auc_score(y, p), acc=accuracy_score(y, pred),
                f1_pos=f1_score(y, pred), f1_macro=f1_score(y, pred, average="macro"))


def boot_auc(y, s, n=2000, seed=0):
    """95% CI of the AUROC from n patient bootstrap resamples."""
    rng = np.random.RandomState(seed); out = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(set(y[i])) > 1:
            out.append(roc_auc_score(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])
