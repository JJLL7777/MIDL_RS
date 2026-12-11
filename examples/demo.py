"""
Minimal end-to-end check on the bundled example regions (one 1 x 1 mm region per cohort):
  1. rebuild each cell graph from its HoVer-Net JSON and compare it with the shipped graph
  2. score each region with the paper's model (N = 2, gated, 5-fold ensemble in checkpoints/)
Runs on CPU in about a minute; no GPU, HoVer-Net or UNI2-h download needed.

    python examples/demo.py
"""
import os, sys, glob
import numpy as np, torch
from torch_geometric.data import Data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "preprocessing"), os.path.join(ROOT, "model")]
from graph_features import load_nuclei, node_features, delaunay_edges
from data import load_cohort
from evaluate import load_models, predict

for c in ("tcga", "cptac", "uch"):
    d = os.path.join(ROOT, "examples", c)
    jp = glob.glob(os.path.join(d, "hovernet/json/*.json"))[0]
    stem = os.path.basename(jp)[:-5]
    coords, types, probs, morph = load_nuclei(jp)
    x = torch.tensor(node_features(coords, types, probs, morph), dtype=torch.float)
    ei = torch.tensor(delaunay_edges(coords), dtype=torch.long)
    ref = torch.load(os.path.join(d, "graphs", stem + ".pt"), weights_only=False)
    same = torch.equal(x, ref.x) and torch.equal(ei, ref.edge_index)
    print(f"{c:<6} {stem[:40]:<40} {len(coords):>5} nuclei, {ei.shape[1] // 2:>6} edges, "
          f"graph rebuilt identically: {same}")

models = load_models(os.path.join(ROOT, "checkpoints", "odx_gated_dg128_L3_gcn"), "cpu")
print("\nRS high-risk probability of each example region (5-fold ensemble, one region per 'slide'):")
for c in ("tcga", "cptac", "uch"):
    cohort = load_cohort(os.path.join(ROOT, "examples", c), n_regions=2)
    items = [(s, r, 0) for s, r in cohort.items()]
    p = np.mean([list(predict(m, items, "cpu").values()) for m in models], axis=0)
    print(f"  {c:<6} {items[0][0][:40]:<40} p = {p[0]:.3f}  (gate g = "
          f"{np.mean([float(m.img_gate.detach()) for m in models]):.2f})")
