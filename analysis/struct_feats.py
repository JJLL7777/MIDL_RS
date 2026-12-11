"""
32-d structural node features for the region cell graphs (node-feature variant F1:
13-d feat_morph + these 32 = 45-d). Coordinates only (graph .pt `pos`, HoVer-Net
centroids in region px, 0.25 um/px), same node order as the graph. Raw values are
cached; log1p (SIZE_COLS) -> clip at train p99.9 -> z-score is done at training time
with train-split statistics only.

Two caches: <out> (absolute px values) and <out>_ratio.pt, where every SIZE_COLS channel
is divided by its median within the region -- self-normalised, so immune to a global
scale difference between cohorts (UCH nuclei sit ~15% further apart than TCGA's).

coordinate-based (16)
   0- 3  Voronoi cell area, perimeter, max chord, eccentricity
         (cells clipped to the region box by mirroring the points across its 4 edges)
   4- 9  kNN distance mean / SD for k = 3, 5, 7
  10-14  number of other nuclei within r = 15, 30, 50, 75, 100 um (60 ... 400 px)
  15     boundary flag (convex-hull vertex = unbounded Voronoi cell before clipping)
graph-based (16), on the same Delaunay triangulation as the graph's edges
  16-19  incident triangles: side length mean / SD, area mean / SD
  20-21  incident Euclidean-MST edge length mean / SD
  22-23  Delaunay degree, local clustering coefficient
  24-31  RWSE: diag(P^k), P = D^-1 A, k = 2..9 (k = 1 is identically 0 without self-loops)

    python analysis/struct_feats.py --graphs data/tcga/graphs --out data/tcga/struct_feats.pt
(used by morphology.py for the Delaunay / Voronoi descriptors)
"""
import argparse, glob, os
from multiprocessing import Pool
import numpy as np, torch, scipy.sparse as sp
from scipy.spatial import Voronoi, Delaunay, ConvexHull, cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree

BOX = 4096.0
UM_PER_PX = 0.25
RADII_UM = (15, 30, 50, 75, 100)
NAMES = (["vor_area", "vor_perim", "vor_maxchord", "vor_ecc"]
         + [f"knn{k}_{s}" for k in (3, 5, 7) for s in ("mean", "sd")]
         + [f"dens_{r}um" for r in RADII_UM] + ["boundary"]
         + ["tri_side_mean", "tri_side_sd", "tri_area_mean", "tri_area_sd", "mst_mean", "mst_sd",
            "degree", "clustering"] + [f"rwse{k}" for k in range(2, 10)])


# scale-dependent channels: Voronoi area/perimeter/chord, kNN, triangle, MST
SIZE_COLS = [0, 1, 2, 4, 5, 6, 7, 8, 9, 16, 17, 18, 19, 20, 21]


def polygon_stats(v):
    """convex polygon vertices (any order) -> area, perimeter, max chord, eccentricity."""
    c = v.mean(0); v = v[np.argsort(np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0]))]
    x, y = v[:, 0], v[:, 1]; xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y; a = cr.sum() / 2
    per = np.hypot(xn - x, yn - y).sum()
    chord = np.sqrt(((v[:, None] - v[None]) ** 2).sum(-1)).max()
    cx = ((x + xn) * cr).sum() / (6 * a); cy = ((y + yn) * cr).sum() / (6 * a)
    ixx = ((y * y + y * yn + yn * yn) * cr).sum() / 12 - a * cy * cy
    iyy = ((x * x + x * xn + xn * xn) * cr).sum() / 12 - a * cx * cx
    ixy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cr).sum() / 24 - a * cx * cy
    l = np.linalg.eigvalsh(np.array([[iyy, ixy], [ixy, ixx]]))
    ecc = np.sqrt(max(0.0, 1 - l[0] / l[1])) if l[1] > 0 else 0.0
    return abs(a), per, chord, ecc


def mean_sd(vals, idx, n):
    """per-node mean / SD of vals scattered to node idx."""
    cnt = np.bincount(idx, minlength=n).astype(float)
    s = np.bincount(idx, vals, n); s2 = np.bincount(idx, vals * vals, n)
    m = np.divide(s, cnt, out=np.zeros(n), where=cnt > 0)
    var = np.divide(s2, cnt, out=np.zeros(n), where=cnt > 0) - m * m
    return m, np.sqrt(np.clip(var, 0, None))


def features(pos):
    n = len(pos); f = np.zeros((n, 32))
    # Voronoi clipped to the box: mirror across the 4 edges
    m = [pos, pos * [-1, 1], pos * [1, -1], pos * [-1, 1] + [2 * BOX, 0], pos * [1, -1] + [0, 2 * BOX]]
    vor = Voronoi(np.concatenate(m))
    for i in range(n):
        reg = vor.regions[vor.point_region[i]]
        f[i, 0:4] = polygon_stats(vor.vertices[reg])
    # kNN and density
    tree = cKDTree(pos)
    d, _ = tree.query(pos, k=min(8, n))
    for j, k in enumerate((3, 5, 7)):            # regions with < k+1 nuclei use all n-1 neighbours
        kk = min(k, n - 1)
        f[:, 4 + 2 * j] = d[:, 1:kk + 1].mean(1); f[:, 5 + 2 * j] = d[:, 1:kk + 1].std(1)
    for j, r in enumerate(RADII_UM):
        f[:, 10 + j] = tree.query_ball_point(pos, r / UM_PER_PX, return_length=True) - 1
    f[ConvexHull(pos).vertices, 15] = 1
    # Delaunay triangles
    tri = Delaunay(pos).simplices
    p = pos[tri]                                                   # [T,3,2]
    sides = np.stack([np.linalg.norm(p[:, 1] - p[:, 2], axis=1), np.linalg.norm(p[:, 0] - p[:, 2], axis=1),
                      np.linalg.norm(p[:, 0] - p[:, 1], axis=1)], 1)
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    vi = tri.ravel()
    f[:, 16], f[:, 17] = mean_sd(np.repeat(sides, 3, 0).ravel(), np.repeat(vi, 3), n)
    f[:, 18], f[:, 19] = mean_sd(np.repeat(area, 3), vi, n)
    # Delaunay adjacency (same edge set as delaunay_edges)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    e = np.unique(np.sort(e, 1), axis=0)
    w = np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    mst = minimum_spanning_tree(sp.coo_matrix((w + 1e-6, (e[:, 0], e[:, 1])), (n, n))).tocoo()
    ml = mst.data - 1e-6
    f[:, 20], f[:, 21] = mean_sd(np.r_[ml, ml], np.r_[mst.row, mst.col], n)
    deg = np.asarray(A.sum(1)).ravel(); f[:, 22] = deg
    tri_cnt = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
    f[:, 23] = np.divide(2 * tri_cnt, deg * (deg - 1), out=np.zeros(n), where=deg > 1)
    P = sp.diags(1 / np.maximum(deg, 1)) @ A; Pk = P @ P          # k = 2
    for k in range(8):
        f[:, 24 + k] = Pk.diagonal()
        if k < 7:
            Pk = Pk @ P
    return f.astype(np.float32), len(e)


def one(path):
    g = torch.load(path, weights_only=False)
    pos = g.pos.double().numpy()
    try:
        f, ne = features(pos)
    except Exception as ex:
        return os.path.basename(path)[:-3], None, f"ERR {str(ex)[:120]}"
    note = "" if 2 * ne == g.edge_index.shape[1] else f"edge mismatch {2*ne} vs {g.edge_index.shape[1]}"
    r = f.copy()
    for j in SIZE_COLS:
        med = np.median(f[:, j])
        r[:, j] = f[:, j] / (med if med > 0 else max(f[:, j].mean(), 1e-6))
    return os.path.basename(path)[:-3], (torch.from_numpy(f), torch.from_numpy(r)), note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.graphs, "*.pt")))
    feats, ratio, notes = {}, {}, []
    with Pool(a.workers) as pool:
        for i, (stem, f, note) in enumerate(pool.imap_unordered(one, paths, chunksize=4), 1):
            if f is not None:
                feats[stem], ratio[stem] = f
            if note:
                notes.append(f"{stem}: {note}")
            if i % 500 == 0:
                print(f"  {i}/{len(paths)}", flush=True)
    for path, d in [(a.out, feats), (a.out[:-3] + "_ratio.pt", ratio)]:
        torch.save({"names": NAMES, "size_cols": SIZE_COLS, "feat": d}, path + ".tmp"); os.replace(path + ".tmp", path)
    print(f"saved {len(feats)}/{len(paths)} regions -> {a.out}")
    for n in notes[:20]:
        print("  NOTE", n)
    if len(notes) > 20:
        print(f"  ... {len(notes)} notes")


if __name__ == "__main__":
    main()
