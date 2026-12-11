"""
Step 5: one cell graph per 4096 px region from its HoVer-Net JSON.

HoVer-Net ran on the whole region, so nuclei on the 1024 px tile lines are whole and the Delaunay
graph runs straight across them: the graph sees the full 1 mm field while each UNI2-h embedding
sees one tile. Nodes carry the 13-d descriptor of graph_features.node_features; the extra per-node
field `tile` (0..15, row-major) records which UNI2-h tile the nucleus sits in. Regions with fewer
than 4 nuclei (background) yield no graph.

    python preprocessing/build_region_graphs.py --json_dir data/tcga/hovernet/json --out data/tcga/graphs
"""
import argparse, glob, os
from multiprocessing import Pool
import numpy as np, torch
from torch_geometric.data import Data

from graph_features import load_nuclei, node_features, delaunay_edges

TILE = 1024


def one(job):
    jp, out = job
    dst = os.path.join(out, os.path.basename(jp)[:-5] + ".pt")
    if os.path.exists(dst):
        return "skip"
    try:
        coords, types, probs, morph = load_nuclei(jp)
        if len(coords) < 4:
            return "empty"
        x = node_features(coords, types, probs, morph)
        ei = delaunay_edges(coords.astype(np.float64))
        tile = (coords[:, 1] // TILE).clip(0, 3) * 4 + (coords[:, 0] // TILE).clip(0, 3)
        torch.save(Data(x=torch.tensor(x, dtype=torch.float), edge_index=torch.tensor(ei, dtype=torch.long),
                        pos=torch.tensor(coords, dtype=torch.float), y=torch.tensor(types, dtype=torch.long),
                        tile=torch.tensor(tile, dtype=torch.long)), dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        return len(coords)
    except Exception as e:
        return f"ERR {os.path.basename(jp)}: {str(e)[:100]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--stems", default=None, help="text file of region stems: build only these (from --json_dir)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stems:
        jobs = [(os.path.join(a.json_dir, s + ".json"), a.out) for s in open(a.stems).read().split()]
    else:
        jobs = [(p, a.out) for p in sorted(glob.glob(os.path.join(a.json_dir, "*.json")))]
    n = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=4):
            if isinstance(r, str) and r.startswith("ERR"):
                print(r, flush=True)
            elif isinstance(r, int):
                n.append(r)
    print(f"built {len(n)} region graphs, nuclei/region mean {np.mean(n) if n else 0:.0f} "
          f"(min {min(n, default=0)}, max {max(n, default=0)})  GRAPHS DONE", flush=True)


if __name__ == "__main__":
    main()
