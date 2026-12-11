"""
Nucleus features and Delaunay edges for the cell graphs (Section 2.1).

Node feature (13-d): centroid (2), one-hot PanNuke type (6), type confidence (1),
log area, log perimeter, bounding-box aspect ratio, convexity (4). The centroid and the
four shape terms are z-scored within the region.
"""
import json
import numpy as np
from scipy.spatial import ConvexHull, Delaunay, cKDTree

NUM_TYPES = 6


def _shoelace_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _perimeter(pts):
    return float(np.sum(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)))


def _convexity(pts, area):
    if len(pts) < 3:
        return 1.0
    try:
        return float(np.clip(area / (ConvexHull(pts).volume + 1e-6), 0.0, 1.0))
    except Exception:
        return 1.0


def _aspect_ratio(bbox):
    (r0, c0), (r1, c1) = bbox                     # HoVer-Net bbox: [[row0, col0], [row1, col1]]
    return float(np.clip((abs(r1 - r0) + 1e-6) / (abs(c1 - c0) + 1e-6), 0.1, 10.0))


def load_nuclei(json_path):
    """HoVer-Net JSON -> coords (N,2) [x, y], types (N,), type probs (N,), raw shape terms (N,4)."""
    with open(json_path) as f:
        data = json.load(f)
    nuc = data["nuc"] if "nuc" in data else data
    coords, types, probs, morph = [], [], [], []
    for info in nuc.values():
        coords.append(info["centroid"])
        types.append(int(info.get("type", 0)))
        probs.append(float(info.get("type_prob", 1.0)))
        pts = np.asarray(info.get("contour", []), dtype=np.float64)
        if len(pts) >= 3:
            area = _shoelace_area(pts); perim = _perimeter(pts); conv = _convexity(pts, area)
        else:
            area, perim, conv = 0.0, 0.0, 1.0
        morph.append([area, perim, _aspect_ratio(info.get("bbox", [[0, 0], [1, 1]])), conv])
    return (np.asarray(coords, dtype=np.float64), np.asarray(types, dtype=np.int64),
            np.asarray(probs, dtype=np.float64), np.asarray(morph, dtype=np.float64).reshape(-1, 4))


def _z(arr):
    return (arr - arr.mean(0)) / (arr.std(0) + 1e-6)


def node_features(coords, types, probs, morph_raw):
    """-> (N, 13) float array."""
    oh = np.zeros((len(types), NUM_TYPES)); oh[np.arange(len(types)), np.clip(types, 0, NUM_TYPES - 1)] = 1.0
    morph = morph_raw.copy()
    morph[:, 0] = np.log1p(morph[:, 0]); morph[:, 1] = np.log1p(morph[:, 1])
    return np.concatenate([_z(coords), oh, probs[:, None], _z(morph)], axis=1)


def _fallback_knn(pos, k=6):
    if len(pos) < 2:
        return np.zeros((2, 0), dtype=np.int64)
    _, idx = cKDTree(pos).query(pos, k=min(k + 1, len(pos)))
    src, dst = [], []
    for i, neigh in enumerate(np.atleast_2d(idx)):
        for j in np.atleast_1d(neigh)[1:]:
            src += [i, int(j)]; dst += [int(j), i]
    return np.asarray([src, dst])


def delaunay_edges(pos):
    """Undirected Delaunay adjacency (both directions). kNN fallback for degenerate point sets."""
    if len(pos) < 4:
        return _fallback_knn(pos)
    try:
        tri = Delaunay(pos)
    except Exception:
        return _fallback_knn(pos)
    e = set()
    for s in tri.simplices:
        for a in range(3):
            for b in range(a + 1, 3):
                i, j = int(s[a]), int(s[b])
                e.add((i, j) if i < j else (j, i))
    if not e:
        return _fallback_knn(pos)
    src = [i for i, j in e] + [j for i, j in e]
    dst = [j for i, j in e] + [i for i, j in e]
    return np.asarray([src, dst])
