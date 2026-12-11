"""
Step 1 (TCGA-BRCA, CPTAC-BRCA): cut 1 x 1 mm tissue regions from DICOM whole-slide images.

Each slide is streamed from the NCI Imaging Data Commons (IDC) into a temporary folder (or read
from a local DICOM folder), N regions are cut, and the download is deleted again, so disk use
stays at one slide per worker.

Region choice (Section 2.1 of the paper):
  * Otsu tissue mask on a pyramid level of at most 4000 px
  * candidate windows of 4096 x 4096 level-0 px (1.02 mm at 0.25 um/px) on a half-window stride
  * keep windows with tissue fraction >= 0.6 (0.3 if none qualifies)
  * draw N non-overlapping windows at random with a seed fixed per slide
The draw is a greedy pass over one seeded shuffle, so the first k regions of a 32-region draw
are exactly the k-region draw: region budgets are nested.

20x slides (~0.5 um/px) are cut at 2048 px into --out_20x; sr_regions.py upsamples them x2.

Output: <out>/<slide_id>__r<i>_x<X>_y<Y>.png and <out>/_manifest_shard<S>.csv

    # TCGA: stream from IDC (seed from the DICOM SeriesInstanceUID, as in the paper)
    python preprocessing/extract_regions_idc.py --series manifests/tcga_idc_series.csv \
        --out data/tcga/regions --out_20x data/tcga/regions_20x --tmp data/tcga/_tmp --regions 32
    # CPTAC: stream from IDC (seed from the slide id, as in the paper)
    python preprocessing/extract_regions_idc.py --series manifests/cptac_idc_series.csv --seed slide_id \
        --out data/cptac/regions --out_20x data/cptac/regions_20x --tmp data/cptac/_tmp --regions 32
"""
import argparse, os, csv, shutil, traceback, zlib, signal
import numpy as np, pandas as pd, cv2


def pick(mask, sc, W, H, src, thr, k, seed):
    """k non-overlapping src x src windows with tissue >= thr, drawn from one seeded shuffle."""
    step = src // 2
    cand = []
    for Y in range(0, H - src + 1, step):
        for X in range(0, W - src + 1, step):
            t = mask[int(Y / sc):max(int((Y + src) / sc), int(Y / sc) + 1),
                     int(X / sc):max(int((X + src) / sc), int(X / sc) + 1)]
            if t.size and t.mean() >= thr:
                cand.append((X, Y, float(t.mean())))
    rng = np.random.RandomState(seed); rng.shuffle(cand)
    chosen = []
    for X, Y, tf in cand:
        if all(abs(X - x) >= src or abs(Y - y) >= src for x, y, _ in chosen):
            chosen.append((X, Y, tf))
        if len(chosen) == k:
            break
    return chosen


def slide_seed(row, rule):
    if rule == "slide_id":
        return zlib.crc32(row.slide_id.encode())
    return int(row.SeriesInstanceUID.replace(".", "")[-8:])


def _alarm(*_):
    raise TimeoutError("slide took longer than --timeout")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True,
                    help="csv with slide_id,mpp and either SeriesInstanceUID (IDC) or series_dir (local DICOM)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out_20x", required=True)
    ap.add_argument("--tmp", default="_tmp_idc")
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--regions", type=int, default=32)
    ap.add_argument("--min_tissue", type=float, default=0.6)
    ap.add_argument("--seed", default="uid", choices=["uid", "slide_id"],
                    help="per-slide seed: uid = last 8 digits of the SeriesInstanceUID (TCGA), "
                         "slide_id = crc32 of the slide id (CPTAC)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only the first n slides of this shard")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per slide (IDC downloads can hang)")
    a = ap.parse_args()

    from wsidicom import WsiDicom
    for d in (a.out, a.out_20x):
        os.makedirs(d, exist_ok=True)
    rows = pd.read_csv(a.series).iloc[a.shard::a.nshard]
    if a.limit:
        rows = rows.iloc[:a.limit]
    local = "series_dir" in rows.columns
    client = None
    if not local:
        from idc_index import IDCClient
        client = IDCClient()
    tmp = os.path.join(a.tmp, f"shard{a.shard}")
    done_f = os.path.join(a.out, f"_done_shard{a.shard}.txt")
    done = set(open(done_f).read().split()) if os.path.exists(done_f) else set()
    w = csv.writer(open(os.path.join(a.out, f"_manifest_shard{a.shard}.csv"), "a", newline=""))
    signal.signal(signal.SIGALRM, _alarm)

    for n, r in enumerate(rows.itertuples(), 1):
        stem = r.slide_id
        if stem in done:
            continue
        signal.alarm(a.timeout)
        try:
            if not local:
                shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
                client.download_from_selection(downloadDir=tmp, seriesInstanceUID=[r.SeriesInstanceUID],
                                               dirTemplate=None, quiet=True, show_progress_bar=False)
            slide = WsiDicom.open(r.series_dir if local else tmp)
            W, H = slide.size.width, slide.size.height
            mpp = slide.levels[0].pixel_spacing.width * 1000 if slide.levels[0].pixel_spacing else r.mpp
            src = a.size if mpp < 0.35 else a.size // 2
            lv = slide.levels[-1]
            for l in slide.levels:
                if max(l.size.width, l.size.height) <= 4000:
                    lv = l; break
            sc = W / lv.size.width
            thumb = np.array(slide.read_region((0, 0), lv.level, (lv.size.width, lv.size.height)).convert("RGB"))
            g = cv2.GaussianBlur(cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
            _, mask = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            seed = slide_seed(r, a.seed)
            chosen = pick(mask, sc, W, H, src, a.min_tissue, a.regions, seed) or \
                pick(mask, sc, W, H, src, 0.3, a.regions, seed)
            dst = a.out if src == a.size else a.out_20x
            for i, (X, Y, tf) in enumerate(chosen):
                name = f"{stem}__r{i}_x{X}_y{Y}.png"
                img = slide.read_region((X, Y), 0, (src, src)).convert("RGB")
                img.save(os.path.join(dst, name + ".part"), format="PNG")     # not *.png until complete
                os.replace(os.path.join(dst, name + ".part"), os.path.join(dst, name))
                w.writerow([stem, i, X, Y, src, round(tf, 3), round(mpp, 4)])
            slide.close()
            open(done_f, "a").write(stem + "\n")
            print(f"[{a.shard}] {n}/{len(rows)} {stem[:23]} {len(chosen)} regions mpp {mpp:.3f}", flush=True)
        except Exception:
            open(os.path.join(a.out, "_failed.txt"), "a").write(f"{stem}\n{traceback.format_exc()}\n")
            print(f"[{a.shard}] FAILED {stem[:23]}", flush=True)
        finally:
            signal.alarm(0)
            if not local:
                shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
