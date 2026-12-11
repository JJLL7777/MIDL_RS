"""
Step 1 (UCH): build 1 x 1 mm regions from the Slideflow TFRecords released by Howard et al.
(https://doi.org/10.5281/zenodo.7490381, UCH_BRCA_RS.zip).

The UCH cohort is distributed only as 299 px JPEG tiles at ~1.01 um/px on a contiguous grid.
A region is a 4 x 4 block of tiles that all exist (i.e. all tissue), stitched to 1196 px and
centre-cropped to 1024 px (~1.03 mm). sr_regions.py later upsamples it x4 to 4096 px, the same
physical field and pixel density as a TCGA region.

Region choice mirrors extract_regions_idc.py: N non-overlapping complete blocks drawn from one
seeded shuffle (seed = crc32 of the slide id), so budgets are nested. Reads straight from the zip.

    python preprocessing/extract_regions_uch.py --zip data/raw/UCH_BRCA_RS.zip \
        --annotations data/raw/uch_annotations.csv --out data/uch/regions_10x --regions 32
"""
import argparse, io, os, zipfile, csv, zlib
import numpy as np, pandas as pd
from PIL import Image
import tfr


def read_tiles(data):
    """TFRecord bytes -> {(loc_x, loc_y): jpeg bytes}."""
    f = io.BytesIO(data); tiles = {}
    while True:
        h = f.read(12)
        if len(h) < 12:
            break
        L = int.from_bytes(h[:8], "little"); rec = f.read(L); f.read(4)
        e = tfr.example(rec)
        tiles[(e["loc_x"][0], e["loc_y"][0])] = e["image_raw"][0]
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--annotations", required=True, help="csv with a `slide` column: slides to process")
    ap.add_argument("--out", required=True)
    ap.add_argument("--regions", type=int, default=32)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--crop", type=int, default=1024)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    want = set(pd.read_csv(a.annotations).slide.astype(str))
    z = zipfile.ZipFile(a.zip)
    members = sorted(m for m in z.namelist() if m.endswith(".tfrecords")
                     and os.path.basename(m)[:-10] in want)[a.shard::a.nshard]
    if a.limit:
        members = members[:a.limit]
    done_f = os.path.join(a.out, f"_done_shard{a.shard}.txt")
    done = set(open(done_f).read().splitlines()) if os.path.exists(done_f) else set()
    w = csv.writer(open(os.path.join(a.out, f"_manifest_shard{a.shard}.csv"), "a", newline=""))

    for n, m in enumerate(members, 1):
        stem = os.path.basename(m)[:-10]
        if stem in done:
            continue
        tiles = read_tiles(z.read(m))
        xs = np.array(sorted({x for x, _ in tiles})); ys = np.array(sorted({y for _, y in tiles}))
        d = np.diff(xs); step = float(d[d < 1.5 * np.median(d)].mean()) if len(xs) > 1 else 118.75
        # snap locations to integer grid indices (the step alternates 118 / 119)
        gi = {(int(round((x - xs[0]) / step)), int(round((y - ys[0]) / step))): (x, y) for x, y in tiles}
        B = a.block
        cand = [(c, r) for (c, r) in gi if all((c + i, r + j) in gi for i in range(B) for j in range(B))]
        rng = np.random.RandomState(zlib.crc32(stem.encode())); rng.shuffle(cand)
        chosen = []
        for c, r in cand:
            if all(abs(c - c2) >= B or abs(r - r2) >= B for c2, r2 in chosen):
                chosen.append((c, r))
            if len(chosen) == a.regions:
                break
        for i, (c, r) in enumerate(chosen):
            name = f"{stem}__r{i}_c{c}_r{r}.png"
            canvas = Image.new("RGB", (299 * B, 299 * B))
            for dc in range(B):
                for dr in range(B):
                    canvas.paste(Image.open(io.BytesIO(tiles[gi[(c + dc, r + dr)]])).convert("RGB"),
                                 (299 * dc, 299 * dr))
            o = (299 * B - a.crop) // 2
            canvas.crop((o, o, o + a.crop, o + a.crop)).save(os.path.join(a.out, name + ".part"), format="PNG")
            os.replace(os.path.join(a.out, name + ".part"), os.path.join(a.out, name))
            x0, y0 = gi[(c, r)]
            w.writerow([stem, i, c, r, x0, y0, step])
        open(done_f, "a").write(stem + "\n")
        print(f"[{a.shard}] {n}/{len(members)} {stem} {len(tiles)} tiles -> {len(chosen)} regions", flush=True)


if __name__ == "__main__":
    main()
