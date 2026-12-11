"""
Step 2: bring every region to ~0.25 um/px with Swin2SR (Conde et al., 2022).

    20x TCGA / CPTAC regions (2048 px @ 0.5 um/px)  -> x2 -> 4096 px
        python preprocessing/sr_regions.py --in data/tcga/regions_20x --out data/tcga/regions
    UCH regions (1024 px @ ~1.0 um/px)               -> x4 -> 4096 px
        python preprocessing/sr_regions.py --in data/uch/regions_10x --out data/uch/regions \
            --model caidas/swin2SR-classical-sr-x4-64 --tile 256 --margin 16

A region does not fit Swin2SR in one pass, so it is cut into tiles with a context margin, each
tile is upscaled, the margin is cropped off and the outputs are pasted back. The margin removes
the padding artefacts Swin2SR leaves at tile edges, so there are no seams.
"""
import argparse, os, glob, time
import numpy as np, cv2, torch
from transformers import Swin2SRForImageSuperResolution

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="indir", required=True)
ap.add_argument("--out", dest="outdir", required=True)
ap.add_argument("--model", default="caidas/swin2SR-classical-sr-x2-64")
ap.add_argument("--tile", type=int, default=512)
ap.add_argument("--margin", type=int, default=32)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = Swin2SRForImageSuperResolution.from_pretrained(a.model).eval().to(dev)  # fp32: x2 NaNs in fp16
k = model.config.upscale
os.makedirs(a.outdir, exist_ok=True)

todo = [p for p in sorted(glob.glob(os.path.join(a.indir, "*.png")))
        if not os.path.exists(os.path.join(a.outdir, os.path.basename(p)))]
print(f"{len(todo)} regions to upscale x{k}", flush=True)
for n, p in enumerate(todo, 1):
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]; m, t = a.margin, a.tile
    pad = np.pad(img, ((m, m), (m, m), (0, 0)), mode="reflect")
    out = np.zeros((H * k, W * k, 3), np.uint8)
    for y in range(0, H, t):
        for x in range(0, W, t):
            crop = pad[y:y + t + 2 * m, x:x + t + 2 * m]
            xin = torch.from_numpy(crop).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
            # Swin2SR wants multiples of its window (8); 512+64 already is
            for attempt in range(60):          # shared GPU: wait out other users' peaks
                try:
                    with torch.no_grad():
                        sr = model(pixel_values=xin).reconstruction.clamp(0, 1)[0]
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache(); time.sleep(60)
            else:
                raise RuntimeError("GPU stayed full for 60 min")
            sr = (sr.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            out[y * k:(y + t) * k, x * k:(x + t) * k] = sr[m * k:(m + t) * k, m * k:(m + t) * k]
    dst = os.path.join(a.outdir, os.path.basename(p)); tmp = dst[:-4] + ".tmp.png"
    cv2.imwrite(tmp, cv2.cvtColor(out, cv2.COLOR_RGB2BGR)); os.replace(tmp, dst)
    print(f"  {n}/{len(todo)} {os.path.basename(p)[:23]}", flush=True)
print("SR DONE")
