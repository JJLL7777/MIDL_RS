"""
Step 4: UNI2-h embeddings of the 16 tiles of every 4096 px region (Section 2.2).

Each region is cut into its 4 x 4 grid of 1024 px tiles; each tile into a 4 x 4 grid of 256 px
mini-patches resized to 224 px. Every mini-patch is embedded by the frozen UNI2-h encoder
(CLS token concatenated with the mean patch token, 3072-d) and the 16 mini-patch embeddings
of a tile are averaged.

Output .pt: {"stems": [region stem], "emb": [R, 16, 3072] fp16,
             "tile_xy": [16, 2] tile offsets (x, y) inside the region, row-major}

UNI2-h is gated on the Hugging Face hub: accept its terms at
https://huggingface.co/MahmoodLab/UNI2-h and log in (`huggingface-cli login`) first.

    python preprocessing/embed_regions.py --regions data/tcga/regions --out data/tcga/fm_emb/uni2h.pt --half
"""
import argparse, glob, os, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

Image.MAX_IMAGE_PIXELS = None


def build_uni2h(device, half=False):
    """-> (forward_fn [B,3,224,224] -> [B,3072], out_dim, mean, std); pooling = CLS || mean patch token."""
    import timm
    from timm.data import resolve_model_data_config
    m = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=224, patch_size=14, depth=24,
                          num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
                          no_embed_class=True, reg_tokens=8, mlp_layer=timm.layers.SwiGLUPacked,
                          act_layer=torch.nn.SiLU, dynamic_img_size=True)
    cfg = resolve_model_data_config(m)
    m = m.eval().to(device)
    if half and device != "cpu":
        m = m.half()
    n_prefix = getattr(m, "num_prefix_tokens", 1)          # 1 CLS + 8 register tokens

    def fwd(x):
        if half:
            x = x.half()
        tok = m.forward_features(x)
        return torch.cat([tok[:, 0], tok[:, n_prefix:].mean(1)], dim=1)

    return fwd, 2 * m.num_features, cfg["mean"], cfg["std"]


def _atomic_save(obj, path):
    torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)


class Regions(Dataset):
    def __init__(self, paths, tiles, grid, mean, std):
        self.paths, self.t, self.g = paths, tiles, grid
        self.mean = torch.tensor(mean).view(1, 3, 1, 1); self.std = torch.tensor(std).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(Image.open(self.paths[i]).convert("RGB"))).permute(2, 0, 1)
        T, g = self.t, self.g
        S = x.shape[1] // T                                   # 1024
        tiles = x[:, :S * T, :S * T].unfold(1, S, S).unfold(2, S, S)        # [3,T,T,S,S]
        tiles = tiles.permute(1, 2, 0, 3, 4).reshape(T * T, 3, S, S)
        c = S // g                                            # sub-view 256
        sub = tiles.unfold(2, c, c).unfold(3, c, c)           # [T*T,3,g,g,c,c]
        sub = sub.permute(0, 2, 3, 1, 4, 5).reshape(T * T * g * g, 3, c, c)
        sub = F.interpolate(sub.float().div_(255), size=(224, 224), mode="bilinear", align_corners=False)
        return (sub - self.mean) / self.std, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", type=int, default=4, help="region = tiles x tiles")
    ap.add_argument("--grid", type=int, default=4, help="sub-views per tile side")
    ap.add_argument("--chunk", type=int, default=64, help="images per forward")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save_every", type=int, default=200)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    fwd, dim, mean, std = build_uni2h(dev, a.half)
    paths = sorted(p for p in glob.glob(os.path.join(a.regions, "*.png")) if ".tmp." not in p)
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    T, g = a.tiles, a.grid
    emb = torch.zeros(len(paths), T * T, dim, dtype=torch.float16)
    done = np.zeros(len(paths), bool)
    part = a.out + ".part"
    if os.path.exists(part):
        ck = torch.load(part)
        idx = {s: i for i, s in enumerate(stems)}
        for s, e in zip(ck["stems"], ck["emb"]):
            if s in idx: emb[idx[s]] = e; done[idx[s]] = True
        print(f"resumed {done.sum()} regions", flush=True)
    todo = [i for i in range(len(paths)) if not done[i]]
    dl = DataLoader(Regions([paths[i] for i in todo], T, g, mean, std), batch_size=None,
                    num_workers=a.num_workers)
    t0 = time.time()
    with torch.no_grad():
        for n, (x, j) in enumerate(dl, 1):
            i = todo[j]
            feats = torch.cat([fwd(x[s:s + a.chunk].to(dev)).float().cpu() for s in range(0, len(x), a.chunk)])
            emb[i] = feats.view(T * T, g * g, dim).mean(1).half(); done[i] = True
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}  {n/(time.time()-t0):.2f} regions/s", flush=True)
            if n % a.save_every == 0:
                _atomic_save({"stems": [stems[k] for k in np.where(done)[0]], "emb": emb[done]}, part)
    S = 1024
    xy = torch.tensor([(c * S, r * S) for r in range(T) for c in range(T)])
    _atomic_save({"stems": stems, "emb": emb, "tile_xy": xy,
                  "meta": {"encoder": "uni2-h", "pool": "cls_mean", "grid": g, "tiles": T}}, a.out)
    if os.path.exists(part): os.remove(part)
    print(f"saved -> {a.out} {tuple(emb.shape)}  EMBED DONE", flush=True)


if __name__ == "__main__":
    main()
