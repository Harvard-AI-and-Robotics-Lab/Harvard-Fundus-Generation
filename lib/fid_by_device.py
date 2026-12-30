#!/usr/bin/env python3
"""Inception-FID (clean-fid, Parmar et al. CVPR 2022) / KID / precision-recall for the 10k FID set,
overall, per device and on the v2-clean subset. `--extractor retfound` swaps in RETFound features.

Real and generated images are paired by image_path (build_fid_eval_set.py -> generate_fid_set.py).
The 512 protocol uses a real reference built from the originals at 512 (build_fid_reference.py,
--real-dir). Without it, real images come from the 224 px archive and `--fake-size 224` first
downsamples the generated images so both sides pass through the identical 224 -> 299 resize.
`--floor-set` adds a real-vs-real reference: a disjoint sample of TRAIN images with the same device
mix, i.e. the FID a perfect generator would score at this sample size.

    python fid_by_device.py --eval-set fid_eval_10k.csv --fake gen_ff_r32_cfg5 \
        --real-dir real512 --floor-set fid_floor_10k.csv --floor-dir floor512 --out fid512_ff_r32_cfg5.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fundus_fid import frechet, precision_recall

ROOT = "data/real_images_224"  # 224 px copies of the real photographs; override with --root


def load_retfound(weights, dev):
    import timm
    m = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, global_pool="avg")
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    sd = {k: v for k, v in sd.items() if not k.startswith(("decoder", "mask_token")) and "head" not in k}
    m.load_state_dict(sd, strict=False)
    return m.to(dev).eval()


@torch.no_grad()
def feats(paths, model, dev, bs=128):
    from PIL import Image
    import torchvision.transforms as T
    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC, antialias=True), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(dev)
        out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def load_inception(dev):
    from cleanfid.features import build_feature_extractor
    return build_feature_extractor("clean", device=torch.device(dev), use_dataparallel=False)


@torch.no_grad()
def feats_inception(paths, model, dev, pre_size=0, bs=100, workers=16):
    from cleanfid.utils import ResizeDataset
    from PIL import Image
    ds = ResizeDataset(paths, mode="clean")
    if pre_size:
        ds.custom_image_tranform = lambda x: np.asarray(
            Image.fromarray(x).resize((pre_size, pre_size), Image.BICUBIC))
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=workers)
    return np.concatenate([model(x.to(dev)).cpu().numpy() for x in dl])


def kid(f1, f2, n_sub=100, sub=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = f1.shape[1]
    vals = []
    for _ in range(n_sub):
        x = f1[rng.choice(len(f1), min(sub, len(f1)), replace=False)]
        y = f2[rng.choice(len(f2), min(sub, len(f2)), replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        m = len(x)
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals))


def real_path(p, real_dir=""):
    if real_dir:  # build_fid_reference.py output, named by image_path stem
        return f"{real_dir}/{Path(p).stem}.png"
    return f"{ROOT}/{p[len('Clip_Fundus/'):] if p.startswith('Clip_Fundus/') else p}"


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--fake", required=True, help="dir of <image_path stem>.png")
    ap.add_argument("--real-dir", default="", help="real reference built by build_fid_reference.py (else 224 px ROOT)")
    ap.add_argument("--extractor", choices=["inception", "retfound"], default="inception")
    ap.add_argument("--weights", default="", help="RETFound .pth (only with --extractor retfound)")
    ap.add_argument("--fake-size", type=int, default=0, help="downsample generated images to this size first (0 = off)")
    ap.add_argument("--floor-set", default="", help="build_fid_eval_set.py --floor-out CSV (TRAIN, same device mix)")
    ap.add_argument("--floor-dir", default="", help="its reference images (else 224 px ROOT)")
    ap.add_argument("--min-n", type=int, default=500, help="skip strata smaller than this")
    ap.add_argument("--root", default=ROOT, help="Clip_Fundus_224_Final dir holding the real 224 px images")
    ap.add_argument("--subset", default="", help="boolean column of --eval-set to keep (e.g. in_v2b)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ROOT = a.root

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ev = pd.read_csv(a.eval_set, dtype={"stem": str})
    if a.subset:
        ev = ev[ev[a.subset].astype(bool)].reset_index(drop=True)
    ev["fake"] = ev.image_path.map(lambda p: f"{a.fake}/{Path(p).stem}.png")  # generate_fid_set.py names by image_path
    ev = ev[ev.fake.map(lambda p: Path(p).exists())].reset_index(drop=True)
    print(f"pairs with a generated image: {len(ev):,}", flush=True)

    if a.extractor == "inception":
        model = load_inception(dev)
        ext = lambda paths, pre=0: feats_inception(paths, model, dev, pre)  # noqa: E731
    else:
        model = load_retfound(a.weights, dev)
        ext = lambda paths, pre=0: feats(paths, model, dev)  # noqa: E731  (resizes everything to 224 anyway)
    fr = ext([real_path(p, a.real_dir) for p in ev.image_path])
    ff = ext(ev.fake.tolist(), a.fake_size)

    if a.floor_set:
        fl = pd.read_csv(a.floor_set)
        fl_feat = ext([real_path(p, a.floor_dir) for p in fl.image_path])
        fl_by_dev = {d: fl_feat[(fl.device == d).to_numpy()] for d in fl.device.unique()}

    rows = []
    strata = {"all": np.ones(len(ev), bool), "clean_v2": ev.clean_v2.to_numpy(bool)}
    strata.update({f"device={d}": (ev.device == d).to_numpy() for d in ev.device.unique()})
    for name, m in strata.items():
        if m.sum() < a.min_n:
            continue
        r, f = fr[m], ff[m]
        prec, rec = precision_recall(r, f, 3)
        row = dict(stratum=name, n=int(m.sum()), fid=frechet(r, f), kid=kid(r, f), precision=prec, recall=rec)
        if a.floor_set and (name == "all" or name.startswith("device=")):
            fl_s = fl_feat if name == "all" else fl_by_dev.get(name.split("=", 1)[1])
            if fl_s is not None and len(fl_s) > 1:
                row["fid_floor_real_train"] = frechet(r, fl_s)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
