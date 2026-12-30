#!/usr/bin/env python3
"""Domain-aware FID + improved precision/recall for fundus generation.

Computes the Frechet distance AND precision/recall (Kynkaanniemi et al., NeurIPS 2019) between a
folder of real and a folder of generated images, in the feature space of **RETFound** (Zhou et al.,
Nature 2023) — a ViT-Large pretrained on 1.6M retinal images. Unlike ImageNet-Inception FID or
CLIP, these features encode retinal anatomy (optic disc, vessels, macula), so they actually
discriminate real fundus from fundus-coloured garbage (e.g. external-eye images).

Get RETFound color-fundus (CFP) weights once, e.g.:
    huggingface-cli download YukunZhou/RETFound_mae_natureCFP --local-dir ~/retfound
then pass --weights ~/retfound/RETFound_mae_natureCFP.pth   (or let the script try to fetch it).

Fallback if RETFound is unavailable: any fundus-trained ViT/CNN checkpoint works — point --weights
at it (and set --arch). The point is domain features, not ImageNet ones.
"""
from __future__ import annotations
import argparse, glob, os, sys
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--real", required=True)
    p.add_argument("--fake", required=True)
    p.add_argument("--weights", default="", help="RETFound CFP .pth (else tries HF download)")
    p.add_argument("--arch", default="vit_large_patch16_224")
    p.add_argument("--hf-repo", default="YukunZhou/RETFound_mae_natureCFP")
    p.add_argument("--hf-file", default="RETFound_mae_natureCFP.pth")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--k", type=int, default=3, help="kNN for precision/recall manifold")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def load_extractor(a, dev):
    import timm
    model = timm.create_model(a.arch, pretrained=False, num_classes=0)
    w = a.weights
    if not w:
        from huggingface_hub import hf_hub_download
        print(f"downloading RETFound weights from HF {a.hf_repo}...")
        w = hf_hub_download(repo_id=a.hf_repo, filename=a.hf_file)
    sd = torch.load(w, map_location="cpu", weights_only=False)  # RETFound ckpt holds an argparse.Namespace
    sd = sd.get("model", sd.get("state_dict", sd))
    sd = {k.replace("module.", ""): v for k, v in sd.items()
          if not k.startswith(("decoder", "mask_token")) and "head" not in k}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {a.arch}: {len(sd)} keys | missing {len(missing)} | unexpected {len(unexpected)}")
    return model.to(dev).eval()


@torch.no_grad()
def features(folder, model, dev, bs, limit):
    from PIL import Image
    import torchvision.transforms as T
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    files = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        files += glob.glob(os.path.join(folder, ext))
    files = sorted(files)
    if limit:
        files = files[:limit]
    feats = []
    for i in range(0, len(files), bs):
        batch = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i:i+bs]]).to(dev)
        feats.append(model(batch).cpu())
    print(f"  {folder}: {len(files)} images -> {model.num_features}-d features")
    return torch.cat(feats).numpy()


def frechet(f1, f2):
    from scipy import linalg
    m1, m2 = f1.mean(0), f2.mean(0)
    c1, c2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(c1 @ c2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float((m1 - m2) @ (m1 - m2) + np.trace(c1 + c2 - 2 * covmean))


def precision_recall(real, fake, k):
    r = torch.tensor(real); f = torch.tensor(fake)
    def kth_radius(x):
        d = torch.cdist(x, x)
        d.fill_diagonal_(float("inf"))
        return d.kthvalue(k, dim=1).values            # dist to k-th NN
    rr, rf = kth_radius(r), kth_radius(f)
    d_rf = torch.cdist(r, f)                            # [Nr, Nf]
    precision = (d_rf <= rr[:, None]).any(0).float().mean().item()   # fake within a real ball
    recall = (d_rf <= rf[None, :]).any(1).float().mean().item()      # real within a fake ball
    return precision, recall


def main():
    a = parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_extractor(a, dev)
    print("extracting features...")
    fr = features(a.real, model, dev, a.batch_size, a.limit)
    ff = features(a.fake, model, dev, a.batch_size, a.limit)
    fd = frechet(fr, ff)
    prec, rec = precision_recall(fr, ff, a.k)
    print(f"\n=== RETFound-space metrics ({a.fake} vs {a.real}) ===")
    print(f"  Frechet distance (domain-FID): {fd:.3f}   (lower = closer to real)")
    print(f"  Precision (fidelity):          {prec:.3f}   (frac generated on real manifold)")
    print(f"  Recall    (diversity):         {rec:.3f}   (frac real covered by generated)")


if __name__ == "__main__":
    sys.exit(main())
