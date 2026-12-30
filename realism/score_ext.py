"""score_ext.py : realism panel of an external generator against the same 9,318 real test photographs, same code as eval/r64_vs_a2/realism.py
(clean-fid Inception features, FID, KID, precision/recall k=5), at native size and after bicubic resize to 256 px. usage: score_ext.py <name> <glob>"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import sys, glob, json, numpy as np, torch
sys.path.insert(0, REPO + "lib")
from fid_by_device import feats_inception, load_inception
from fundus_fid import frechet
G = WORK; R = np.load(G + "eval/gen_eval_base/verify/feats.npz")["real"].astype(np.float64); m = load_inception("cuda")
def kid(a, b, n=50, k=1000, seed=0):
    r = np.random.RandomState(seed); d = a.shape[1]; v = []
    for _ in range(n):
        x = a[r.choice(len(a), k, False)]; y = b[r.choice(len(b), k, False)]; kf = lambda p, q: (p @ q.T / d + 1) ** 3
        kxx, kyy, kxy = kf(x, x), kf(y, y), kf(x, y); v.append((kxx.sum() - np.trace(kxx)) / (k * (k - 1)) + (kyy.sum() - np.trace(kyy)) / (k * (k - 1)) - 2 * kxy.mean())
    return float(np.mean(v))
def pr(real, fake, k=5):
    r = torch.tensor(real, dtype=torch.float32).cuda(); f = torch.tensor(fake, dtype=torch.float32).cuda(); drf = torch.cdist(r, f)
    rr = torch.cdist(r, r).kthvalue(k + 1, 1).values; rf = torch.cdist(f, f).kthvalue(k + 1, 1).values
    return (drf < rr[:, None]).any(0).float().mean().item(), (drf < rf[None, :]).any(1).float().mean().item()
name, P = sys.argv[1], sorted(glob.glob(sys.argv[2])); assert len(P) == 9318, len(P); out = {}
for s in (0, 256):
    f = feats_inception(P, m, "cuda", pre_size=s, workers=24).astype(np.float64); np.save(f"incep_{name}_{s}.npy", f.astype("float32")); p = pr(R, f)
    out["native" if s == 0 else str(s)] = dict(n=len(f), fid=float(frechet(R, f)), kid=kid(R, f), precision=p[0], recall=p[1]); print(name, s, out, flush=True)
json.dump(out, open(f"realism_{name}.json", "w"), indent=1)
