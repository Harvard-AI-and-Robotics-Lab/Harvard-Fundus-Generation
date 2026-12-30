"""score_split.py : realism panel (same code as score_ext.py) for every generator against the 9,318 real test photographs, overall and split by
camera type of the test record: conventional (Topcon, Zeiss, Canon) and ultra-widefield (Optos). Text-conditioned generators (SD 3.5, RetinaLogos,
HFG on test records) are paired with the records, so their images are split by the record's camera; SynFundus-1M is unconditional, so all of its
9,318 images are compared with each real subset. Clarus widefield and unspecified cameras are in 'all' only."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import sys, glob, re, json, numpy as np, pandas as pd, torch
sys.path.insert(0, REPO + "lib")
from fid_by_device import feats_inception, load_inception
from fundus_fid import frechet
G = WORK; R = np.load(G + "eval/gen_eval_base/verify/feats.npz")["real"].astype(np.float64)
T = pd.read_parquet("hfg_test/test9318.parquet"); dev = T.device.values
M = {"all": np.ones(len(T), bool), "conventional": np.isin(dev, ["topcon", "zeiss", "canon"]), "ultra_widefield": dev == "optos"}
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
S = {"sd35": np.load(G + "eval/gen_eval_base/feats_base.npy")}
P = sorted(glob.glob("gen_retinalogos/shard*/*/images/*.png")); off = np.cumsum([0] + [sum(1 for _ in open(f"shards/cap_{s}")) for s in range(7)])
row = np.array([off[int(re.search(r"shard(\d)", p).group(1))] + int(p.split("/")[-1].split("_")[0]) for p in P]); assert sorted(row) == list(range(9318))
S["retinalogos"] = np.load("incep_retinalogos_0.npy")[np.argsort(row)]
hp = ["gen_hfg_test/" + p.split("/")[-1][:-4] + ".jpg" for p in T.image_path]
S["hfg_test"] = feats_inception(hp, load_inception("cuda"), "cuda", pre_size=0, workers=24); np.save("incep_hfg_test_0.npy", S["hfg_test"].astype("float32"))
U = {"synfundus": np.load("incep_synfundus_0.npy"), "medfusion": np.load("incep_medfusion_0.npy"), "hfg_dev300k_sample": np.load(G + "eval/r64_vs_a2/incep_r64_0.npy")}
out = {}
for name, f, paired in [(k, v, True) for k, v in S.items()] + [(k, v, False) for k, v in U.items()]:
    f = f.astype(np.float64); assert len(f) == 9318
    for g, m in M.items():
        if name.startswith("hfg_dev") and g != "all": continue
        r, x = R[m], (f[m] if paired else f); p = pr(r, x); out[f"{name}|{g}"] = dict(n_real=int(m.sum()), n_gen=len(x), fid=float(frechet(r, x)), kid=kid(r, x), precision=p[0], recall=p[1])
        o = out[f"{name}|{g}"]; print(f"{name:20s} {g:16s} real {o['n_real']:5d} gen {o['n_gen']:5d} FID {o['fid']:7.2f} KIDx1000 {o['kid']*1000:6.1f} P {p[0]:.3f} R {p[1]:.3f}", flush=True)
json.dump(out, open("realism_split.json", "w"), indent=1)
