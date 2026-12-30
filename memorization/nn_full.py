"""nn_full.py : does the generator copy training photographs? Full-scale version of the 60,000-image check.
Features: original EVA02-CLIP (no fundus pretraining), cosine similarity.
  syn    : all 300,000 synthetic photographs      -> nearest of ALL 610,076 real training photographs of the generator
  heldout: 9,318 real photographs of test patients -> nearest training photograph (what a NEW real photograph looks like)
  train  : 60,000 random training photographs      -> nearest training photograph of ANOTHER patient
If synthetic images were copies, their nearest-training similarity would exceed that of new real photographs.
Writes nn_full.json, nn_full_top.parquet (the 200 most similar synthetic/training pairs, for visual review; real paths, keep private)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import json, numpy as np, pandas as pd, torch
G = WORK; W = G + "downstream/addexp/"
nz = lambda a: torch.nn.functional.normalize(torch.tensor(a.astype("float32")), dim=1).half().cuda()
R = nz(np.concatenate([np.load(W + "feat_train_0.npy"), np.load(W + "feat_train_1.npy")])); S = nz(np.load(W + "feat_syn.npy")); T = nz(np.load(G + "downstream/tstr/feat_test.npy"))
Tr = pd.read_parquet(G + "data/fc_full/train.parquet", columns=["image_path", "stem"]); J = pd.read_parquet(G + "downstream/clip_fc/syn300k.parquet", columns=["image_id", "image_path", "mrn_new", "stem"])
assert len(R) == len(Tr) == 610076 and len(S) == len(J) == 300000
tp = Tr.image_path.str.split("/").str[2]; pid_t = torch.tensor(pd.factorize(tp)[0]).cuda(); pos = {p: i for i, p in enumerate(Tr.image_path)}; own = torch.tensor(J.image_path.map(pos).values).cuda()
def top(A, B, mask=None, bs=2000):
    v, i = [], []
    for s in range(0, len(A), bs):
        m = (A[s:s + bs] @ B.T).float()
        if mask is not None: m = m.masked_fill(mask(s, min(s + bs, len(A))), -2)
        a, b = m.max(1); v.append(a); i.append(b)
    return torch.cat(v).cpu().numpy(), torch.cat(i).cpu().numpy()
q = lambda v: {f"p{p}": float(np.percentile(v, p)) for p in (1, 5, 25, 50, 75, 95, 99, 99.9)} | {"max": float(v.max()), "mean": float(v.mean())}
sv, si = top(S, R); so = (S.float() * R[own].float()).sum(1).cpu().numpy(); tv, _ = top(T, R)
g = torch.Generator().manual_seed(0); sub = torch.randperm(len(R), generator=g)[:60000].cuda(); dv, _ = top(R[sub], R, lambda a, b: pid_t[sub[a:b], None] == pid_t[None, :])
src_pid = pid_t[own].cpu().numpy(); nn_pid = pid_t[torch.tensor(si).cuda()].cpu().numpy()
o = {"n_syn": len(S), "n_train": len(R), "n_heldout": len(T), "syn_to_nearest_train": q(sv), "syn_to_own_source": q(so), "heldout_real_to_nearest_train": q(tv),
     "train_to_nearest_train_other_patient": q(dv), "own_source_is_nearest": float((si == own.cpu().numpy()).mean()), "nearest_is_same_patient_as_source": float((nn_pid == src_pid).mean())}
for t in (0.95, 0.97, 0.98, 0.99): o[f"share_above_{t}"] = {"syn": float((sv > t).mean()), "heldout_real": float((tv > t).mean()), "train_other_patient": float((dv > t).mean())}
o["syn_above_heldout_max"] = int((sv > tv.max()).sum()); o["syn_above_heldout_p99.9"] = int((sv > np.percentile(tv, 99.9)).sum())
json.dump(o, open(W + "nn_full.json", "w"), indent=1); k = np.argsort(-sv)[:200]
pd.DataFrame({"sim": sv[k], "syn_image_id": J.image_id.values[k], "train_stem": Tr.stem.values[si[k]], "train_is_own_source": si[k] == own.cpu().numpy()[k]}).to_parquet(W + "nn_full_top.parquet")
os.chmod(W + "nn_full_top.parquet", 0o600)
for a, b in o.items(): print(a, {x: round(y, 4) for x, y in b.items()} if isinstance(b, dict) else b)
print("NN_DONE")
