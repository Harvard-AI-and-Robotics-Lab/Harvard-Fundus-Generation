"""nn_feats.py <syn|train> [shard nshards] : frozen features of the ORIGINAL EVA02-CLIP image encoder (no fundus pretraining) for all 300,000
synthetic HFG photographs or all 610,076 real training photographs of the generator. Same encoder and preprocessing as the linear-probe evaluation.
Writes addexp/feat_<set>[_shard].npy (float16), row order = syn300k.parquet / data/fc_full/train.parquet."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import numpy as np, pandas as pd, torch
G = WORK; W = G + "downstream/addexp/"; E = G + "external/fm-embedding/eval"; sys.path.insert(0, E); os.chdir(E); import common
k = sys.argv[1]; sh, ns = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 2 else (0, 1)
if k == "syn": J = pd.read_parquet(G + "downstream/clip_fc/syn300k.parquet", columns=["image_id"]); ps = (G + "downstream/clip_fc/both_r64_256/" + J.image_id.str.replace("/", "_").str.replace(".jpg", "", regex=False) + ".jpg").tolist()
else: ps = (G + "data/train_512/" + pd.read_parquet(G + "data/fc_full/train.parquet", columns=["stem"]).stem.astype(str) + ".webp").tolist()
ps = ps[sh * len(ps) // ns:(sh + 1) * len(ps) // ns]; o = W + f"feat_{k}" + (f"_{sh}" if ns > 1 else "") + ".npy"
if os.path.exists(o): print("exists", o); sys.exit()
print(k, sh, len(ps), "exist(first 200)", np.mean([os.path.exists(p) for p in ps[:200]]), flush=True)
m, size, mean, std = common.build_encoder("eva02-clip-orig"); m = m.cuda().eval(); tf = common.eval_tf(size, mean, std)
dl = torch.utils.data.DataLoader(common.ImgDS(ps, np.zeros(len(ps), int), tf), batch_size=256, num_workers=16); X = []
with torch.no_grad():
    for i, (x, _) in enumerate(dl):
        with torch.autocast("cuda", dtype=torch.bfloat16): X.append(m(x.cuda(non_blocking=True)).float().cpu().numpy().astype("float16"))
        if i % 100 == 0: print(k, sh, i * 256, len(ps), flush=True)
np.save(o + ".tmp.npy", np.concatenate(X)); os.rename(o + ".tmp.npy", o); os.chmod(o, 0o600); print("FEATS_DONE", k, sh, flush=True)
