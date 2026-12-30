"""feats2.py <set> [shard nshards] : frozen features of the Real 59K encoder (harvard-eye-clip-real10-ep130: EVA02-CLIP ViT-L/14 336 px adapted on
59,059 development photographs of 6,132 training patients; it never saw a validation or test patient's photograph as training data) for
filt2/man_<set>.parquet or (set = syn) the 300,000 HFG photographs. Writes filt2/feat_<set>[_shard].npy (float16)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, numpy as np, pandas as pd, torch
os.environ["FM_ENC_DIR"] = WORK + "downstream/eval_realgen/enc"
E = WORK + "external/fm-embedding/eval"; sys.path.insert(0, E); W = WORK + "downstream/clip_fc/"; os.chdir(E); import common
M = "harvard-eye-clip-real10-ep130"; common.MODELS.setdefault(M, (common.EVA, 336, common.FUNDUS_MEAN, common.FUNDUS_STD, ("enc",)))
k = sys.argv[1]; sh, ns = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 2 else (0, 1)
if k == "syn": J = pd.read_parquet(W + "syn300k.parquet", columns=["image_id"]); ps = (W + "both_r64_256/" + J.image_id.str.replace("/", "_").str.replace(".jpg", "", regex=False) + ".jpg").tolist()
else: ps = pd.read_parquet(W + f"filt2/man_{k}.parquet").path.tolist()
ps = ps[sh * len(ps) // ns:(sh + 1) * len(ps) // ns]; o = W + f"filt2/feat_{k}" + (f"_{sh}" if ns > 1 else "") + ".npy"
m, size, mean, std = common.build_encoder(M); m = m.cuda().eval(); tf = common.eval_tf(size, mean, std)
dl = torch.utils.data.DataLoader(common.ImgDS(ps, np.zeros(len(ps), int), tf), batch_size=256, num_workers=20); X = []
with torch.no_grad():
    for i, (x, _) in enumerate(dl):
        with torch.autocast("cuda", dtype=torch.bfloat16): X.append(m(x.cuda(non_blocking=True)).float().cpu().numpy().astype("float16"))
        if i % 50 == 0: print(k, sh, i * 256, len(ps), flush=True)
np.save(o + ".tmp.npy", np.concatenate(X)); os.rename(o + ".tmp.npy", o); os.chmod(o, 0o600); print("done", k, sh, flush=True)
