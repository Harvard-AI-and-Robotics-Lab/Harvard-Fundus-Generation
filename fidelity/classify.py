"""classify.py : apply the manuscript's finding classifier (downstream/clip_fc/filt2/score2.py: 22 logistic heads on frozen Real 59K encoder
features, trained on 45,000 real photographs, weight decay from filt2/score.json, Youden threshold T and 0.95-specificity threshold TH from the
10,000 real test photographs) to the 9,318 test records: the real photograph and the image each generator made from the record.
Writes feat_<set>.npy and probs_test9318.parquet (p_<set>_<finding>), plus thresholds.json."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, glob, re, json, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, roc_curve
H = WORK + "eval/ext_baselines/"; W = WORK + "downstream/clip_fc/"
T9 = pd.read_parquet(H + "hfg_test/test9318.parquet"); stem = T9.image_path.map(lambda p: p.split("/")[-1][:-4])
P = sorted(glob.glob(H + "gen_retinalogos/shard*/*/images/*.png")); off = np.cumsum([0] + [sum(1 for _ in open(H + f"shards/cap_{s}")) for s in range(7)])
RL = {int(off[int(re.search(r"shard(\d)", p).group(1))] + int(p.split("/")[-1].split("_")[0])): p for p in P}
SETS = {"real": (WORK + "data/real_images/" + T9.image_path.str.replace("Clip_Fundus/images/", "", regex=False)).tolist(),
        "hfg": (H + "gen_hfg_test/" + stem + ".jpg").tolist(), "sd35": (WORK + "eval/gen_eval_base/gen_base_cfg3/" + stem + ".png").tolist(), "retinalogos": [RL[i] for i in range(len(T9))]}
for k, ps in SETS.items(): assert all(os.path.exists(p) for p in ps), k
os.environ["FM_ENC_DIR"] = WORK + "downstream/eval_realgen/enc"; E = WORK + "external/fm-embedding/eval"; sys.path.insert(0, E); os.chdir(E); import common
M = "harvard-eye-clip-real10-ep130"; common.MODELS.setdefault(M, (common.EVA, 336, common.FUNDUS_MEAN, common.FUNDUS_STD, ("enc",))); enc = None; X = {}
for k, ps in SETS.items():
    fp = H + f"hfg_test/feat_{k}.npy"
    if not os.path.exists(fp):
        if enc is None: enc, size, mean, std = common.build_encoder(M); enc = enc.cuda().eval(); tf = common.eval_tf(size, mean, std)
        dl = torch.utils.data.DataLoader(common.ImgDS(ps, np.zeros(len(ps), int), tf), batch_size=256, num_workers=20); o = []
        with torch.no_grad():
            for x, _ in dl:
                with torch.autocast("cuda", dtype=torch.bfloat16): o.append(enc(x.cuda()).float().cpu().numpy().astype("float16"))
        np.save(fp, np.concatenate(o)); os.chmod(fp, 0o600); print("features", k, flush=True)
    X[k] = np.load(fp).astype("float32")
del enc; torch.cuda.empty_cache()
ld = lambda k: np.load(W + f"filt2/feat_{k}.npy").astype("float32"); mt, me = (pd.read_parquet(W + f"filt2/man_{k}.parquet") for k in ("real45k", "test")); F = list(mt.columns[4:]); assert len(F) == 22
Xt, Xe = ld("real45k"), ld("test"); mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; g = lambda A: torch.tensor((A - mu) / sd).cuda(); Xt, Xe = g(Xt), g(Xe); Yt, Ye = mt[F].values.astype("float32"), me[F].values.astype("float32")
S = json.load(open(W + "filt2/score.json")); wd = S["wd"]
torch.manual_seed(0); w = torch.zeros(Xt.shape[1], 22, device="cuda", requires_grad=True); b = torch.zeros(22, device="cuda", requires_grad=True)
y = torch.tensor(Yt).cuda(); prev = y.mean(0).clamp(1e-4, 1 - 1e-4); pw = (1 - prev) / prev; opt = torch.optim.LBFGS([w, b], max_iter=300, history_size=20, line_search_fn="strong_wolfe")
def cl():
    opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, y, pos_weight=pw, reduction="none").mean(0).sum() + wd * (w ** 2).sum(); l.backward(); return l
opt.step(cl); pr = lambda A: torch.sigmoid(A @ w.detach() + b.detach()).cpu().numpy(); Pe = pr(Xe)
ae = np.array([roc_auc_score(Ye[:, i], Pe[:, i]) for i in range(22)]); print("refit real-test macro AUROC", round(float(ae.mean()), 4), "stored", round(S["real_test_macro"], 4))
T = np.zeros(22); TH = np.zeros(22)
for i in range(22): fpr, tpr, th = roc_curve(Ye[:, i], Pe[:, i]); T[i] = th[np.argmax(tpr - fpr)]; TH[i] = np.quantile(Pe[Ye[:, i] == 0, i], 0.95)
Y = (T9[["s_" + f for f in F]].values == 4).astype(int); D = pd.DataFrame({"row": T9.row, "image_path": T9.image_path, "device": T9.device}); R = {}
for k in SETS:
    Pk = pr(g(X[k]))
    for i, f in enumerate(F): D[f"p_{k}_{f}"] = Pk[:, i].astype("float32")
    a = [roc_auc_score(Y[:, i], Pk[:, i]) if 20 <= Y[:, i].sum() else np.nan for i in range(22)]; R[k] = dict(zip(F, map(float, a)))
    print(f"{k:12s} mean AUROC (requested vs not; findings with >=20 positives) {np.nanmean(a):.3f} | " + " ".join(f"{f[:10]}={v:.2f}" for f, v in zip(F, a) if f in ("laser_photocoag", "retinal_detachment", "vascular_attenuation", "drusen", "hemorrhage")), flush=True)
os.chdir(H + "hfg_test"); D.to_parquet("probs_test9318.parquet"); os.chmod("probs_test9318.parquet", 0o600)
json.dump(dict(findings=F, T=T.tolist(), TH=TH.tolist(), auc_by_set=R, n_pos=dict(zip(F, map(int, Y.sum(0))))), open("thresholds.json", "w"), indent=1)
