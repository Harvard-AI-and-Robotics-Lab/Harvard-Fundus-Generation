"""boot.py : test-time resampling for the linear-probe comparison (no retraining of any encoder).
For each encoder and dataset the probe is fitted exactly as before (9 public sets: eval/linprobe.py; RFMiD and OUWFD: newpub/probe.py), the test
predictions are kept, and the test set is resampled with replacement 1,000 times (the same resamples for every encoder, seed 0).
Reports AUROC with a 95% percentile interval, and paired differences between encoders (same resamples) with interval and share of resamples > 0.
Writes boot.json; predictions cached in pred/."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, json, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
H = WORK + "downstream/"; os.makedirs(H + "boot/pred", exist_ok=True); B = 1000
M = {"orig": ("eva02-clip-orig", WORK + "downstream/orig_feats/"), "real1": ("harvard-eye-clip-real1-ep1300", H + "clip_fc/results/feats/"),
     "real1+syn": ("harvard-eye-clip-real1-fcsyn-ep25", H + "clip_fc/results/feats/"), "syn-only": ("harvard-eye-clip-fcsyn-only-ep25", H + "clip_fc/results/feats/"),
     "real10": ("harvard-eye-clip-real10-ep130", H + "eval_realgen/results/feats/"), "real10+syn": ("harvard-eye-clip-real10-fcsyn-ep21", H + "clip_fc/results/feats/")}
DS = "APTOS2019,DDR,IDRID,MESSIDOR2,Glaucoma_fundus,PAPILA,LAG,JSIEC,Retina".split(",")
def macro(y, P):  # macro one-vs-rest AUROC over classes present (binary: positive class), as eval/metrics.py
    cs = np.unique(y)
    if P.shape[1] == 2 and len(cs) == 2: return roc_auc_score(y, P[:, 1])
    a = [roc_auc_score(y == c, P[:, c]) for c in cs if 0 < (y == c).sum() < len(y)]; return float(np.mean(a)) if a else np.nan
def pub(k, ds):
    f = H + f"boot/pred/{k}__{ds}.npz"
    if os.path.exists(f): return
    d = np.load(M[k][1] + M[k][0] + f"/{ds}.npz"); sc = StandardScaler().fit(d["X_train"]); Xt, Xv, Xe = (sc.transform(d["X_" + s]) for s in ("train", "val", "test")); best = None; K = int(max(d["y_train"].max(), d["y_val"].max(), d["y_test"].max())) + 1
    def full(clf, X): P = np.zeros((len(X), K)); P[:, clf.classes_] = clf.predict_proba(X); return P
    for C in np.logspace(-4, 1, 11):
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xt, d["y_train"]); a = macro(d["y_val"], full(clf, Xv))
        if best is None or a > best[0]: best = (a, clf)
    np.savez(f, y=d["y_test"], P=full(best[1], Xe)); print(k, ds, "test AUROC %.4f" % macro(d["y_test"], full(best[1], Xe)), flush=True)
P0 = WORK + "data/public/"; R0 = P0 + "rfmid/raw/"
RF = {s: pd.read_csv(R0 + d, encoding="utf-8-sig").drop(columns=["ID"]) for s, d in (("train", "Training_Set/Training_Set/RFMiD_Training_Labels.csv"), ("val", "Evaluation_Set/Evaluation_Set/RFMiD_Validation_Labels.csv"), ("test", "Test_Set/Test_Set/RFMiD_Testing_Labels.csv"))}
ou = pd.read_csv(P0 + "ouwfd/manifest.csv"); OU = {s: ou.label[ou.split == s].values for s in ("train", "val", "test")}; CS = np.logspace(-4, 1, 6)
def new(k):
    f = H + f"boot/pred/{k}__newpub.npz"
    if os.path.exists(f): return
    F = np.load(H + f"newpub/feat_{M[k][0]}.npz"); sc = StandardScaler().fit(F["rf_train"]); Xt, Xv, Xe = (sc.transform(F["rf_" + s]) for s in ("train", "val", "test")); S, Y = [], []
    for l in RF["train"].columns:
        yt, yv, ye = (RF[s][l].values for s in ("train", "val", "test"))
        if yt.sum() < 5 or ye.sum() < 3 or yv.sum() < 1 or l == "Disease_Risk": continue
        best = None
        for C in CS:
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xt, yt); a = roc_auc_score(yv, clf.decision_function(Xv))
            if best is None or a > best[0]: best = (a, clf)
        S.append(best[1].decision_function(Xe)); Y.append(ye)
    sc = StandardScaler().fit(F["ou_train"]); Xt, Xv, Xe = (sc.transform(F["ou_" + s]) for s in ("train", "val", "test")); best = None
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xt, OU["train"]); a = roc_auc_score(OU["val"], clf.predict_proba(Xv), multi_class="ovr")
        if best is None or a > best[0]: best = (a, clf)
    np.savez(f, rs=np.array(S).T, ry=np.array(Y).T, op=best[1].predict_proba(Xe), oy=OU["test"]); print(k, "newpub done", flush=True)
Parallel(n_jobs=24)([delayed(pub)(k, ds) for k in M for ds in DS] + [delayed(new)(k) for k in M])
r = np.random.RandomState(0); T = {}   # T[task][model] = array of B resampled AUROCs ; point estimates in PT
PT = {}
def rf_macro(y, s): return float(np.mean([roc_auc_score(y[:, j], s[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]))
for ds in DS + ["RFMiD", "OUWFD"]:
    L = {}
    for k in M:
        if ds in DS: z = np.load(H + f"boot/pred/{k}__{ds}.npz"); L[k] = (z["y"], z["P"], macro)
        elif ds == "RFMiD": z = np.load(H + f"boot/pred/{k}__newpub.npz"); L[k] = (z["ry"], z["rs"], rf_macro)
        else: z = np.load(H + f"boot/pred/{k}__newpub.npz"); L[k] = (z["oy"], z["op"], macro)
    n = len(L["orig"][0]); I = [r.randint(0, n, n) for _ in range(B)]
    def one(k): y, p, fn = L[k]; return k, fn(y, p), np.array([fn(y[i], p[i]) for i in I])
    for k, pt, v in Parallel(n_jobs=6)(delayed(one)(k) for k in M): T.setdefault(ds, {})[k] = v; PT.setdefault(ds, {})[k] = pt
    print("boot", ds, flush=True)
T["mean9"] = {k: np.mean([T[d][k] for d in DS], 0) for k in M}; PT["mean9"] = {k: float(np.mean([PT[d][k] for d in DS])) for k in M}
A11 = DS + ["RFMiD", "OUWFD"]; T["mean11"] = {k: np.mean([T[d][k] for d in A11], 0) for k in M}; PT["mean11"] = {k: float(np.mean([PT[d][k] for d in A11])) for k in M}
ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]; out = {}
for t in ["mean11", "mean9", "RFMiD", "OUWFD"] + DS:
    out[t] = {"auroc": {k: dict(point=PT[t][k], ci=ci(T[t][k])) for k in M}, "diff": {}}
    for a, b in (("real10+syn", "real10"), ("real10+syn", "syn-only"), ("real10+syn", "orig"), ("real10", "orig"), ("syn-only", "real1"), ("real1+syn", "syn-only"), ("real1", "orig")):
        d = T[t][a] - T[t][b]; out[t]["diff"][f"{a} - {b}"] = dict(point=PT[t][a] - PT[t][b], ci=ci(d), share_pos=float(np.nanmean(d > 0)))
json.dump(out, open(H + "boot/boot_r10.json", "w"), indent=1)
for t in ["mean11", "mean9", "RFMiD", "OUWFD"] + DS:
    print("==", t); print("  " + " | ".join(f"{k} {v['point']*100:.1f} [{v['ci'][0]*100:.1f}, {v['ci'][1]*100:.1f}]" for k, v in out[t]["auroc"].items()))
    for k, v in out[t]["diff"].items(): print(f"    {k:22s} {v['point']*100:+.2f} [{v['ci'][0]*100:+.2f}, {v['ci'][1]*100:+.2f}]  P(>0) {v['share_pos']:.3f}")
print("BOOT_DONE")
