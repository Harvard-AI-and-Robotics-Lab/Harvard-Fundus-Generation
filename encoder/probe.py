"""probe.py <model> [<model> ...] : linear probe on two public sets not used before.
RFMiD (3,200 CFP, clinician multi-label; official train 1,920 / validation 640 / test 640): one logistic regression per label that has
>= 5 positives in train and >= 3 in test; C chosen per label on validation AUROC; reports test AUROC and AUPR.
OUWFD (700 ultra-widefield images, 7 balanced classes; manifest split 492/68/140): multinomial logistic regression, macro one-vs-rest AUROC.
Features cached in newpub/feat_<model>_<set>.npz. Results appended to newpub/res_<model>.json."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, glob, json, numpy as np, pandas as pd, torch
E = WORK + "external/fm-embedding/eval"; sys.path.insert(0, E); W = WORK + "downstream/newpub/"; os.chdir(E); import common
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
if os.environ.get("FM_ENC_DIR"):
    for f in glob.glob(os.environ["FM_ENC_DIR"] + "/*.pth"): common.MODELS.setdefault(os.path.basename(f)[:-4], (common.EVA, 336, common.FUNDUS_MEAN, common.FUNDUS_STD, ("enc",)))
P = WORK + "data/public/"; R = P + "rfmid/raw/"
rf = {"train": ("Training_Set/Training_Set/", "RFMiD_Training_Labels.csv", "Training"), "val": ("Evaluation_Set/Evaluation_Set/", "RFMiD_Validation_Labels.csv", "Validation"), "test": ("Test_Set/Test_Set/", "RFMiD_Testing_Labels.csv", "Test")}
RF = {}
for s, (d, c, im) in rf.items():
    t = pd.read_csv(R + d + c, encoding="utf-8-sig"); RF[s] = ([f"{R}{d}{im}/{i}.png" for i in t.ID], t.drop(columns=["ID"]))
LAB = list(RF["train"][1].columns)
ou = pd.read_csv(P + "ouwfd/manifest.csv"); OU = {s: ((P + "ouwfd/" + ou.path[ou.split == s]).tolist(), ou.label[ou.split == s].values) for s in ("train", "val", "test")}
for s in RF: assert all(os.path.exists(p) for p in RF[s][0][:5] + OU[s][0][:5])
def feats(m, tf, paths):
    dl = torch.utils.data.DataLoader(common.ImgDS(paths, np.zeros(len(paths), int), tf), batch_size=64, num_workers=32); X = []
    with torch.no_grad():
        for x, _ in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16): X.append(m(x.cuda()).float().cpu().numpy())
    return np.concatenate(X)
CS = np.logspace(-4, 1, 6)
for M in sys.argv[1:]:
    fp = W + f"feat_{M}.npz"
    if not os.path.exists(fp):
        m, size, mean, std = common.build_encoder(M); m = m.cuda().eval(); tf = common.eval_tf(size, mean, std)
        np.savez(fp, **{f"{d}_{s}": feats(m, tf, D[s][0]) for d, D in (("rf", RF), ("ou", OU)) for s in ("train", "val", "test")}); del m; torch.cuda.empty_cache()
    F = np.load(fp); out = {"model": M, "rfmid": {}}
    sc = StandardScaler().fit(F["rf_train"]); Xt, Xv, Xe = (sc.transform(F["rf_" + s]) for s in ("train", "val", "test"))
    for l in LAB:
        yt, yv, ye = (RF[s][1][l].values for s in ("train", "val", "test"))
        if yt.sum() < 5 or ye.sum() < 3 or yv.sum() < 1: continue
        best = None
        for C in CS:
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xt, yt); a = roc_auc_score(yv, clf.decision_function(Xv))
            if best is None or a > best[0]: best = (a, clf)
        s = best[1].decision_function(Xe); out["rfmid"][l] = dict(auroc=float(roc_auc_score(ye, s)), aupr=float(average_precision_score(ye, s)), n_train=int(yt.sum()), n_test=int(ye.sum()), prev=float(ye.mean()))
    out["rfmid_macro_auroc"] = float(np.mean([v["auroc"] for k, v in out["rfmid"].items() if k != "Disease_Risk"])); out["rfmid_macro_aupr"] = float(np.mean([v["aupr"] for k, v in out["rfmid"].items() if k != "Disease_Risk"]))
    sc = StandardScaler().fit(F["ou_train"]); Xt, Xv, Xe = (sc.transform(F["ou_" + s]) for s in ("train", "val", "test")); best = None
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xt, OU["train"][1]); a = roc_auc_score(OU["val"][1], clf.predict_proba(Xv), multi_class="ovr")
        if best is None or a > best[0]: best = (a, clf)
    Pr = best[1].predict_proba(Xe); ye = OU["test"][1]
    out["ouwfd"] = dict(auroc=float(roc_auc_score(ye, Pr, multi_class="ovr")), acc=float((Pr.argmax(1) == ye).mean()), per_class=[float(roc_auc_score(ye == k, Pr[:, k])) for k in range(7)])
    json.dump(out, open(W + f"res_{M}.json", "w"), indent=1)
    print(f"{M:44s} RFMiD macro AUROC {out['rfmid_macro_auroc']:.3f} AUPR {out['rfmid_macro_aupr']:.3f} ({len(out['rfmid'])-1} labels) | OUWFD AUROC {out['ouwfd']['auroc']:.3f} acc {out['ouwfd']['acc']:.3f}", flush=True)
