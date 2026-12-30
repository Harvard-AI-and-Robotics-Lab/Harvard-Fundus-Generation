"""score.py : finding classifier on frozen real-data CLIP features (one logistic regression per finding, trained on 45,000 real
images, C chosen on 5,000 real validation images), checked on 10,000 real test images, then applied to the 300,000 r64 synthetic images.
Per finding: threshold t = Youden point on the real test sample; t_hi = real specificity 0.95.
Reports how often a finding that the prompt states (state 4) is seen in the synthetic image, next to the real sensitivity at the same
threshold. Writes syn_scores.parquet (probabilities + per-image consistency) and score.json."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import json, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, roc_curve
W = WORK + "downstream/clip_fc/"; ld = lambda k: np.load(W + f"filt2/feat_{k}.npy").astype("float32")
mt, mv, me = (pd.read_parquet(W + f"filt2/man_{k}.parquet") for k in ("real45k", "val", "test")); F = list(mt.columns[4:]); assert len(F) == 22
J = pd.read_parquet(W + "syn300k.parquet"); Ys = (J[["s_" + f for f in F]].values == 4).astype(int)
Xt, Xv, Xe, Xs = ld("real45k"), ld("val"), ld("test"), ld("syn"); assert len(Xs) == len(J) and len(Xt) == len(mt)
mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; g = lambda X: torch.tensor((X - mu) / sd).cuda()
Xt, Xv, Xe, Xs = g(Xt), g(Xv), g(Xe), g(Xs); Yt, Yv, Ye = (d[F].values.astype("float32") for d in (mt, mv, me))
def fit(wd):  # all 22 heads at once, class-balanced BCE, full-batch L-BFGS
    torch.manual_seed(0); w = torch.zeros(Xt.shape[1], 22, device="cuda", requires_grad=True); b = torch.zeros(22, device="cuda", requires_grad=True)
    y = torch.tensor(Yt).cuda(); prev = y.mean(0).clamp(1e-4, 1 - 1e-4); pw = (1 - prev) / prev
    opt = torch.optim.LBFGS([w, b], max_iter=300, history_size=20, line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, y, pos_weight=pw, reduction="none").mean(0).sum() + wd * (w ** 2).sum(); l.backward(); return l
    opt.step(cl); return w.detach(), b.detach()
pr = lambda wb, X: torch.sigmoid(X @ wb[0] + wb[1]).cpu().numpy()
auc = lambda Y, P: np.array([roc_auc_score(Y[:, i], P[:, i]) if 0 < Y[:, i].sum() < len(Y) else np.nan for i in range(22)])
best = None
for wd in (1e-4, 1e-3, 1e-2, 1e-1):
    wb = fit(wd); a = np.nanmean(auc(Yv, pr(wb, Xv))); print("wd", wd, "val macro", round(a, 4), flush=True)
    if best is None or a > best[0]: best = (a, wd, wb)
_, wd, wb = best; Pe, Ps = pr(wb, Xe), pr(wb, Xs); ae, as_ = auc(Ye, Pe), auc(Ys, Ps); R = {"wd": wd, "val_macro": float(best[0]), "real_test_macro": float(np.nanmean(ae)), "syn_macro": float(np.nanmean(as_)), "findings": {}}
T = np.zeros(22); TH = np.zeros(22)
for i, f in enumerate(F):
    fpr, tpr, th = roc_curve(Ye[:, i], Pe[:, i]); T[i] = th[np.argmax(tpr - fpr)]; TH[i] = np.quantile(Pe[Ye[:, i] == 0, i], 0.95)
    R["findings"][f] = dict(real_auc=float(ae[i]), syn_auc=float(as_[i]), n_real_pos=int(Ye[:, i].sum()), n_syn_pos=int(Ys[:, i].sum()),
        real_sens=float((Pe[Ye[:, i] == 1, i] >= T[i]).mean()), syn_hit=float((Ps[Ys[:, i] == 1, i] >= T[i]).mean()),
        real_fpr=float((Pe[Ye[:, i] == 0, i] >= T[i]).mean()), syn_fpr=float((Ps[Ys[:, i] == 0, i] >= T[i]).mean()),
        real_sens_hi=float((Pe[Ye[:, i] == 1, i] >= TH[i]).mean()), syn_hit_hi=float((Ps[Ys[:, i] == 1, i] >= TH[i]).mean()), syn_fpr_hi=float((Ps[Ys[:, i] == 0, i] >= TH[i]).mean()))
def cons(Y, P):  # per image: number of stated findings, share of them seen (Youden threshold), number of unstated findings seen at the 0.95-specificity threshold
    n = Y.sum(1); hit = ((P >= T) & (Y == 1)).sum(1); extra = ((P >= TH) & (Y == 0)).sum(1); return n, hit, extra
ns, hs, es = cons(Ys, Ps); ne, he, ee = cons(Ye.astype(int), Pe)
rule = lambda n, h, e: (h == n) & (e <= 1)   # every stated finding seen, at most one unstated finding seen
R["pass_real_test"] = float(rule(ne, he, ee).mean()); R["pass_syn"] = float(rule(ns, hs, es).mean())
for nm, (n, h, e) in {"real": (ne, he, ee), "syn": (ns, hs, es)}.items():
    R["by_n_" + nm] = {str(k): dict(n=int((n == k).sum()), all_seen=float((h == n)[n == k].mean()), passed=float(rule(n, h, e)[n == k].mean())) for k in range(0, 5) if (n == k).sum()}
    R["extra_mean_" + nm] = float(e.mean())
S = pd.DataFrame(Ps.astype("float32"), columns=["p_" + f for f in F]); S.insert(0, "image_id", J.image_id.values); S["n_stated"], S["n_seen"], S["n_extra"] = ns, hs, es; S["passed"] = rule(ns, hs, es)
S.to_parquet(W + "filt2/syn_scores.parquet"); json.dump(R, open(W + "filt2/score.json", "w"), indent=1)
print(f"macro AUROC real test {R['real_test_macro']:.3f} | synthetic (stated vs not) {R['syn_macro']:.3f} | pass rate real {R['pass_real_test']:.3f} synthetic {R['pass_syn']:.3f} ({int(S.passed.sum())} images)")
print(f"{'finding':24s} realAUC synAUC | sens(real) hit(syn) | fpr(real) fpr(syn) | n_syn")
for f, r in R["findings"].items(): print(f"{f:24s} {r['real_auc']:.3f}  {r['syn_auc']:.3f}  | {r['real_sens']:.3f}     {r['syn_hit']:.3f}    | {r['real_fpr']:.3f}    {r['syn_fpr']:.3f}   | {r['n_syn_pos']}")
for k in ("by_n_real", "by_n_syn"): print(k, json.dumps(R[k]))
