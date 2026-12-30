"""build_list.py : rows for the low-real CLIP arm with the findcond generator (both_r64_256).
Real part = C10_real.csv (10% of training patients, 140k real images + the real validation rows), unchanged.
Synthetic part = 300,000 rows drawn at random (seed 0, natural distribution) from the rows that are (a) in the generator's training table,
(b) in the CLIP training split of the synthetic metatable, and (c) not among the real images of C10. Each keeps its note / demographic /
device text; only the image is replaced by a newly generated one (clip_fc/both_r64_256/<name>.jpg).
Writes syn300k.parquet (what to generate) and, once images exist, B10fc_real_plus_syn.csv is written by build_csv.py."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import pandas as pd, numpy as np, os
O = WORK + "downstream/clip_fc/"
C = pd.read_csv(WORK + "data/mix_scarce/C10_real.csv", low_memory=False, dtype=str, keep_default_na=False)
S = pd.read_csv(WORK + "data/metatables/harvard_eye_syn_metatable.csv", low_memory=False, dtype=str, keep_default_na=False)
T = pd.read_parquet(WORK + "data/fc_full/train.parquet")
print("C10 rows", len(C), C.split.value_counts().to_dict(), "| syn metatable", len(S), S.split.value_counts().to_dict(), "| generator table", len(T))
real_ids = set(C[C.split == "train"].image_id); real_pat = set(C[C.split == "train"].mrn_new)
P = S[(S.split == "train") & ~S.image_id.isin(real_ids) & S.image_path.isin(set(T.image_path))]
print("eligible", len(P), "of which patients already in the real 10%:", round(float(P.mrn_new.isin(real_pat).mean()), 4))
P = P.sample(300000, random_state=0); J = T.merge(P[["image_id", "image_path", "mrn_new"]], on="image_path").reset_index(drop=True); assert len(J) == 300000 and J.image_id.is_unique
J["row"] = J.index; J.to_parquet(O + "syn300k.parquet"); os.chmod(O + "syn300k.parquet", 0o600)
F = [c[2:] for c in T.columns if c.startswith("s_")]
print("devices", J.device.value_counts().to_dict()); print("rows with a present finding %:", {f: round(100 * float((J["s_" + f] == 4).mean()), 1) for f in F})
