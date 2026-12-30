"""build_csv1.py : CLIP training table for the arm 'real 1% + 300k findcond synthetic' = C1_real_val2k.csv (5,763 real training images of
628 patients + the 2,000 real validation rows used by the real-1% control) + the syn300k rows whose image exists (text of the source row
from the synthetic metatable, image = clip_fc/both_r64_256/<name>.jpg). Writes B1fc_real_plus_syn.csv."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import pandas as pd, os
O = WORK + "downstream/clip_fc/"
C = pd.read_csv(WORK + "data/mix_scarce/C1_real_val2k.csv", low_memory=False, dtype=str, keep_default_na=False)
S = pd.read_csv(WORK + "data/metatables/harvard_eye_syn_metatable.csv", low_memory=False, dtype=str, keep_default_na=False)
J = pd.read_parquet(O + "syn300k.parquet", columns=["image_id"]); S = S[S.image_id.isin(set(J.image_id))].assign(source="syn"); assert len(S) == len(J) and (S.split == "train").all()
real = C[C.split == "train"]; print("synthetic rows whose source image is a real-1% training image:", int(S.image_id.isin(set(real.image_id)).sum()),
      "| whose patient is in the real 1%:", int(S.mrn_new.isin(set(real.mrn_new)).sum()), "| in the validation rows:", int(S.image_id.isin(set(C[C.split == "val"].image_id)).sum()))
S["image_abspath"] = O + "both_r64_256/" + S.image_id.str.replace("/", "_").str.replace(".jpg", "", regex=False) + ".jpg"
ok = S.image_abspath.map(os.path.exists); print("synthetic images present", int(ok.sum()), "of", len(S)); S = S[ok]
B = pd.concat([C, S[C.columns]]); B.to_csv(O + "B1fc_real_plus_syn.csv", index=False); os.chmod(O + "B1fc_real_plus_syn.csv", 0o600)
print("rows", len(B), B.groupby(["split", "source"]).size().to_dict())
