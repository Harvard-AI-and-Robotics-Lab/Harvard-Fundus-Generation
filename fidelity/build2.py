"""build2.py : clean re-draw of the real photographs for the finding-fidelity classifiers. Same sizes as filt/ (45,000 / 5,000 / 10,000) but
(1) only photographs that pass the eligibility rules of the development set (colour fundus classifier p >= 0.99, colour/metadata cleaning,
known field angle), and (2) strictly by the generator's patient split: train from the 610,076 development photographs, val from validation
patients, test from test patients. Labels = the 22 note-derived findings of aug_a2/labels_real.parquet (photographs with a note)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import pandas as pd, numpy as np
W = WORK + "downstream/clip_fc/"; G = WORK + "data/manifests/"; RI = WORK + "data/real_images/"
old = pd.read_parquet(W + "filt/man_test.parquet"); F = list(old.columns[4:]); assert len(F) == 22
R = pd.read_parquet(WORK + "downstream/aug_a2/labels_real.parquet"); R = R[R.has_note]; R["stem"] = R.image_path.str.extract(r"_(\d+)\.\w+$")[0].astype("int64")
im = pd.read_csv(G + "split/image_split.csv"); cs = set(pd.read_csv(G + "fundus_clean_v2.csv", usecols=["image_path"]).image_path.str.extract(r"_(\d+)\.\w+$")[0].astype("int64"))
ex = set(int(x) for x in open(G + "excluded_v2b.txt") if x.strip().isdigit()); T = set(pd.read_parquet(WORK + "data/fc_full/train.parquet", columns=["image_path"]).image_path)
ok = {s: set(im.stem[(im.split == s) & im.stem.isin(cs) & ~im.stem.isin(ex)]) for s in ("val", "test")}
pool = {"real45k": R[(R.gen_split == "train") & R.image_path.isin(T)], "val": R[(R.gen_split == "val") & R.stem.isin(ok["val"])], "test": R[(R.gen_split == "test") & R.stem.isin(ok["test"])]}
for (k, n, seed) in (("real45k", 45000, 3), ("val", 5000, 2), ("test", 10000, 1)):
    p = pool[k].drop_duplicates("image_id"); d = p.sample(n, random_state=seed).sort_index(); d["path"] = RI + d.image_path.str.replace("Clip_Fundus/images/", "", regex=False); d["syn"] = 0
    d[["path", "syn", "mrn_new", "HRM_Manufacturer"] + F].reset_index(drop=True).to_parquet(W + f"filt2/man_{k}.parquet")
    print(k, "eligible pool", len(p), p.mrn_new.nunique(), "patients | sampled", len(d), d.mrn_new.nunique(), "patients | positives min/median", int(d[F].sum().min()), int(d[F].sum().median()), flush=True)
a, b, c = (set(pd.read_parquet(W + f"filt2/man_{k}.parquet").mrn_new) for k in ("real45k", "val", "test")); assert not (a & b or a & c or b & c); print("patient-disjoint OK")
