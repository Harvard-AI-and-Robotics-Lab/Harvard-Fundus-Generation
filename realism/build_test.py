"""build_test.py : HFG inputs for the 9,318 held-out test photographs (eval/gen_eval_base/captions_dev_v2b.csv), built the same way as the
generator's training table (code/findcond/prep_full.py): prompt = present vocabulary findings + other extracted findings (or "no listed
abnormal findings") + "; " + metadata, plus the 22 finding states from labels/find_extract/image_labels_llm.parquet.
Metadata (camera, field angle, eye, age, sex) is parsed from the test caption and written in the training format of regen/build_caps.py."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import sys, re, numpy as np, pandas as pd
sys.path.insert(0, REPO + "generator"); from common import F, NAME
G = WORK; C = pd.read_csv(G + "eval/gen_eval_base/captions_dev_v2b.csv"); assert len(C) == 9318 and C.image_path.is_unique
N = pd.read_parquet(G + "labels/find_extract/image_labels_llm.parquet").drop_duplicates("image_path").set_index("image_path"); x = N.reindex(C.image_path.values)
assert x.has_note.fillna(False).all(); st = np.nan_to_num(x[F].values.astype(float), nan=0).astype(np.int64); oth = x.other_present.fillna("").astype(str).values
h = C.caption.str.split(". ", n=1, regex=False).str[0]
dev = np.select([h.str.contains("Optos"), h.str.contains("Clarus"), h.str.contains("Topcon"), h.str.contains("Zeiss"), h.str.contains("Canon")], ["optos", "clarus", "topcon", "zeiss", "canon"], "other")
DEV = {"optos": "Optos ultra-widefield", "clarus": "Clarus widefield", "topcon": "Topcon", "zeiss": "Zeiss", "canon": "Canon", "other": ""}
ang = h.str.extract(r"(\d+)-degree", expand=False); eye = h.str.extract(r"(right eye|left eye)", expand=False)
d = C.caption.str.extract(r"(\d{1,3})[- ]year[- ]old(?:\s+(male|female))?"); age = d[0].astype(float); age = age.where((age >= 1) & (age <= 105)); sex = d[1]
def meta(i):
    s = " ".join(v for v in [DEV[dev[i]], ("" if pd.isna(ang[i]) else ang[i] + "-degree ") + "fundus photograph"] if v) + ("" if pd.isna(eye[i]) else ", " + eye[i])
    demo = ([f"{int(age[i])}-year-old"] if not pd.isna(age[i]) else []) + ([sex[i]] if not pd.isna(sex[i]) else [])
    return s + ("; " + " ".join(demo) if demo else "")
def fx(r, o):
    t = [NAME[f] for f, v in zip(F, r) if v == 4] + [s.strip() for s in o.split("|") if s.strip()]
    return ", ".join(dict.fromkeys(t)) if t else "no listed abnormal findings"
T = pd.DataFrame({"row": np.arange(len(C)), "image_path": C.image_path, "device": dev}); T["meta"] = [meta(i) for i in range(len(C))]
T["text"] = [fx(r, o) for r, o in zip(st, oth)] + pd.Series("; ", index=T.index) + T.meta
for j, f in enumerate(F): T["s_" + f] = st[:, j]
import os; T.to_parquet("test9318.parquet"); os.chmod("test9318.parquet", 0o600)
print("rows", len(T), "devices", T.device.value_counts().to_dict(), "age", int(age.notna().sum()), "sex", int(sex.notna().sum()), "eye", int(eye.notna().sum()), "angle", int(ang.notna().sum()))
print("no-finding prompts %", round(100 * float(T.text.str.startswith("no listed").mean()), 1), "| rows with >=1 present vocabulary finding %", round(100 * float((st == 4).any(1).mean()), 1))
from transformers import AutoTokenizer
from common import BASE
n = np.array([len(AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer_3")(s).input_ids) for s in T.text.unique()]); print("T5 tokens max", int(n.max()), "training max_len", open(G + "data/fc_full/t5_len.txt").read())
