"""Step 1: image-level finding labels from the LLM extraction (status per finding), for every real image row.
An image takes the note of its own eye (HRM_eye); for OU images a finding is present if it is present in either eye. Prints aggregates only."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import json, os, numpy as np, pandas as pd
W = WORK + "labels/find_extract/"; A = WORK + "downstream/aug_a2/"
R = ["disc", "macula", "vessels", "periph"]; MISS = {"", "nan", "none", "null", "na", "n/a"}
L = pd.read_parquet(W + "findings_all_labels.parquet").set_index("id"); KEYS = [c for c in L.columns if c != "other_present"]
key2id = {}
for l in open(W + "all_notes.jsonl"):
    r = json.loads(l); key2id[(r["disc"], r["macula"], r["vessels"], r["periph"])] = r["id"]
CODE = {"": 0, "absent": 1, "historical": 2, "uncertain": 3, "present": 4}
S = np.zeros((len(key2id), len(KEYS)), np.int8); valid = np.zeros(len(key2id), bool); other = [""] * len(key2id)
for i, row in zip(L.index, L.itertuples(index=False)):
    S[i] = [CODE[v] for v in row[:len(KEYS)]]; valid[i] = True; other[i] = row[-1]
d = pd.read_csv(WORK + "data/metatables/harvard_eye_metatable_all.csv",
                usecols=["image_id", "image_path", "mrn_new", "HRM_eye"] + [f"fundus_{r}.{e}" for r in R for e in ("od", "os")], low_memory=False)
ids = {}
for e in ("od", "os"):
    x = [d[f"fundus_{r}.{e}"].where(d[f"fundus_{r}.{e}"].astype(str).str.strip().str.lower().map(lambda v: v not in MISS), "").astype(str).str.strip() for r in R]
    ids[e] = np.array([key2id.get(k, -1) for k in zip(*x)])
eye = d.HRM_eye.astype(str).values; n = len(d)
st = np.zeros((n, len(KEYS)), np.int8); has = np.zeros(n, bool); oth = np.empty(n, object); oth[:] = ""
for e in ("od", "os"):
    m = (np.isin(eye, [e.upper(), "OU"])) & (ids[e] >= 0)
    m &= np.where(ids[e] >= 0, valid[np.clip(ids[e], 0, None)], False)
    st[m] = np.maximum(st[m], S[ids[e][m]]); has |= m
    o = np.array(other, object)[ids[e][m]]; oth[m] = [a + ("|" if a and b else "") + b for a, b in zip(oth[m], o)]
out = pd.DataFrame(st, columns=KEYS); out.insert(0, "image_id", d.image_id.values); out.insert(1, "image_path", d.image_path.values); out.insert(2, "mrn_new", d.mrn_new.values)
out["has_note"] = has; out["other_present"] = oth
out.to_parquet(W + "image_labels_llm.parquet"); os.chmod(W + "image_labels_llm.parquet", 0o600)
print("image rows", n, "with a note for their eye", int(has.sum()), "eye values", pd.Series(eye).value_counts(dropna=False).head(5).to_dict())
k = pd.read_parquet(A + "labels_real.parquet")
assert (k.image_id.values == out.image_id.values).all()
print("keyword table has_note", int(k.has_note.sum()), "agree on has_note", float((k.has_note.values == has).mean()))
m = has & k.has_note.values
print(f"\nimages with notes: {int(m.sum())}. Prevalence % (keyword / new 'present') and status mix of the new labels")
print(f"{'finding':22s} {'keyword':>8s} {'new':>7s} {'both':>7s} | new: {'uncertain':>9s} {'historical':>10s} {'absent':>7s}")
for j, f in enumerate(KEYS):
    a = k[f].values[m] == 1; b = st[m, j] == 4
    print(f"{f:22s} {100*a.mean():8.2f} {100*b.mean():7.2f} {100*(a&b).mean():7.2f} |      {100*(st[m,j]==3).mean():9.2f} {100*(st[m,j]==2).mean():10.2f} {100*(st[m,j]==1).mean():7.2f}")
nf_kw = (k[KEYS].values[m].sum(1) == 0); nf_new = ((st[m] == 4).sum(1) == 0); clean = nf_new & ((st[m] >= 2).sum(1) == 0) & (oth[m] == "")
print("\nno-finding images %: keyword", round(100*nf_kw.mean(), 2), "| new, no vocabulary finding present", round(100*nf_new.mean(), 2),
      "| new, strictly clean (no present/uncertain/historical vocabulary finding and no other finding)", round(100*clean.mean(), 2))
print("of keyword no-finding images, strictly clean under the new labels %:", round(100*clean[nf_kw].mean(), 2))
