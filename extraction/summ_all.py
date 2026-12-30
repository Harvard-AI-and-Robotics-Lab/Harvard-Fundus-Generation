"""Summary of the full finding extraction. Prints aggregates only. Also writes a tidy per-note label table."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import json, re, sys, collections, os
import numpy as np, pandas as pd
sys.path.insert(0, REPO + "lib")
from build_structured_labels import FINDINGS, NEG
W = WORK + "labels/find_extract/"
VOCAB = ["drusen", "retinal hemorrhage", "microaneurysms", "hard exudates", "cotton wool spots", "neovascularization", "macular edema",
         "glaucomatous cupping", "peripapillary atrophy", "vascular attenuation", "vessel tortuosity", "retinal vein occlusion",
         "retinal artery occlusion", "retinal detachment", "retinal tear or hole", "laser photocoagulation scars", "chorioretinal scar",
         "myelinated nerve fibers", "pigmentary changes", "epiretinal membrane", "optic disc pallor", "tilted disc"]
KEYS = list(FINDINGS); V2K = dict(zip(VOCAB, KEYS)); RX = {k: re.compile(v, re.I) for k, v in FINDINGS.items()}
norm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()

# Entity guard: the LLM decides the status, but a vocabulary label is kept only if its evidence words name that finding.
PAT = {"drusen": r"drusen", "retinal hemorrhage": r"\bhemes?\b|\bhems?\b|h/ma|\birhs?\b|\bdbhs?\b|\bhmas?\b|hem+or+h?a?g|blood",
       "microaneurysms": r"\bmas?\b|micro ?aneur|h/ma|\bhmas?\b", "hard exudates": r"exud|\bhe'?s?\b|lipid", "cotton wool spots": r"\bcwss?\b|cotton",
       "neovascularization": r"\bnv[de]?s?\b|neovasc", "macular edema": r"\b[cd]s?me\b|\bme\b|edema|thicken|cystoid|cystic", "glaucomatous cupping": r"cup|excavat",
       "peripapillary atrophy": r"\bppa\b|peripapillary atrophy|parapapillary atrophy", "vascular attenuation": r"attenuat|narrow", "vessel tortuosity": r"t[ou]rt[uo]",
       "retinal vein occlusion": r"[bch]rvo|vein occl|venous occl", "retinal artery occlusion": r"[bc]rao|arter\w+ occl",
       "retinal detachment": r"\bt?r?rd\b|detach", "retinal tear or hole": r"tear|hole|break|\bhst\b|opercul",
       "laser photocoagulation scars": r"laser|\bprp\b|photocoag|retinopexy|barricade|panretinal", "chorioretinal scar": r"scar|\bcrs\b",
       "myelinated nerve fibers": r"myelin|medullat", "pigmentary changes": r"\brpe\b|mottl|spicule|\bbsp\b|pigment|\bpig\b|clump|reticular|granular",
       "epiretinal membrane": r"\berm\b|epiretinal|pucker|cellophane", "optic disc pallor": r"pallor|\bpale\b", "tilted disc": r"tilt|titled"}
MASK = {"chorioretinal scar": r"(laser|prp|photocoagulation|panretinal|focal|grid)\s+scar\w*",
        "retinal tear or hole": r"(macular|mac|lamellar|full[- ]thickness|partial[- ]thickness|pseudo)[- ]?holes?|\bftmh\b|\bmh\b|rpe tear",
        "retinal detachment": r"(pigment )?epithelial detach\w*|vitreous detach\w*|\bped\b|\bpvd\b",
        "neovascularization": r"(choroidal|subretinal) neovasc\w*( membranes?)?|\bcnvm?\b",
        "retinal hemorrhage": r"vit(reous)? hem\w*|\bvh\b",
        "pigmentary changes": r"(pigment )?epithelial detach\w*|rpe tear|pigmented (lattice|nevus|lesion|tumor|melanoma|choroidal)"}
PAT = {k: re.compile(v, re.I) for k, v in PAT.items()}; MASK = {k: re.compile(v, re.I) for k, v in MASK.items()}
def names(term, ev): return bool(PAT[term].search(MASK[term].sub(" ", ev) if term in MASK else ev))
dropped = collections.Counter()
PRI = {"present": 0, "uncertain": 1, "historical": 2, "absent": 3}
notes = [json.loads(l) for l in open(W + "all_notes.jsonl")]; N = len(notes); w = np.array([r["n_images"] for r in notes])
kw = np.zeros((N, len(KEYS)), bool)
for i, r in enumerate(notes):
    for f in ("disc", "macula", "vessels", "periph"):
        for s in re.split(r"[;.,]", r[f] or ""):
            if NEG.search(s): continue
            for j, k in enumerate(KEYS):
                if RX[k].search(s): kw[i, j] = True
llm = np.zeros((N, len(KEYS)), bool); other = {s: np.zeros((N, len(KEYS)), bool) for s in ("uncertain", "historical", "absent")}
new = collections.Counter(); newn = collections.Counter(); inval = 0; items = 0; grounded = 0; nfind = np.zeros(N, int); src = collections.Counter(); rows = []
for l in open(W + "findings_all.jsonl"):
    r = json.loads(l); i = r["id"]
    if r["raw"] == "INVALID": inval += 1; continue
    text = norm(" ; ".join(notes[i][f] or "" for f in ("disc", "macula", "vessels", "periph"))); st = {}; nt = set()
    for f in json.loads(r["raw"])["findings"]:
        items += 1; g = norm(f["evidence"]) in text and len(f["evidence"].strip()) > 0; grounded += g; src[f.get("src", "list")] += 1
        if not g: continue
        t = f["term"]
        if t in V2K and f["status"] != "absent" and not names(t, f["evidence"]):
            dropped[t] += int(w[i]); continue
        if t in V2K:
            k = V2K[t]
            if k not in st or PRI[f["status"]] < PRI[st[k]]: st[k] = f["status"]
        elif f["status"] == "present": nt.add(t)
    for k, s in st.items():
        j = KEYS.index(k)
        if s == "present": llm[i, j] = True
        else: other[s][i, j] = True
    for t in nt: new[t] += int(w[i]); newn[t] += 1
    nfind[i] = int(llm[i].sum()) + len(nt)
    rows.append({"id": i, **{k: st.get(k, "") for k in KEYS}, "other_present": "|".join(sorted(nt))})
pd.DataFrame(rows).to_parquet(W + "findings_all_labels.parquet"); os.chmod(W + "findings_all_labels.parquet", 0o600)
W_ = w.sum()
print("notes", N, "image-eye rows", int(W_), "invalid notes", inval, "items", items, "evidence verbatim", round(grounded / items, 4), "source", dict(src))
print("vocabulary items dropped by the entity guard (image rows):", dict(dropped.most_common()))
print("notes with no present finding: unique", round(float((nfind == 0).mean()), 3), "image-weighted", round(float(w[nfind == 0].sum() / W_), 3))
print("\nimage-eye-row weighted prevalence (%) and agreement")
print(f"{'finding':22s} {'keyword':>8s} {'LLM':>7s} {'both':>7s} {'kw only':>8s} {'LLM only':>9s} | of kw+: {'present':>7s} {'absent':>7s} {'histor':>7s} {'uncert':>7s}")
for j, k in enumerate(KEYS):
    a, b = kw[:, j], llm[:, j]; p = lambda m: 100 * w[m].sum() / W_; ka = max(w[a].sum(), 1)
    q = lambda m: 100 * w[a & m].sum() / ka
    print(f"{k:22s} {p(a):8.2f} {p(b):7.2f} {p(a & b):7.2f} {p(a & ~b):8.2f} {p(b & ~a):9.2f} |         {q(b):7.1f} {q(other['absent'][:, j]):7.1f} {q(other['historical'][:, j]):7.1f} {q(other['uncertain'][:, j]):7.1f}")
print("\nnew present terms: distinct", len(new), "; with >=100 unique notes:", sum(c >= 100 for c in newn.values()), "; >=1000 image rows:", sum(c >= 1000 for c in new.values()))
print("top 45 by image rows (term, image rows, unique notes):")
for t, c in new.most_common(45): print(f"  {t:36s} {c:8d} {newn[t]:7d}")
