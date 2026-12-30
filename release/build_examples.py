"""build_examples.py : a small example set of synthetic photographs with their prompts (examples/ in this repository).
The examples are chosen so that the prompt cannot point to a patient:
  1. every finding term in the prompt belongs to the fixed vocabulary of the 22 findings (no free text from a note), or the prompt says
     "no listed abnormal findings"
  2. no age of 90 or above
  3. the exact prompt (findings, camera, field of view, eye, age, sex) is shared by the records of at least K_MIN different training patients
  4. the synthetic photograph is not unusually close to any training photograph: cosine similarity to its nearest training photograph
     (original EVA02-CLIP features, downstream/addexp) is below the median of real held-out photographs, and the nearest is not its source
  5. image quality: sharpness (variance of the Laplacian inside the field of view) in the top Q_TOP share of its camera type, and a
     dark background; only photographs that passed a visual review one by one (release/internal/examples_keep.txt) are used
Among the eligible photographs, each of the 22 findings is covered where possible and the camera types are balanced.
Files get new names (example_01 ...); the map to the source record is written outside the repository (release/internal/, mode 600)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import re, shutil, numpy as np, pandas as pd
from common import NAME
N, K_MIN, SIM_MAX, SEED, Q_TOP = 50, 5, 0.958, 20261229, 0.5
OUT = REPO + "examples/"; INT = WORK + "release/internal/"; SRC = WORK + "downstream/clip_fc/both_r64_256/"; A = WORK + "downstream/addexp/"
S = pd.read_parquet(WORK + "downstream/clip_fc/syn300k.parquet"); T = pd.read_parquet(WORK + "data/fc_full/train.parquet", columns=["image_path", "text"])
F = list(NAME); VOC = set(NAME.values()); S["pos"] = np.arange(len(S))
terms = S.text.str.split(";").str[0].str.split(", "); S["closed"] = [t == ["no listed abnormal findings"] or set(t) <= VOC for t in terms]
S["young"] = ~S.text.str.contains(r"\b(?:9\d|1\d\d)-year-old", regex=True) & S.text.str.contains(r"\d-year-old")
npat = T.assign(p=T.image_path.str.split("/").str[2]).groupby("text").p.nunique(); S["k"] = S.text.map(npat).fillna(0).astype(int)
assert not S.text.str.contains(r"PM\d|\d{4}-\d{2}|\d{5,}", regex=True).any()
C = S[S.closed & S.young & (S.k >= K_MIN)].copy(); print("eligible after rules 1-3:", len(C), "of", len(S), flush=True)
# rule 4 on a random pool of the eligible photographs (every photograph with a rare finding is kept in the pool)
code = C[["s_" + f for f in F]].values; rare = (code == 4)[:, np.argsort((code == 4).sum(0))[:8]].any(1)
pool = pd.concat([C[rare], C[~rare].sample(min(4000, int((~rare).sum())), random_state=SEED)]).drop_duplicates("pos")
nz = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
R = nz(np.concatenate([np.load(A + "feat_train_0.npy"), np.load(A + "feat_train_1.npy")]).astype("float32")); X = nz(np.load(A + "feat_syn.npy")[pool.pos.values].astype("float32"))
own = pool.image_path.map({p: i for i, p in enumerate(T.image_path)}).values; sim = np.empty(len(X), "float32"); arg = np.empty(len(X), int)
for s in range(0, len(X), 500): m = X[s:s + 500] @ R.T; sim[s:s + 500] = m.max(1); arg[s:s + 500] = m.argmax(1)
pool["sim"] = sim; pool = pool[(sim < SIM_MAX) & (arg != own)].sample(frac=1, random_state=SEED); print("pool", len(X), "-> after rule 4:", len(pool), flush=True)
from PIL import Image, ImageFilter
src = lambda iid: SRC + str(iid).replace("/", "_").replace(".jpg", "") + ".jpg"
def quality(iid):
    g = Image.open(src(iid)).convert("L"); a = np.asarray(g, "float32"); lap = np.asarray(g.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], 1, 128)), "float32") - 128
    m = a > 20; m[:2] = m[-2:] = False; m[:, :2] = m[:, -2:] = False; corner = np.mean([a[:8, :8].mean(), a[:8, -8:].mean(), a[-8:, :8].mean(), a[-8:, -8:].mean()])
    return (lap[m].var() if m.sum() > 1000 else 0.0), corner
q = np.array([quality(i) for i in pool.image_id]); pool["sharp"] = q[:, 0]; pool["corner"] = q[:, 1]
skip = set(open(INT + "examples_skip.txt").read().split()) if os.path.exists(INT + "examples_skip.txt") else set()
keep = set(open(INT + "examples_keep.txt").read().split()) if os.path.exists(INT + "examples_keep.txt") else None  # photographs that passed the visual review
pool = pool[(pool.sharp >= pool.groupby("device").sharp.transform(lambda v: v.quantile(1 - Q_TOP))) & (pool.corner < 40) & ~pool.image_id.astype(str).isin(skip)]
if os.environ.get("HFG_EXAMPLES_DUMP"): pool.to_parquet(INT + "examples_pool.parquet"); os.chmod(INT + "examples_pool.parquet", 0o600); print("pool written", len(pool)); sys.exit()
if keep is not None: pool = pool[pool.image_id.astype(str).isin(keep)]
print("after rule 5:", len(pool), flush=True)
# pick: one photograph per finding (rarest first), then fill, balancing cameras; a fifth without abnormal findings
pick = []; cam = lambda: pool.loc[pick, "device"].value_counts() if pick else pd.Series(dtype=int)
def take(cand):
    cand = cand[~cand.index.isin(pick)]
    if len(cand): c = cam(); pick.append(cand.assign(n=cand.device.map(c).fillna(0)).sort_values("n", kind="stable").index[0])
order = sorted(F, key=lambda f: int((pool["s_" + f] == 4).sum()))
for f in order: take(pool[pool["s_" + f] == 4])
normal = pool.text.str.startswith("no listed abnormal findings")
while len(pick) < min(N, len(pool)):
    n0 = len(pick); take(pool[normal] if int(normal[pick].sum()) < N // 5 else pool[~normal])
    if len(pick) == n0: take(pool)
E = pool.loc[pick].sample(frac=1, random_state=SEED).reset_index(drop=True); E["id"] = [f"example_{i + 1:02d}" for i in range(len(E))]
st = E[["s_" + f for f in F]].values; E[F] = np.select([(st == 2) | (st == 3), st == 4], ["unknown", "present"], "absent")
if os.path.isdir(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "images")
for i, iid in zip(E.id, E.image_id):
    b = open(src(iid), "rb").read(); assert b[:2] == b"\xff\xd8" and b"Exif" not in b[:64]; open(OUT + f"images/{i}.jpg", "wb").write(b)
E.assign(file="images/" + E.id + ".jpg", prompt=E.text, camera=E.device)[["id", "file", "prompt", "camera"] + F].to_csv(OUT + "examples.csv", index=False)
os.makedirs(INT, exist_ok=True); m = INT + "hfg_examples_id_map.parquet"; E[["id", "image_id", "mrn_new", "text", "k", "sim"]].to_parquet(m); os.chmod(m, 0o600); os.chmod(INT, 0o700)
print("written", len(E), "| cameras", E.device.value_counts().to_dict(), "| min patients sharing a prompt", int(E.k.min()), "| max similarity", round(float(E.sim.max()), 3))
print("findings present:", {f: int((E[f] == "present").sum()) for f in F}); print("missing findings:", [f for f in F if not (E[f] == "present").any()])
