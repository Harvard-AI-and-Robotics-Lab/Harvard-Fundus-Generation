"""build_release.py : assemble release/HFG_v1 from the working tree without moving or changing any source file.
Large files are hard-linked (no extra disk space), small files copied. Re-run after results change; it rebuilds HFG_v1 from scratch.
Edit ITEMS to add or drop a file. access: public | approval (derived from patient data, needs institutional sign-off) | internal."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import csv, hashlib, os, shutil

G = WORK
OUT = G + "release/HFG_v1/"
F = G + "downstream/fm_syn_outputs/harvard-eye-clip-"
P = G + "paper/figs/final/"

# (path in release, source, paper item, access, note)
ITEMS = [
    ("weights/generator/hfg_sd35m_lora_r64_256px_step106000.pt", G + "runs/fc_full/both_r64_256/ckpt_106000.pt",
     "HFG generator (all results)", "approval", "dict: lora (382 tensors), fc (finding-state embedding), step"),
    ("weights/encoders/eva02_clip_real1.pth", G + "downstream/clip_fc/enc/harvard-eye-clip-real1-ep1300.pth",
     "Figure 4 / linear probe: real1", "approval", "vision backbone, epoch 1300"),
    ("weights/encoders/eva02_clip_real1_syn.pth", F + "real1-fcsyn/enc_ep25.pth",
     "Figure 4 / linear probe: real1+syn", "approval", "vision backbone, epoch 25"),
    ("weights/encoders/eva02_clip_syn_only.pth", F + "fcsyn-only/enc_ep25.pth",
     "Figure 4 / linear probe: syn-only", "approval", "vision backbone, epoch 25"),
    ("weights/encoders/eva02_clip_real10.pth", F + "real10/enc_ep130.pth",
     "Figure 4 / linear probe: real10", "approval", "vision backbone, epoch 130"),
    ("weights/encoders/eva02_clip_real10_syn.pth", F + "real10-fcsyn/enc_ep21.pth",
     "Figure 4 / linear probe: real10+syn", "approval", "vision backbone, epoch 21"),
] + [(f"figures/Figure{i}.{e}", P + f"Figure{i}.{e}", f"Figure {i}", "public", "") for i in (1, 2, 3, 4) for e in ("pdf", "png")]

# listed in the manifest but not staged yet (decision pending)
PENDING = [
    ("synthetic/images/", G + "downstream/clip_fc/both_r64_256/", "300,000 synthetic photographs", "approval",
     "NOT STAGED: file names carry the source record's pseudonymous patient id, visit date and device; rename before any release"),
    ("synthetic/prompts.parquet", G + "downstream/clip_fc/syn300k.parquet", "prompts and 22 finding states of the synthetic photographs", "approval",
     "NOT STAGED: image_path/stem/meta/text come from real records; needs de-identification review"),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


if os.path.isdir(OUT): shutil.rmtree(OUT)  # only hard links, copies and one symlink live here
os.makedirs(OUT)
os.symlink(REPO.rstrip("/"), OUT + "code")
rows = [("code/", REPO, "all scripts and aggregate results (git repository)", "public", "", "", "symlink")]
for dst, src, item, acc, note in ITEMS:
    src = os.path.realpath(src); assert os.path.isfile(src), src
    os.makedirs(os.path.dirname(OUT + dst), exist_ok=True); n = os.path.getsize(src)
    if n > 50 << 20: os.link(src, OUT + dst)
    else: shutil.copy2(src, OUT + dst)
    rows.append((dst, src, item, acc, n, sha(OUT + dst), note)); print("ok", dst, n, flush=True)
for dst, src, item, acc, note in PENDING: rows.append((dst, src, item, acc, "", "", note))
with open(OUT + "MANIFEST.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["release_path", "source_path", "paper_item", "access", "bytes", "sha256", "note"]); w.writerows(rows)
print("wrote", OUT + "MANIFEST.csv", len(rows), "rows")
