"""prep_full.py table|latents [res=512] : full generator training set (train_v2b, 610k images) with the LLM finding labels.
table: prompt = present vocabulary findings + other extracted findings (or "no listed abnormal findings") + "; " + metadata;
       22 finding states; T5 token-length check (no truncation). latents: 512 px centre-crop VAE latents. Aggregates only."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
R = WORK + "data/"; D = WORK + "data/fc_full/"; os.makedirs(D, exist_ok=True)
if sys.argv[1] == "table":
    c = pd.read_csv(R + "man/gen_train_caps.csv", usecols=["image_path", "caption"])
    c = c.merge(pd.read_csv(WORK + "data/manifests/train_v2b.csv", usecols=["image_path", "stem", "device"]), on="image_path", how="inner")
    N = pd.read_parquet(WORK + "labels/find_extract/image_labels_llm.parquet").drop_duplicates("image_path").set_index("image_path")
    x = N.reindex(c.image_path.values); has = x.has_note.fillna(False).values.astype(bool)
    st = np.nan_to_num(x[F].values.astype(float), nan=0).astype(np.int64); oth = x.other_present.fillna("").astype(str).values
    c["meta"] = c.caption.str.split("; ", n=1).str[1].fillna("fundus photograph")
    def fx(r, o):
        t = [NAME[f] for f, v in zip(F, r) if v == 4] + [s.strip() for s in o.split("|") if s.strip()]
        return ", ".join(dict.fromkeys(t)) if t else "no listed abnormal findings"
    find = [fx(r, o) for r, o in zip(st, oth)]
    c["text"] = np.where(has, [f + "; " for f in find], "") + c.meta
    for j, f in enumerate(F): c["s_" + f] = st[:, j]
    c["has_note"] = has; c = c.drop(columns=["caption"])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer_3"); u = c.text.unique()
    n = np.array([len(tok(s).input_ids) for s in u]); L = int(np.ceil(n.max() / 16) * 16)
    print("images", len(c), "with note", int(has.sum()), "| no-finding prompts %", round(100 * float(np.mean([f == "no listed abnormal findings" for f in find])), 1),
          "| unique prompts", len(u), "| T5 tokens p50/p95/p99/max", np.percentile(n, [50, 95, 99]).round().tolist(), int(n.max()), "-> max_len", L, flush=True)
    open(D + "t5_len.txt", "w").write(str(L)); c.to_parquet(D + "train.parquet"); os.chmod(D + "train.parquet", 0o600)
else:
    from diffusers import AutoencoderKL
    from PIL import Image
    RES = int(sys.argv[2]) if len(sys.argv) > 2 else 512; sfx = "" if RES == 512 else f"_{RES}"
    c = pd.read_parquet(D + "train.parquet", columns=["stem"]); stems = c.stem.astype(str).tolist(); torch.set_num_threads(4)
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda")
    fn = D + f"latents{sfx}.npy"; lat = np.lib.format.open_memmap(fn, "r+" if os.path.exists(fn) else "w+", np.float16, (len(stems), 16, RES // 8, RES // 8))
    done = int(open(D + f"latents{sfx}.done").read()) if os.path.exists(D + f"latents{sfx}.done") else 0
    class DS(torch.utils.data.Dataset):
        def __len__(s): return len(stems) - done
        def __getitem__(s, i):
            im = Image.open(f"{R}train_512/{stems[done + i]}.webp").convert("RGB"); w, h = im.size; k = min(w, h)
            im = im.crop(((w - k) // 2, (h - k) // 2, (w - k) // 2 + k, (h - k) // 2 + k)).resize((RES, RES), Image.LANCZOS)
            return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
    dl = torch.utils.data.DataLoader(DS(), batch_size=64, num_workers=3, shuffle=False)
    i = done
    for xb in dl:
        xb = xb.to("cuda").to(torch.bfloat16) / 127.5 - 1
        with torch.no_grad(): z = vae.encode(xb).latent_dist.mode()
        lat[i:i + len(xb)] = ((z - vae.config.shift_factor) * vae.config.scaling_factor).float().cpu().numpy(); i += len(xb)
        if (i // 64) % 200 == 0: lat.flush(); open(D + f"latents{sfx}.done", "w").write(str(i)); print("latents", i, "/", len(stems), flush=True)
    lat.flush(); open(D + f"latents{sfx}.done", "w").write(str(i)); os.chmod(fn, 0o600)
    print("latent mean/std", float(np.asarray(lat[:512], np.float32).mean()), float(np.asarray(lat[:512], np.float32).std()), "LATENTS_DONE", flush=True)
