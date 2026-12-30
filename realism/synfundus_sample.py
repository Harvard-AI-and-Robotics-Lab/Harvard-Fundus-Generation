"""synfundus_sample.py : 9,318 images of SynFundus-1M (Shang et al.; public synthetic fundus set on Hugging Face, ai4ophth/synfundus_part_1..10, 100k images each in 52 files).
Two files per part are drawn at random (seed 0; 20 of 520 files), and 9,318 images are drawn uniformly from their rows (seed 0). Saved as PNG at the released size."""
import os, io, numpy as np, pyarrow.parquet as pq, collections
from huggingface_hub import HfApi
from PIL import Image
a = HfApi(); r = np.random.RandomState(0); os.makedirs("gen_synfundus", exist_ok=True); F = []
for p in range(1, 11):
    fs = sorted(s.rfilename for s in a.repo_info(f"ai4ophth/synfundus_part_{p}", repo_type="dataset").siblings if s.rfilename.endswith(".parquet"))
    for f in r.choice(fs, 2, replace=False): F.append(a.hf_hub_download(f"ai4ophth/synfundus_part_{p}", f, repo_type="dataset", local_dir=f"synfundus/p{p}")); print(p, f, flush=True)
n = [pq.ParquetFile(f).metadata.num_rows for f in F]; N = sum(n); pick = np.sort(r.choice(N, 9318, replace=False)); off = np.cumsum([0] + n); k = 0; lab = collections.Counter()
for i, f in enumerate(F):
    loc = set((pick[(pick >= off[i]) & (pick < off[i + 1])] - off[i]).tolist()); j = 0
    for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["sparse text", "Fundus images"]):
        for row in b.to_pylist():
            if j in loc: Image.open(io.BytesIO(row["Fundus images"]["bytes"])).convert("RGB").save(f"gen_synfundus/{k:05d}.png"); lab[row["sparse text"]] += 1; k += 1
            j += 1
print("rows", N, "saved", k); print(lab.most_common(30)); print("SAMPLED")
