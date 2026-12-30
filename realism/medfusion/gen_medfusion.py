"""gen_medfusion.py <shard> <nshards> [n] : sample images from the released Medfusion AIROGS checkpoint (Mueller-Franzes et al., Sci Rep 2023;
weights from the authors' public demo space mueller-franzes/medfusion-app). Class-conditional (referable glaucoma yes/no), 256 x 256, DDIM.
Settings follow the authors' demo and sampling script: latent 4 x 32 x 32, guidance scale 1, 150 DDIM steps. The class of each image is drawn with
the AIROGS training prevalence of referable glaucoma (3,270 of 101,442). Seed = 9000000 + batch index. Output: ../gen_medfusion/<i>.png"""
import sys, os, numpy as np, torch
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/pydeps", H + "/stubs", H + "/repo", H]
from safe_load import safe_load
os.chdir(H + "/space"); safe_load("runs/eye_diffusion/last.ckpt"); safe_load("runs/2022_12_12_224914_eye_vaegan/last_vae.ckpt")
from medical_diffusion.models.pipelines import DiffusionPipeline
shard, nsh = int(sys.argv[1]), int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 9318; BS = 64
lab = (np.random.RandomState(0).rand(9318) < 3270 / 101442).astype(int); out = H + "/../gen_medfusion/"; os.makedirs(out, exist_ok=True)
pipe = DiffusionPipeline.load_from_checkpoint("runs/eye_diffusion/last.ckpt").to("cuda").eval()
for b, s in enumerate(range(0, N, BS)):
    if b % nsh != shard: continue
    idx = list(range(s, min(s + BS, N)))
    if all(os.path.exists(f"{out}{i:05d}.png") for i in idx): continue
    torch.manual_seed(9000000 + b); c = torch.tensor(lab[idx], device="cuda")
    with torch.no_grad(): x = pipe.sample(len(idx), (4, 32, 32), guidance_scale=1, condition=c, un_cond=1 - c, steps=150, use_ddim=True)
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    for i, g in zip(idx, x): Image.fromarray(g).save(f"{out}{i:05d}.png")
    print(s + len(idx), "/", N, flush=True)
print("GEN_DONE", shard, int(lab[:N].sum()), "glaucoma labels", flush=True)
