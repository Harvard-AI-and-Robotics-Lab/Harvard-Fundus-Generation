"""gen_syn.py --run cls64_w0.02 --step 4000 --shard K --nshards N : synthesise the rows of syn300k.parquet with a findcond model.
Each image uses the source image's text and its full finding state (as in training); guidance as in sample_full.py (st 5, sf 5), 28 steps, 256 px.
Seed = 5000000 + row. Resumable (existing files are skipped). Output: clip_fc/<run>/<image_id>.jpg"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, argparse, numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, REPO + "generator"); from common import *
p = argparse.ArgumentParser(); p.add_argument("--run"); p.add_argument("--step", type=int); p.add_argument("--rank", type=int, default=64); p.add_argument("--res", type=int, default=256)
p.add_argument("--st", type=float, default=5.0); p.add_argument("--sf", type=float, default=5.0); p.add_argument("--bs", type=int, default=16); p.add_argument("--shard", type=int, default=0); p.add_argument("--nshards", type=int, default=1); p.add_argument("--n", type=int, default=0); a = p.parse_args()
O = WORK + "downstream/clip_fc/"; R = WORK + f"runs/fc_full/{a.run}/"; L = int(open(WORK + "data/fc_full/t5_len.txt").read())
out = O + a.run + "/"; os.makedirs(out, exist_ok=True); S = pd.read_parquet(O + "syn300k.parquet"); S = S.head(a.n) if a.n else S; S = S[S.row % a.nshards == a.shard]
state = to_state(torch.from_numpy(S[["s_" + f for f in F]].values.astype(np.int64)))
from diffusers import StableDiffusion3Pipeline, FlowMatchEulerDiscreteScheduler, AutoencoderKL
from peft.utils import set_peft_model_state_dict
dev = "cuda:0"; pipe = StableDiffusion3Pipeline.from_pretrained(BASE, transformer=None, vae=None, torch_dtype=torch.bfloat16).to(dev)
vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.bfloat16).to(dev)
tr = load_transformer(a.rank).to(dev).eval(); ck = torch.load(R + f"ckpt_{a.step}.pt", map_location="cpu"); set_peft_model_state_dict(tr, ck["lora"])
fc = FindingCond().to(dev).eval(); fc.load_state_dict(ck["fc"]); h = a.res // 8
@torch.no_grad()
def E(caps):
    e, _, po, _ = pipe.encode_prompt(prompt=caps, prompt_2=caps, prompt_3=caps, do_classifier_free_guidance=False, max_sequence_length=L, device=dev); return e.float(), po.float()
@torch.no_grad()
def fwd(x, t, enc, pooled, st):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok, pl = fc(st); enc = torch.cat([enc, tok.float()], 1); pooled = pooled + pl.float()
        return tr(hidden_states=x.to(torch.bfloat16), timestep=t, encoder_hidden_states=enc.to(torch.bfloat16), pooled_projections=pooled.to(torch.bfloat16), return_dict=False)[0].float()
ids = S.image_id.astype(str).str.replace("/", "_").str.replace(".jpg", "", regex=False).tolist(); rows = S.row.tolist(); text = S.text.tolist()
for i in range(0, len(S), a.bs):
    j = list(range(i, min(i + a.bs, len(S))))
    if all(os.path.exists(out + ids[q] + ".jpg") for q in j): continue
    B = len(j); x = torch.stack([torch.randn(16, h, h, generator=torch.Generator().manual_seed(5000000 + rows[q])) for q in j]).to(dev)
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE, subfolder="scheduler"); sch.set_timesteps(28, device=dev)
    ec, pc = E([text[q] for q in j]); en, pn = E([""] * B); s_c = state[j].to(dev); s_0 = torch.zeros_like(s_c)
    for t in sch.timesteps:
        tt = t.expand(B); e_u = fwd(x, tt, en, pn, s_0); e_t = fwd(x, tt, ec, pc, s_0); e_f = fwd(x, tt, ec, pc, s_c)
        x = sch.step(e_u + a.st * (e_t - e_u) + a.sf * (e_f - e_t), t, x, return_dict=False)[0]
    with torch.no_grad(): im = vae.decode((x / vae.config.scaling_factor + vae.config.shift_factor).to(torch.bfloat16)).sample.float()
    im = ((im.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    for q, g in zip(j, im): Image.fromarray(g).save(out + ids[q] + ".jpg", quality=95)
    if (i // a.bs) % 20 == 0: print(i + B, "/", len(S), flush=True)
print("GEN_DONE", a.run, a.shard, flush=True)
