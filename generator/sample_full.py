"""sample_full.py --run both_r32 --step N --key <finding> [--res 512 --rank 32 --sf 5 --st 5] : paired generation with a full-data model.
Same seed for the finding prompt and the no-finding prompt; prompts encoded on the fly at the training T5 length (no truncation).
eps = e(null) + st*(e(prompt) - e(null)) + sf*(e(prompt, finding tokens) - e(prompt))."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, argparse, numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
p = argparse.ArgumentParser(); p.add_argument("--run"); p.add_argument("--step", type=int); p.add_argument("--key"); p.add_argument("--res", type=int, default=512); p.add_argument("--rank", type=int, default=32)
p.add_argument("--st", type=float, default=5.0); p.add_argument("--sf", type=float, default=5.0); p.add_argument("--bs", type=int, default=8); p.add_argument("--n", type=int, default=0); a = p.parse_args()
R = WORK + f"runs/fc_full/{a.run}/"; L = int(open(WORK + "data/fc_full/t5_len.txt").read())
name = f"{a.key}_{a.step}" + (f"_sf{a.sf:g}" if a.sf != 5 else ""); out = R + f"gen/{name}/"; os.makedirs(out, exist_ok=True)
P = pd.read_csv(os.environ.get("FC_PAIRS", WORK + "legacy/regen") + f"/fc_{a.key}/pairs.csv"); P = P.head(a.n) if a.n else P
from diffusers import StableDiffusion3Pipeline, FlowMatchEulerDiscreteScheduler
from peft.utils import set_peft_model_state_dict
from diffusers import AutoencoderKL
dev = "cuda:0"; EDEV = os.environ.get("ENC_DEV", dev); pipe = StableDiffusion3Pipeline.from_pretrained(BASE, transformer=None, vae=None, torch_dtype=torch.bfloat16).to(EDEV)
vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.bfloat16).to(dev)
tr = load_transformer(a.rank).to(dev).eval(); ck = torch.load(R + f"ckpt_{a.step}.pt", map_location="cpu"); set_peft_model_state_dict(tr, ck["lora"])
fc = FindingCond().to(dev).eval(); fc.load_state_dict(ck["fc"]); k = F.index(a.key); h = a.res // 8
@torch.no_grad()
def E(caps):
    e, _, po, _ = pipe.encode_prompt(prompt=caps, prompt_2=caps, prompt_3=caps, do_classifier_free_guidance=False, max_sequence_length=L, device=EDEV); return e.float().to(dev), po.float().to(dev)
@torch.no_grad()
def fwd(x, t, enc, pooled, state):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok, pl = fc(state); enc = torch.cat([enc, tok.float()], 1); pooled = pooled + pl.float()
        return tr(hidden_states=x.to(torch.bfloat16), timestep=t, encoder_hidden_states=enc.to(torch.bfloat16), pooled_projections=pooled.to(torch.bfloat16), return_dict=False)[0].float()
rows = P.to_dict("records")
for i in range(0, len(rows), a.bs):
    ch = rows[i:i + a.bs]
    if all(os.path.exists(out + r["image_path"]) for r in ch): continue
    B = len(ch); x = torch.stack([torch.randn(16, h, h, generator=torch.Generator().manual_seed(3000000 + r["row"])) for r in ch]).to(dev)
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE, subfolder="scheduler"); sch.set_timesteps(28, device=dev)
    ec, pc = E([r["text"] for r in ch]); en, pn = E([""] * B)
    s_c = torch.ones(B, NF, dtype=torch.long, device=dev)
    for j, r in enumerate(ch):
        if r["label"] == 1: s_c[j, k] = 2
    s_0 = torch.zeros_like(s_c)
    for t in sch.timesteps:
        tt = t.expand(B); e_u = fwd(x, tt, en, pn, s_0); e_t = fwd(x, tt, ec, pc, s_0); e_f = fwd(x, tt, ec, pc, s_c)
        x = sch.step(e_u + a.st * (e_t - e_u) + a.sf * (e_f - e_t), t, x, return_dict=False)[0]
    with torch.no_grad(): im = vae.decode((x / vae.config.scaling_factor + vae.config.shift_factor).to(torch.bfloat16)).sample.float()
    im = ((im.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    for r, q in zip(ch, im): Image.fromarray(q).save(out + r["image_path"])
    if (i // a.bs) % 20 == 0: print(i + B, "/", len(rows), flush=True)
print("GEN_DONE", name, flush=True)
