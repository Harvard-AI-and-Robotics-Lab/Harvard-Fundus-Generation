"""resd_gen.py : ReSDv1.4 (RETFound-DE generator; SD 1.4 UNet fine-tuned on 150k retinal image-text pairs) on the 9,318 test captions
(the captions given to SD 3.5 in eval/gen_eval_base). Inference as in DERETFound/README_SD.md (pipeline defaults: 50 steps, guidance 7.5, 512 px).
usage: resd_gen.py <unet_dir> <shard> <nshards>"""
import sys, os, torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
U, s, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); O = "gen_resd14"; os.makedirs(O, exist_ok=True)
C = [l.strip() for l in open("captions_test9318.txt")]
pipe = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4", unet=UNet2DConditionModel.from_pretrained(U, subfolder="unet", torch_dtype=torch.float16), torch_dtype=torch.float16, safety_checker=None).to("cuda"); pipe.set_progress_bar_config(disable=True)
idx = [i for i in range(len(C)) if i % n == s and not os.path.exists(f"{O}/{i:05d}.png")]
for b in range(0, len(idx), 16):
    ii = idx[b:b + 16]; g = [torch.Generator("cuda").manual_seed(i) for i in ii]
    for i, im in zip(ii, pipe([C[i] for i in ii], generator=g).images): im.save(f"{O}/{i:05d}.png")
    if b % 320 == 0: print(s, b, len(idx), flush=True)
print("DONE", s)
