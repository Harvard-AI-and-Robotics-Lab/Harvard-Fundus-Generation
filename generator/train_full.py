"""train_full.py : full-data LoRA training of SD 3.5 Medium, arm "both" (findings named in the prompt + one state token per finding).
Text is encoded on the fly with T5 at the full prompt length (no truncation). Multi-GPU via torchrun; gradients averaged by all-reduce.
Resumable: python train_full.py --resume picks up the latest state_*.pt."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, argparse, math, time, glob, numpy as np, pandas as pd, torch, torch.nn.functional as Fn, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
p = argparse.ArgumentParser(); p.add_argument("--steps", type=int, default=34000); p.add_argument("--bs", type=int, default=12)
p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--lr_fc", type=float, default=1e-3); p.add_argument("--warmup", type=int, default=500)
p.add_argument("--drop_text", type=float, default=0.1); p.add_argument("--drop_vec", type=float, default=0.15); p.add_argument("--save", type=int, default=2000)
p.add_argument("--rank", type=int, default=32); p.add_argument("--latents", default="latents.npy"); p.add_argument("--out", default=WORK + "runs/fc_full/both_r32/"); a = p.parse_args()
D = WORK + "data/fc_full/"; O = a.out; os.makedirs(O, exist_ok=True)
dist.init_process_group("nccl", timeout=__import__("datetime").timedelta(hours=3)); rk, W = dist.get_rank(), dist.get_world_size(); dev = f"cuda:{int(os.environ['LOCAL_RANK'])}"
torch.cuda.set_device(dev); torch.manual_seed(rk); L = int(open(D + "t5_len.txt").read()); log = (lambda *s: print(*s, flush=True)) if rk == 0 else (lambda *s: None)
T = pd.read_parquet(D + "train.parquet", columns=["text"] + ["s_" + f for f in F]); text = T.text.values
state = to_state(torch.from_numpy(T[["s_" + f for f in F]].values.astype(np.int64))); lat = np.load(D + a.latents, mmap_mode="r")
from diffusers import StableDiffusion3Pipeline
enc_pipe = StableDiffusion3Pipeline.from_pretrained(BASE, transformer=None, vae=None, torch_dtype=torch.bfloat16).to(dev)
def encode(caps):
    with torch.no_grad():
        e, _, po, _ = enc_pipe.encode_prompt(prompt=caps, prompt_2=caps, prompt_3=caps, do_classifier_free_guidance=False, max_sequence_length=L, device=dev)
    return e.float(), po.float()
tr = load_transformer(a.rank).to(dev); tr.enable_gradient_checkpointing(); tr.train(); fc = FindingCond().to(dev)
lora = [q for q in tr.parameters() if q.requires_grad]; params = lora + list(fc.parameters())
opt = torch.optim.AdamW([{"params": lora, "lr": a.lr}, {"params": fc.parameters(), "lr": a.lr_fc}], weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
start = 0; ck = sorted(glob.glob(O + "state_*.pt"), key=lambda s: int(s.split("_")[-1][:-3]))
if ck:
    S = torch.load(ck[-1], map_location="cpu", weights_only=False); set_peft_model_state_dict(tr, S["lora"]); fc.load_state_dict(S["fc"])
    opt.load_state_dict(S["opt"]); sched.load_state_dict(S["sched"]); start = S["step"]; log("resumed from", start)
for q in params: dist.broadcast(q.data, 0)
log("images", len(T), "GPUs", W, "global batch", a.bs * W, "T5 len", L, "latents", a.latents, tuple(lat.shape[1:]), "rank", a.rank, "LoRA params", sum(q.numel() for q in lora), "steps", a.steps, "epochs", round(a.steps * a.bs * W / len(T), 2))
GB = a.bs * W; per = len(T) // GB; t0 = time.time(); run = 0.0; SHIFT = 3.0
for step in range(start + 1, a.steps + 1):
    ep, k = divmod(step - 1, per); order = np.random.RandomState(1000 + ep).permutation(len(T))
    idx = np.sort(order[k * GB + rk * a.bs: k * GB + (rk + 1) * a.bs]); g = np.random.RandomState(step * 100 + rk)
    x = torch.from_numpy(np.asarray(lat[idx], np.float32)).to(dev)
    caps = [("" if d else t) for t, d in zip(text[idx], g.rand(a.bs) < a.drop_text)]; enc, pooled = encode(caps)
    s = state[idx].clone(); s[torch.from_numpy(g.rand(a.bs) < a.drop_vec)] = 0
    u = torch.sigmoid(torch.randn(a.bs, device=dev)); sig = SHIFT * u / (1 + (SHIFT - 1) * u); noise = torch.randn_like(x)
    xt = (1 - sig.view(-1, 1, 1, 1)) * x + sig.view(-1, 1, 1, 1) * noise; target = noise - x
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok, pl = fc(s.to(dev)); e2 = torch.cat([enc, tok.float()], 1); p2 = pooled + pl.float()
        pred = tr(hidden_states=xt.to(torch.bfloat16), timestep=sig * 1000, encoder_hidden_states=e2.to(torch.bfloat16), pooled_projections=p2.to(torch.bfloat16), return_dict=False)[0]
    loss = Fn.mse_loss(pred.float(), target); loss.backward()
    for q in params:
        if q.grad is None: q.grad = torch.zeros_like(q)
        dist.all_reduce(q.grad); q.grad /= W
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    lt = loss.detach(); dist.all_reduce(lt); run += lt.item() / W
    if step % 50 == 0:
        el = (time.time() - t0) / (step - start); log(f"step {step}/{a.steps} loss {run / 50:.4f} lr {sched.get_last_lr()[0]:.2e} {el:.2f}s/it eta {(a.steps - step) * el / 3600:.1f}h mem {torch.cuda.max_memory_allocated(dev) / 2**30:.1f}G"); run = 0.0
    if (step % a.save == 0 or step == a.steps) and rk == 0:
        torch.save({"lora": get_peft_model_state_dict(tr), "fc": fc.state_dict(), "step": step}, O + f"ckpt_{step}.pt")
        torch.save({"lora": get_peft_model_state_dict(tr), "fc": fc.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, O + f"state_{step}.pt")
        for old in sorted(glob.glob(O + "state_*.pt"), key=lambda s: int(s.split("_")[-1][:-3]))[:-1]: os.remove(old)
        log("saved", step)
    if step % a.save == 0: dist.barrier()
log("TRAIN_DONE"); dist.destroy_process_group()
