"""Shared pieces for the finding-conditioned SD 3.5 Medium experiments (plain diffusers, no SimpleTuner)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import torch, torch.nn as nn
BASE = WORK + "models/stable-diffusion-3.5-medium"
NAME = {"drusen": "drusen", "hemorrhage": "retinal hemorrhage", "microaneurysm": "microaneurysms", "exudate": "hard exudates",
        "cotton_wool": "cotton wool spots", "neovascularization": "neovascularization", "macular_edema": "macular edema",
        "glaucoma_cupping": "glaucomatous cupping", "peripapillary_atrophy": "peripapillary atrophy", "vascular_attenuation": "vascular attenuation",
        "tortuosity": "vessel tortuosity", "vein_occlusion": "retinal vein occlusion", "artery_occlusion": "retinal artery occlusion",
        "retinal_detachment": "retinal detachment", "tear_hole": "retinal tear or hole", "laser_photocoag": "laser photocoagulation scars",
        "scar": "chorioretinal scar", "myelinated_fibers": "myelinated nerve fibers", "pigment_changes": "pigmentary changes",
        "epiretinal_membrane": "epiretinal membrane", "optic_disc_pallor": "optic disc pallor", "tilted_disc": "tilted disc"}
F = list(NAME); NF = len(F)
LORA_TARGETS = ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out", "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v"]
# finding state fed to the model: 0 = unknown (dropped, uncertain, historical), 1 = absent, 2 = present
def to_state(code):  # code from image_labels_llm: 0 not mentioned, 1 absent, 2 historical, 3 uncertain, 4 present
    s = torch.ones_like(code); s[(code == 2) | (code == 3)] = 0; s[code == 4] = 2; return s


class FindingCond(nn.Module):
    """One token per finding (its embedding depends on the state), appended to the text tokens, plus a zero-initialised
    projection of the same states added to the pooled text embedding."""
    def __init__(self, n=NF, dim=4096, pooled=2048, std=0.05):
        super().__init__()
        self.tok = nn.Embedding(n * 3, dim); nn.init.normal_(self.tok.weight, std=std)
        self.pool = nn.Embedding(n * 3, pooled); nn.init.zeros_(self.pool.weight)
        self.register_buffer("off", torch.arange(n) * 3)

    def forward(self, state):  # state [B, n] in {0,1,2}
        idx = state.long() + self.off
        return self.tok(idx), self.pool(idx).sum(1)


def load_transformer(rank=32, dtype=torch.bfloat16):
    from diffusers import SD3Transformer2DModel
    from peft import LoraConfig
    tr = SD3Transformer2DModel.from_pretrained(BASE, subfolder="transformer", torch_dtype=dtype); tr.requires_grad_(False)
    tr.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    return tr
