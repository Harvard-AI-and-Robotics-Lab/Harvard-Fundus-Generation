"""safe_load.py : load a Medfusion Lightning checkpoint with torch.load(weights_only=True), allowlisting only classes from torch,
medical_diffusion, monai and the standard library that the unpickler asks for (no arbitrary pickle execution)."""
import torch, re, importlib
OK = ("torch.", "medical_diffusion.", "monai.", "pathlib.", "collections.", "functools.", "builtins.")
def safe_load(path):
    added = []
    for _ in range(60):
        try: return torch.load(path, map_location="cpu", weights_only=True), added
        except Exception as e:
            m = re.search(r"Unsupported global: GLOBAL (\S+) was not", str(e))
            if not m: raise
            name = m.group(1); assert name.startswith(OK), "refusing to allowlist " + name
            mod, attr = name.rsplit(".", 1); torch.serialization.add_safe_globals([getattr(importlib.import_module(mod), attr)]); added.append(name)
    raise RuntimeError("too many globals")
if __name__ == "__main__":
    import sys; ck, added = safe_load(sys.argv[1]); print("allowlisted:", added); print(list(ck.keys())); hp = ck.get("hyper_parameters", {}); print({k: (v if isinstance(v, (int, float, str, bool, type(None), dict, tuple, list)) else type(v).__name__) for k, v in hp.items()})
