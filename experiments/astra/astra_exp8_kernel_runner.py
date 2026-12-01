
import json, os, sys
import numpy as np
import torch
torch.set_grad_enabled(False)

WEIGHTS = os.environ["ASTRA_WEIGHTS"]
OUT = os.environ["ASTRA_EDIT_DIR"]
os.makedirs(OUT, exist_ok=True)

def _header():
    import struct
    with open(WEIGHTS, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr

HDR = _header()
NAMES = sorted(k for k in HDR if k != "__metadata__")
_edits = {}
_log = []

def _read(name):
    import struct
    meta = HDR[name]
    st, en = meta["data_offsets"]
    with open(WEIGHTS, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(8 + n + st)
        buf = f.read(en - st)
    dt = meta["dtype"]
    if dt == "BF16":
        u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
        arr = u.view(np.float32)
    elif dt == "F16":
        arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
    else:
        arr = np.frombuffer(buf, dtype=np.float32).copy()
    return np.array(arr, dtype=np.float32).reshape(meta["shape"])

def load_original(name):
    if name not in HDR:
        raise KeyError(name)
    return torch.from_numpy(_read(name)).clone()

def load(name):
    if name in _edits:
        return _edits[name].clone()
    return load_original(name)

def _forbidden(name):
    if name in (
        "model.language_model.norm.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ):
        return True
    return name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight")

def _pure_scale(old, new):
    # Refuse only a single constant on the whole tensor (new = c * old).
    a = old.detach().float().reshape(-1)
    b = new.detach().float().reshape(-1)
    mask = a.abs() > 1e-8
    if int(mask.sum()) < 2:
        return False
    ratios = b[mask] / a[mask]
    return float((ratios.max() - ratios.min()).abs()) < 1e-4

def save_edit(name, tensor):
    if name not in HDR:
        raise KeyError(name)
    if _forbidden(name):
        _log.append({"name": name, "refused": "forbidden tensor"})
        raise ValueError(f"save_edit refused {name}: embedding, lm_head, or final norm")
    t = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    orig = load_original(name)
    if tuple(t.shape) != tuple(orig.shape):
        raise ValueError(f"shape {tuple(t.shape)} != {tuple(orig.shape)}")
    if _pure_scale(orig, t):
        delta = (t - orig).abs()
        if float(delta.max()) > 1e-8:
            _log.append({"name": name, "refused": "global scale"})
            raise ValueError(f"save_edit refused {name}: edit only multiplies the whole tensor by a constant")
    changed = int(torch.count_nonzero(t != orig))
    max_abs = float((t - orig).abs().max()) if t.numel() else 0.0
    if changed == 0:
        _edits.pop(name, None)
        _log.append({"name": name, "changed_entries": 0, "max_abs": 0.0, "shape": list(t.shape)})
        return
    _edits[name] = t.clone()
    _log.append({"name": name, "changed_entries": changed, "max_abs": max_abs, "shape": list(t.shape)})

def drop_edit(name):
    _edits.pop(name, None)

def edited():
    return sorted(_edits)

# user code follows

import torch

# Conservative, weight-only heuristic: mildly suppress extreme MLP path gains.
# This does not identify a physics circuit or guarantee a task improvement.
# No inference, gradients, training, or protected-tensor edits are used.
torch.set_grad_enabled(False)

names = set(NAMES)
eps = torch.finfo(torch.float32).tiny

for i in range(24):
    prefix = f"model.language_model.layers.{i}.mlp."
    dn = prefix + "down_proj.weight"
    un = prefix + "up_proj.weight"
    gn = prefix + "gate_proj.weight"

    if not {dn, un, gn}.issubset(names):
        continue

    down = load(dn)
    up = load(un)
    gate = load(gn)

    if (
        tuple(down.shape) != (1024, 3584)
        or tuple(up.shape) != (3584, 1024)
        or tuple(gate.shape) != (3584, 1024)
    ):
        continue

    # Each channel's product of incoming and outgoing norms approximates
    # its multiplicative gain in the locally bilinear part of SwiGLU.
    log_gain = (
        torch.linalg.vector_norm(down, dim=0).clamp_min(eps).log()
        + torch.linalg.vector_norm(up, dim=1).clamp_min(eps).log()
        + torch.linalg.vector_norm(gate, dim=1).clamp_min(eps).log()
    )
    del up, gate

    if not torch.isfinite(log_gain).all().item():
        continue

    # Leave at least 99% of channels untouched; reduce the remaining
    # channels by no more than 1%, with data-dependent attenuation.
    cutoff = torch.quantile(log_gain, 0.99)
    excess = (log_gain - cutoff).clamp_min(0.0)
    scale = torch.exp(-0.1 * excess).clamp_min(0.99)
    affected = scale < 1.0

    if not affected.any().item():
        continue

    result = down.clone()
    result[:, affected] = down[:, affected] * scale[affected].unsqueeze(0)
    save_edit(dn, result)
    del down, result


man = {"edits": _log, "submitted": sorted(_edits)}
open(os.path.join(OUT, "manifest.json"), "w").write(json.dumps(man, indent=2))
for name, t in _edits.items():
    safe = name.replace("/", "_")
    torch.save(t, os.path.join(OUT, safe + ".pt"))
print("SUBMITTED", len(_edits))
