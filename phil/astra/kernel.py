"""CPU kernel that executes Astra's block. Run with a cleared environment and no network."""
import json, os, sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_grad_enabled(False)
PREP, WEIGHTS, OUT, CODE = sys.argv[1:5]
SHUFFLE = len(sys.argv) > 5 and sys.argv[5] == "shuffle"
P = json.load(open(f"{PREP}/prep.json"))
_K = np.load(f"{PREP}/keys.npz")
_U = np.load(f"{PREP}/unembed.npz")
_row = {int(t): i for i, t in enumerate(_U["ids"])}
META = P["meta"]
if SHUFFLE:  # control: every number token's target comes from a different problem
    num = [i for i, m in enumerate(META) if m["is_number"]]
    perm = np.random.default_rng(0).permutation(len(num))
    tg = [META[num[j]]["token_id"] for j in perm]
    META = [dict(m) for m in META]
    for i, t in zip(num, tg):
        META[i]["token_id"] = t
DELTAS = [p["delta"] for p in P["problems"]]
LAYERS = list(range(len(P["layers"])))
_f = safe_open(WEIGHTS, "pt")
_names = set(_f.keys())
_edits = {}


def _name(layer):
    n = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    return n if n in _names else f"model.layers.{layer}.mlp.down_proj.weight"


def load_down(layer):
    return (_edits.get(layer) if layer in _edits else _f.get_tensor(_name(layer)).float()).clone()


def keys(layer):
    """(N, 3584) MLP keys at the N answer positions described by META."""
    return torch.tensor(_K[f"k{layer}"].astype(np.float32))


def background(layer):
    """(2000, 3584) keys from other train prompts; edits should leave these alone."""
    return torch.tensor(_K[f"b{layer}"].astype(np.float32))


def unembed(token_id):
    """(1024,) output direction for a token in META (token_id or base_top1)."""
    return torch.tensor(_U["rows"][_row[int(token_id)]])


def save_edit(layer, W):
    W = W.detach().float().cpu()
    o = _f.get_tensor(_name(layer)).float()
    if W.shape != o.shape:
        raise ValueError(f"shape {tuple(W.shape)} != {tuple(o.shape)}")
    if not torch.isfinite(W).all():
        raise ValueError("nonfinite")
    if torch.equal(W, o):  # restoring the original is "no edit", not a scale (midterm kernel allowed this)
        _edits.pop(layer, None)
        return
    r = W.reshape(-1)[o.reshape(-1).abs() > 1e-8] / o.reshape(-1)[o.reshape(-1).abs() > 1e-8]
    if float(r.max() - r.min()) < 1e-4:
        raise ValueError("refused: pure scale of a whole tensor")
    _edits[layer] = W.clone()


ns = dict(torch=torch, np=np, META=META, DELTAS=DELTAS, LAYERS=LAYERS, load_down=load_down, keys=keys, background=background,
          unembed=unembed, save_edit=save_edit)
exec(compile(open(CODE).read(), "astra_block", "exec"), ns)
rep = {}
for l, W in _edits.items():
    d = W - _f.get_tensor(_name(l)).float()
    rep[l] = {"changed": int((d != 0).sum()), "fro": float(d.norm()), "max_abs": float(d.abs().max())}
    rep[l]["rel_fro"] = rep[l]["fro"] / float(_f.get_tensor(_name(l)).float().norm())
if not _edits:
    raise SystemExit("no edit saved")
save_file({_name(l): W.contiguous() for l, W in _edits.items()}, OUT)
print("KERNEL_OK " + json.dumps(rep))
