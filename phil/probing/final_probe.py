"""Final momentum probe: layer and ridge strength chosen on a validation fold,
R2 reported once on a disjoint test fold, next to a linear fit on the stated inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from phil.probing.extract import derived_targets
from phil.utils.io import ensure_dir, read_jsonl

TARGETS = ("momentum", "dx", "dv")


def targets_of(ex):
    t = derived_targets(ex)
    t["dx"] = t["xk"] - t["x0"]
    t["dv"] = t["vk"] - t["v0"]
    return t


def extract(a):
    import torch

    from phil.models.infer_batched import load, render
    from phil.models.prompting import build_messages

    rows = [r for r in read_jsonl(a.data) if r["task_type"] == "T1"]
    model, tok = load(a.model, a.adapter, a.weights)
    H, Y = [], []
    for r in rows:
        enc = tok(render(tok, build_messages(r, fewshot=False)), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        H.append(torch.stack([h[0, -1].float() for h in hs]).cpu().numpy().astype(np.float32))
        Y.append(targets_of(r))
    ensure_dir(a.out)
    keys = list(Y[0])
    np.savez(Path(a.out) / "h.npz", h=np.stack(H), y=np.array([[t[k] for k in keys] for t in Y]), keys=np.array(keys))
    print("extracted", len(H))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def fit(a):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    z = np.load(Path(a.dir) / "h.npz")
    H, Y, keys = z["h"], z["y"], [str(k) for k in z["keys"]]
    col = lambda k: Y[:, keys.index(k)]
    Xin = np.stack([col(k) for k in ("m", "x0", "v0", "f")], 1)
    out = {"n": int(len(H)), "layers": int(H.shape[1])}
    for t in TARGETS:
        y = col(t)
        res = {"r2": [], "layer": [], "inputs_r2": []}
        for seed in range(5):
            idx = np.random.default_rng(seed).permutation(len(y))
            n = len(y)
            tr, va, te = idx[: int(0.6 * n)], idx[int(0.6 * n) : int(0.8 * n)], idx[int(0.8 * n) :]
            best = (-1e9, None, None)
            for L in range(H.shape[1]):
                sc = StandardScaler().fit(H[tr, L])
                Xt, Xv = sc.transform(H[tr, L]), sc.transform(H[va, L])
                for al in (10.0, 100.0, 1000.0, 10000.0):
                    s = r2(y[va], Ridge(alpha=al).fit(Xt, y[tr]).predict(Xv))
                    if s > best[0]:
                        best = (s, L, al)
            _, L, al = best
            sc = StandardScaler().fit(H[tr, L])
            res["r2"].append(r2(y[te], Ridge(alpha=al).fit(sc.transform(H[tr, L]), y[tr]).predict(sc.transform(H[te, L]))))
            res["layer"].append(int(L))
            res["inputs_r2"].append(r2(y[te], Ridge(alpha=1.0).fit(Xin[tr], y[tr]).predict(Xin[te])))
        out[t] = {"r2_mean": float(np.mean(res["r2"])), "r2_std": float(np.std(res["r2"])),
                  "inputs_r2_mean": float(np.mean(res["inputs_r2"])), "layers": res["layer"], "r2": res["r2"]}
    json.dump(out, open(Path(a.dir) / "probe.json", "w"), indent=1)
    print(json.dumps({t: round(out[t]["r2_mean"], 3) for t in TARGETS}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    for x in ("model", "data", "out"):
        e.add_argument("--" + x, required=True)
    e.add_argument("--adapter")
    e.add_argument("--weights")
    f = sub.add_parser("fit")
    f.add_argument("--dir", required=True)
    a = ap.parse_args()
    {"extract": extract, "fit": fit}[a.cmd](a)
