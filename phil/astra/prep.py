"""GPU: pick 40 train problems and cache MLP keys at answer-digit positions for Qwen3.5-0.8B.

Problems: 1D, one object, no walls, no collisions (one plain Euler system), train split only.
Dev feedback set: 50 problems of the same kind from dev.jsonl. Test is never read here.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch

from phil.models.infer_batched import load, render
from phil.models.prompting import build_messages
from phil.utils.io import ensure_dir, read_jsonl


def plain(r):
    s = r["gold_spec"]
    return r["task_type"] == "T1" and s["dim"] == 1 and len(s["objects"]) == 1 and not s["walls"] and not s["collisions"]


def gold_text(r):
    o = r["gold_answer"]["objects"][0]
    return json.dumps({"objects": [{"id": o["id"], "position": [float(f"{o['position'][0]:.4g}")],
                                    "velocity": [float(f"{o['velocity'][0]:.4g}")]}]}, separators=(",", ":"))


def deltas(r):
    a, b = r["gold_spec"]["objects"][0], r["gold_answer"]["objects"][0]
    return b["position"][0] - a["position"][0], b["velocity"][0] - a["velocity"][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    ensure_dir(a.out)
    train = [r for r in read_jsonl(f"{a.data_dir}/train.jsonl")[:8000] if plain(r)]
    dev = [r for r in read_jsonl(f"{a.data_dir}/dev.jsonl") if plain(r)][:50]
    prob, bg = train[: a.n], train[a.n : a.n + 200]
    test_hashes = {r["param_hash"] for r in read_jsonl(f"{a.data_dir}/test.jsonl")}
    assert not test_hashes & {r["param_hash"] for r in prob + dev}, "leak"
    model, tok = load("Qwen/Qwen3.5-0.8B")
    mods = [(n, m) for n, m in model.named_modules() if n.endswith("mlp.down_proj")]
    grabbed = {}
    for i, (n, m) in enumerate(mods):
        m.register_forward_pre_hook(lambda mod, x, i=i: grabbed.__setitem__(i, x[0].detach()))
    keys = [[] for _ in mods]
    meta = []
    for pi, r in enumerate(prob):
        p = render(tok, build_messages(r, fewshot=False))
        pid = tok(p, add_special_tokens=False)["input_ids"]
        gid = tok(gold_text(r), add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = model(torch.tensor([pid + gid], device="cuda")).logits[0]
        field = None
        for j, t in enumerate(gid):
            s = tok.decode([t])
            pre = tok.decode(gid[:j])
            field = "velocity" if '"velocity"' in pre else "position" if '"position"' in pre else "header"
            pos = len(pid) + j - 1  # position whose output predicts token j
            for i in range(len(mods)):
                keys[i].append(grabbed[i][0, pos].float().cpu().numpy())
            meta.append({"problem": pi, "field": field, "token_id": int(t), "token": s,
                         "is_number": field != "header" and any(c.isdigit() or c == "-" for c in s),
                         "base_top1": int(logits[pos].argmax()), "correct_before": bool(logits[pos].argmax() == t)})
    bgk = [[] for _ in mods]
    for r in bg:
        ids = tok(render(tok, build_messages(r, fewshot=False)), return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            model(**ids)
        pick = np.random.default_rng(0).choice(ids["input_ids"].shape[1], 10)
        for i in range(len(mods)):
            bgk[i].append(grabbed[i][0, pick].float().cpu().numpy())
    np.savez(f"{a.out}/keys.npz", **{f"k{i}": np.stack(k).astype(np.float16) for i, k in enumerate(keys)},
             **{f"b{i}": np.concatenate(k).astype(np.float16) for i, k in enumerate(bgk)})
    emb = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    used = sorted({m["token_id"] for m in meta} | {m["base_top1"] for m in meta})
    np.savez(f"{a.out}/unembed.npz", ids=np.array(used), rows=emb[used])
    json.dump({"layers": [n for n, _ in mods], "meta": meta,
               "problems": [{"text": r["text"], "gold": gold_text(r), "delta": deltas(r), "id": r["id"]} for r in prob],
               "dev_ids": [r["id"] for r in dev]}, open(f"{a.out}/prep.json", "w"))
    print("PREP_DONE", len(prob), len(dev), len(meta), len(mods), [n for n, _ in mods][:2])


if __name__ == "__main__":
    main()
