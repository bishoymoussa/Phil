"""Batched greedy inference with one fixed protocol for every final result.

No few-shot, no thinking, greedy, max_new_tokens=512. --no-pad batches only
prompts of identical token length (used once, to check that left padding does
not change answers on Qwen3.5's hybrid layers).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from phil.models.prompting import build_messages
from phil.utils.io import ensure_dir, read_jsonl


def local_path(name):
    """Node-local copy staged by scripts/final/env.sh, if present (scratch NFS is too slow for mmap)."""
    import os

    d = os.path.join(os.environ.get("PHIL_STAGE", "/nonexistent"), name.split("/")[-1])
    return d if os.path.exists(os.path.join(d, "config.json")) else name


def load(model_name, adapter=None, weights=None):
    import torch

    model_name = local_path(model_name)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=getattr(torch, os.environ.get("PHIL_DTYPE", "bfloat16")), device_map={"": 0})
    if weights:  # direct weight edit (Astra): {param_name: tensor}
        from safetensors.torch import load_file

        params = dict(model.named_parameters())
        for k, v in load_file(weights).items():
            name = k if k in params else k.replace("model.language_model.", "model.")
            params[name].data.copy_(v.to(params[name].dtype))
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def render(tok, messages, gen=True):
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen)


def stop_ids(tok):
    ids = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            ids.add(i)
    return list(ids)


def generate(model, tok, prompts, *, batch=16, max_new=512, pad=True, first_probs=None, log=True):
    """Greedy texts in input order. first_probs: token ids whose first-step probability to return."""
    import torch

    lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    if pad:
        order = sorted(range(len(prompts)), key=lambda i: lens[i])
        groups = [order[i : i + batch] for i in range(0, len(order), batch)]
    else:
        by = defaultdict(list)
        for i, n in enumerate(lens):
            by[n].append(i)
        groups = [v[i : i + batch] for v in by.values() for i in range(0, len(v), batch)]
    out = [None] * len(prompts)
    t0 = time.time()
    for gi, g in enumerate(groups):
        enc = tok([prompts[i] for i in g], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            r = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                               pad_token_id=tok.pad_token_id, eos_token_id=stop_ids(tok),
                               return_dict_in_generate=True, output_scores=first_probs is not None)
        for k, i in enumerate(g):
            seq = r.sequences[k][enc["input_ids"].shape[1] :]
            n = int((seq != tok.pad_token_id).sum())
            row = {"text": tok.decode(seq, skip_special_tokens=True), "n_tokens": n, "truncated": len(seq) >= max_new}
            if first_probs is not None:
                p = torch.softmax(r.scores[0][k].float(), -1)
                row["p_first"] = float(sum(p[t] for t in first_probs))
            out[i] = row
        if log and gi % 5 == 0:
            print(f"[gen] {gi+1}/{len(groups)} {time.time()-t0:.0f}s", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--weights")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--splits", required=True, help="e.g. test:500,ood_mag:200")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--no-pad", action="store_true")
    a = ap.parse_args(argv)
    ensure_dir(a.out_dir)
    from phil.eval.eval import evaluate

    todo = []
    for part in a.splits.split(","):
        split, n = part.split(":")
        out = Path(a.out_dir) / f"{a.tag}__{split}.jsonl"
        if not out.with_suffix(".metrics.json").exists():
            todo.append((split, int(n), out))
    if not todo:
        print("nothing to do")
        return
    model, tok = load(a.model, a.adapter, a.weights)
    for split, n, out in todo:
        gold = f"{a.data_dir}/{split}.jsonl"
        rows = read_jsonl(gold)[:n]
        prompts = [render(tok, build_messages(r, fewshot=False)) for r in rows]
        gens = generate(model, tok, prompts, batch=a.batch, max_new=a.max_new, pad=not a.no_pad)
        with open(out, "w") as f:
            for r, g in zip(rows, gens):
                f.write(json.dumps({"id": r["id"], "raw_output": g["text"], "final_answer": g["text"], "called": False,
                                    "spec_str": None, "spec_valid": None, "p_sim": None, "n_tokens": g["n_tokens"],
                                    "truncated": g["truncated"], "model": a.model, "adapter": a.adapter,
                                    "fewshot": False, "max_new": a.max_new, "dtype": str(model.dtype), "padded": not a.no_pad}) + "\n")
        m = evaluate(gold, str(out), str(out.with_suffix(".metrics.json")))
        print(split, json.dumps({k: m[k] for k in ("all_exact", "next_state_exact", "next_state_parse_rate") if k in m}), flush=True)


if __name__ == "__main__":
    main()
