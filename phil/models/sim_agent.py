"""Choose-simulator agent (final). Fixes three midterm bugs in agent.py:
same system prompt for CALL and ANSWER rows, specs rounded to what the prompt
shows (4 significant figures, SI), and no 96-token cap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phil.models.agent import build_observation_message, run_sim_safe
from phil.models.infer_batched import generate, load, render
from phil.models.prompting import SYSTEM_AGENT
from phil.sim.simulator import run
from phil.sim.spec import extract_sim_block
from phil.utils.io import ensure_dir, read_jsonl

KEEP = ("dim", "dt", "horizon", "objects", "walls", "collisions")


def sig4(x):
    if isinstance(x, bool) or x is None or isinstance(x, (str, int)):
        return x
    if isinstance(x, float):
        return float(f"{x:.4g}")
    if isinstance(x, dict):
        return {k: sig4(v) for k, v in x.items()}
    return [sig4(v) for v in x]


def short_spec(ex):
    s = {k: ex["gold_spec"][k] for k in KEEP if ex["gold_spec"].get(k) is not None}
    s["objects"] = [{k: o[k] for k in ("id", "mass", "position", "velocity", "force")} for o in s["objects"]]
    return sig4(s)


def prompt_msgs(ex):
    return [{"role": "system", "content": SYSTEM_AGENT + " /no_think"}, {"role": "user", "content": ex["text"]}]


def answer_text(ex):
    a = ex["gold_answer"]
    if ex["task_type"] == "T1":
        return json.dumps(a, separators=(",", ":"))
    return f"{float(a):.6g}" if ex["task_type"] == "T2" else str(a)


def sft_row(ex, call):
    m = prompt_msgs(ex)
    if not call:
        return [{"id": ex["id"], "messages": m + [{"role": "assistant", "content": answer_text(ex)}]}]
    spec = short_spec(ex)
    res = run(spec)
    final = json.dumps({"objects": [{"id": o["id"], "position": sig4(list(map(float, o["position"]))),
                                     "velocity": sig4(list(map(float, o["velocity"])))} for o in res["objects"]]},
                       separators=(",", ":"))
    block = "<sim>" + json.dumps(spec, separators=(",", ":")) + "</sim>"
    # Qwen's template adds the empty think block only to the LAST assistant turn, so the call must be
    # trained as a last turn of its own; otherwise it never matches the inference prompt.
    first = {"id": ex["id"], "messages": m + [{"role": "assistant", "content": block}]}
    second = {"id": ex["id"], "messages": m + [{"role": "assistant", "content": block},
              {"role": "user", "content": build_observation_message(res)}, {"role": "assistant", "content": final}]}
    return [first, second]


def cmd_sft(a):
    """Next-state rows only: T2 hides a value and T3 is yes/no, so neither is a simulator call."""
    from phil.eval.eval import score_example

    gold = {r["id"]: r for r in read_jsonl(a.gold)}
    sel, alw, nc = [], [], 0
    for pr in read_jsonl(a.pred):
        ex = gold[pr["id"]]
        if ex["task_type"] != "T1":
            continue
        ok = score_example(ex, pr)["correct"]
        nc += not ok
        sel.append(sft_row(ex, call=not ok))
        alw.append(sft_row(ex, call=True))  # one list of rows per problem
    ensure_dir(a.out_dir)
    for name, rows in (("selective", sel), ("always", alw)):
        for part, probs in (("train", rows[:-150]), ("dev", rows[-150:])):  # split by problem
            rr = [r for p in probs for r in p]
            with open(f"{a.out_dir}/{name}_{part}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rr)
    print(f"rows={len(sel)} call={nc}")


def cmd_infer(a):
    """mode: choose (model decides) | force (reply prefixed with <sim>)."""
    from phil.eval.eval import evaluate

    ensure_dir(a.out_dir)
    model, tok = load(a.model, a.adapter)
    sim_first = [tok.encode("<sim>", add_special_tokens=False)[0]]
    for part in a.splits.split(","):
        split, n = part.split(":")
        gold = f"{a.data_dir}/{split}.jsonl"
        rows = [r for r in read_jsonl(gold)[: int(n)] if r["task_type"] == "T1"]  # same problems as the scale eval
        pre = "<sim>" if a.mode == "force" else ""
        base = [render(tok, prompt_msgs(r)) for r in rows]
        g1 = generate(model, tok, [b + pre for b in base], batch=a.batch, first_probs=sim_first)
        recs, second = [], []
        for r, g in zip(rows, g1):
            text = pre + g["text"]
            block = extract_sim_block(text)
            rec = {"id": r["id"], "raw_output": text, "final_answer": text, "called": text.lstrip().startswith("<sim>"),
                   "spec_str": block, "spec_valid": None, "p_sim": g["p_first"] if a.mode == "choose" else 1.0,
                   "n_tokens": g["n_tokens"], "spec_exact": None}
            if rec["called"]:
                ok, res, err = run_sim_safe(block or text)
                rec.update(spec_valid=ok, error=err)
                if ok:
                    rec["spec_exact"] = sig4(json.loads(block)).get("objects") == short_spec(r)["objects"]
                    second.append((len(recs), prompt_msgs(r) + [{"role": "assistant", "content": f"<sim>{block}</sim>"},
                                   {"role": "user", "content": build_observation_message(res)}]))
            recs.append(rec)
        if second:
            g2 = generate(model, tok, [render(tok, m) for _, m in second], batch=a.batch)
            for (i, _), g in zip(second, g2):
                recs[i]["final_answer"] = g["text"]
                recs[i]["raw_output"] += "\n" + g["text"]
                recs[i]["n_tokens"] += g["n_tokens"]
        out = Path(a.out_dir) / f"{a.tag}__{split}.jsonl"
        with open(out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        m = evaluate(gold, str(out), str(out.with_suffix(".metrics.json")))
        print(split, m["accuracy"], "call", m["call_rate"], "spec_err", m["spec_error_rate"], m.get("auroc_call_vs_error"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sft")
    for x in ("gold", "pred", "out-dir"):
        s.add_argument("--" + x, required=True)
    i = sub.add_parser("infer")
    for x in ("model", "data-dir", "splits", "tag", "out-dir"):
        i.add_argument("--" + x, required=True)
    i.add_argument("--adapter")
    i.add_argument("--mode", choices=["choose", "force"], default="choose")
    i.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    {"sft": cmd_sft, "infer": cmd_infer}[a.cmd](a)


if __name__ == "__main__":
    main()
