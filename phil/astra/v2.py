"""Final Astra attempt. Subcommands: problems (CPU), score (GPU), ask (Journey, API)."""
import argparse, json, os, re, statistics
from pathlib import Path

ROUNDS = 10  # 6 planned + 4 replacements for rounds lost to harness bugs (approved before they ran)


def facts(r):
    s = r["gold_spec"]
    return {"dt": s["dt"], "steps": s["horizon"], "objects": [{k: o[k] for k in ("id", "mass", "position", "velocity", "force")} for o in s["objects"]],
            "walls": s["walls"], "collisions": s["collisions"]}


def problems(a):
    from phil.models.prompting import build_messages
    from phil.models.sim_agent import sig4
    from phil.utils.io import read_jsonl
    from transformers import AutoTokenizer
    from phil.models.infer_batched import local_path, render

    tok = AutoTokenizer.from_pretrained(local_path("Qwen/Qwen3.5-0.8B"))
    tr = [r for r in read_jsonl(f"{a.data_dir}/train.jsonl")[:8000] if r["task_type"] == "T1"][:400]
    dv = [r for r in read_jsonl(f"{a.data_dir}/dev.jsonl") if r["task_type"] == "T1"][:100]
    te = read_jsonl(f"{a.data_dir}/test.jsonl")
    assert not {r["param_hash"] for r in te} & {r["param_hash"] for r in tr + dv}, "leak"
    g = lambda r: json.dumps({"objects": [{"id": o["id"], "position": sig4(list(map(float, o["position"]))), "velocity": sig4(list(map(float, o["velocity"])))}
                                          for o in r["gold_answer"]["objects"]]}, separators=(",", ":"))
    rows = []
    for r in tr:
        d = [{"id": o["id"], "dx": [b - c for b, c in zip(p["position"], o["position"])], "dv": [b - c for b, c in zip(p["velocity"], o["velocity"])]}
             for o, p in zip(r["gold_spec"]["objects"], r["gold_answer"]["objects"])]
        rows.append({"prompt": render(tok, build_messages(r, fewshot=False)), "gold": g(r), "facts": facts(r), "delta": d})
    json.dump({"train": rows, "dev_ids": [r["id"] for r in dv], "example": tr[0]["text"], "example_gold": g(tr[0])}, open(a.out, "w"))
    print("PROBLEMS", len(rows), len(dv))


def score(a):
    from phil.eval.eval import score_example
    from phil.eval.metrics import _as_1d_list, parse_t1_answer
    from phil.models.infer_batched import generate, load, render
    from phil.models.prompting import build_messages
    from phil.utils.io import read_jsonl

    if a.test_rows:
        lo, hi = map(int, a.test_rows.split(":"))
        rows = [r for r in read_jsonl(f"{a.data_dir}/test.jsonl")[lo:hi] if r["task_type"] == "T1"]
    else:
        want = set(json.load(open(a.problems))["dev_ids"])
        rows = [r for r in read_jsonl(f"{a.data_dir}/dev.jsonl") if r["id"] in want]
    model, tok = load("Qwen/Qwen3.5-0.8B", adapter=a.adapter, weights=a.weights)
    out = generate(model, tok, [render(tok, build_messages(r, fewshot=False)) for r in rows], batch=32, max_new=512 if a.test_rows else 256, log=False)
    c = dict(exact=0, positions_right=0, velocities_right=0, positions_copied=0, valid_json=0)
    close = lambda x, y: abs(x - y) <= max(0.05 * abs(y), 1e-3)
    preds = []
    for r, o in zip(rows, out):
        try:
            c["exact"] += score_example(r, {"final_answer": o["text"]})["correct"]
        except Exception:  # malformed reply: wrong
            pass
        preds.append({"id": r["id"], "raw_output": o["text"]})
        p = parse_t1_answer(o["text"])
        try:
            m = {x["id"]: x for x in p["objects"]}
            S = {x["id"]: x for x in r["gold_spec"]["objects"]}
            A = {x["id"]: x for x in r["gold_answer"]["objects"]}
            ok = lambda f, ref: set(m) == set(ref) and all(len(_as_1d_list(m[k][f])) == len(ref[k][f]) and all(map(close, _as_1d_list(m[k][f]), ref[k][f])) for k in ref)
            c["positions_right"] += ok("position", A)
            c["velocities_right"] += ok("velocity", A)
            c["positions_copied"] += ok("position", S)
            c["valid_json"] += 1
        except Exception:
            pass
    res = {"n": len(rows), **c, "samples": [{"gold": json.dumps(r["gold_answer"])[:160], "reply": o["text"][:160]} for r, o in list(zip(rows, out))[:4]]}
    json.dump(res, open(a.out, "w"), indent=1)
    with open(str(a.out).replace(".json", ".preds.jsonl"), "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in preds)
    print("SCORE_DONE", {k: v for k, v in res.items() if k != "samples"})


PROMPT = """TASK. Edit the weights of Qwen3.5-0.8B so that it predicts the next state of small point-mass systems. No gradients and no optimizer; you may run the model and read its activations as often as the budget allows, and edit any 2-D weight (attention, MLP or gated-delta projections) except the embedding.

WHAT IT MUST DO. Example prompt:
{example}
Correct reply: {gold}
The physics: n Euler steps of size dt, each x' = x + v*dt (old v), v' = v + (F/m)*dt; objects may bounce elastically off walls and each other. Prompts mix m/cm, kg/g, m/s / cm/s; replies are SI. A reply is exact when every number is within 5%.

WHAT IT DOES NOW. {base}
A LoRA trained with gradients on 8,000 such problems reaches about 40% exact, so these weights can represent much of the skill.

YOUR BLOCK runs on one GPU with the model loaded (float32). Available: torch, and
 TRAIN: 400 problems, each {{prompt, gold (reply text), facts (dt, steps, objects, walls, collisions in SI), delta (dx, dv per object)}}
 names() -> {{weight name: shape}}; get(name); original(name); set_weight(name, W)
 run(problems, max_new=96) -> greedy replies with the current weights
 trace(problem, text=None, inputs_of=[weight names]) -> {{ids, prompt_len, logits, hidden (residual per layer), inputs (input vectors of those weights)}}, teacher-forced on the gold reply or your text
 token(str) -> ids; text_of(ids); unembed() -> embedding matrix (tied output head)
Budget per round: 6000 prompts through the model and 15 minutes. Allowed imports: torch, math, numpy, re, json, random, itertools, collections, time. Every round starts from the original weights; the weights at the end of the block are the edit. If the block raises an error, weights set before it are kept, so call set_weight only with what you want kept. Choose the method yourself. Measure your edit on TRAIN problems you did not fit, and keep it only if it helps.

SCORING. After each round we run 100 unseen dev problems and report exact, positions_right, velocities_right, positions_copied (still copying the question) and valid_json. The best round on dev (exact first) is tested once. You have {rounds} rounds.
"""


def extract(reply):
    """From the opening fence to the LAST closing fence (a block may contain ``` inside a string)."""
    i = reply.find("```python")
    j = reply.rfind("```")
    return reply[i + len("```python") : j].strip() + "\n" if i >= 0 and j > i else "raise RuntimeError('no python block in reply')"


def ask(a):
    from phil.astra.ask import call

    P = json.load(open(a.problems))
    out = Path(a.out)
    base = json.load(open(out / "base.json"))
    t = PROMPT.format(example=P["example"], gold=P["example_gold"], rounds=ROUNDS, base="On the 100 dev problems: " + json.dumps(base))
    S = {r: json.load(open(out / f"r{r}.json")) for r in range(1, a.round) if (out / f"r{r}.json").exists()}
    key = lambda r: (S[r]["exact"], S[r]["positions_right"] + S[r]["velocities_right"], -r)
    best = max(S, key=key) if S else None
    show = {best, a.round - 1, a.round - 2}  # full code for the best and the two latest rounds; scores for all
    if a.round > 6:
        t += ("\nNOTE: rounds 1, 2, 4 and 6 first failed because of bugs in our harness, not your code. They were rerun unchanged and their true "
              "results are below; four replacement rounds (7-10) were added. type(e).__name__ and set_grad_enabled(False) are allowed.\n")
    for r in range(1, a.round):
        t += f"\n\n=== ROUND {r}" + (" (best on dev so far)" if r == best else "")
        if r in show:
            t += f": YOUR BLOCK ===\n{(out / f'r{r}.py').read_text()}"
        t += f"\n=== OUTPUT (tail) ===\n{(out / f'r{r}.kernel.txt').read_text()[-(3000 if r in show else 600):]}\n=== DEV SCORE ===\n"
        t += json.dumps(S[r] if r in show else {k: v for k, v in S[r].items() if k != "samples"}) if r in S else "no edit was produced"
    t += f"\n\nThis is round {a.round} of {ROUNDS}. Reply with one ```python block and nothing after it. Printed output (short!) is shown to you next round."
    (out / f"r{a.round}.prompt.txt").write_text(t)
    reply = call(t, a.ledger, "high")
    (out / f"r{a.round}.raw.txt").write_text(reply)
    (out / f"r{a.round}.py").write_text(extract(reply))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["problems", "score", "ask"])
    for x in ("data-dir", "out", "problems", "weights", "adapter", "test-rows", "ledger"):
        ap.add_argument("--" + x)
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    {"problems": problems, "score": score, "ask": ask}[a.cmd](a)
