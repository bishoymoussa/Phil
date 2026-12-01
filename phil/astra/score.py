"""GPU: score one edit on the 40 embedded train problems and 50 dev problems."""
import argparse, json
from pathlib import Path

from phil.eval.eval import aggregate, score_example
from phil.models.infer_batched import generate, load, render
from phil.models.prompting import build_messages
from phil.utils.io import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = json.load(open(f"{a.prep}/prep.json"))
    want = {"train40": {p["id"] for p in P["problems"]}, "dev50": set(P["dev_ids"])}
    src = {"train40": read_jsonl(f"{a.data_dir}/train.jsonl")[:8000], "dev50": read_jsonl(f"{a.data_dir}/dev.jsonl")}
    model, tok = load("Qwen/Qwen3.5-0.8B", weights=a.weights)
    res = {}
    for k in want:
        rows = [r for r in src[k] if r["id"] in want[k]]
        g = generate(model, tok, [render(tok, build_messages(r, fewshot=False)) for r in rows], max_new=256, log=False)
        sc = [score_example(r, {"final_answer": x["text"], "n_tokens": x["n_tokens"]}) for r, x in zip(rows, g)]
        m = aggregate(sc)
        res[k] = {"n": len(rows), "exact": m["next_state_exact"], "parse_rate": m["next_state_parse_rate"],
                  "pos_mae_median": m["next_state_pos_mae_median"], "samples": [x["text"][:160] for x in g[:4]]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("SCORE_DONE", {k: (v["exact"]["acc"], v["parse_rate"]) for k, v in res.items()})


if __name__ == "__main__":
    main()
