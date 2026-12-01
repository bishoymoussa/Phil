"""Build results/final.json from raw predictions (rescored here, not copied from logs).
usage: PYTHONPATH=. python scripts/final/aggregate.py RAW_DIR GOLD_DIR ASTRA_COMPUTE_JSON LEDGER"""
import json, math, sys
from pathlib import Path

from phil.eval.eval import score_example
from phil.eval.metrics import auroc
from phil.utils.io import read_jsonl

RAW, GOLD = Path(sys.argv[1]), Path(sys.argv[2])
NAMES = {"test": "test set", "ood_mag": "test set: larger values", "ood_hor": "test set: longer rollouts",
         "ood_obj": "test set: more objects", "ood_col": "test set: more collisions"}
G = {}


def gold(split):
    if split not in G:
        G[split] = {r["id"]: r for r in read_jsonl(GOLD / f"{split}.jsonl")}
    return G[split]


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0, c - h), 4), round(min(1, c + h), 4)]


def rate(k, n):
    return {"k": int(k), "n": int(n), "acc": round(k / n, 4), "ci95": wilson(k, n)}


def scores(tag, split):
    f = RAW / "preds_final" / f"{tag}__{split}.jsonl"
    if not f.exists():
        return None
    g = gold(split)
    return {r["id"]: (score_example(g[r["id"]], r), r) for r in read_jsonl(f)}


def summary(tag, split):
    s = scores(tag, split)
    if not s:
        return None
    t1 = [x for x, _ in s.values() if x["task_type"] == "T1"]
    pm = sorted(x["pos_mae"] for x in t1 if x.get("parsed"))
    return {"next_state": rate(sum(x["correct"] for x in t1), len(t1)), "all": rate(sum(x["correct"] for x, _ in s.values()), len(s)),
            "parse_rate": round(sum(bool(x.get("parsed")) for x in t1) / len(t1), 4),
            "pos_err_mean": round(sum(pm) / len(pm), 3) if pm else None, "pos_err_median": round(pm[len(pm) // 2], 3) if pm else None}


out = {"names": NAMES, "scale": {}, "probe": {}, "train": {}}
for size in ("0.8B", "2B", "4B", "9B"):
    for t in ("base", "lora"):
        for sp in NAMES:
            r = summary(f"{t}_{size}", sp)
            if r:
                out["scale"].setdefault(size, {}).setdefault(t, {})[sp] = r
        p = RAW / "probes_final" / f"{t}_{size}" / "probe.json"
        if p.exists():
            d = json.load(open(p))
            out["probe"].setdefault(size, {})[t] = {k: round(d["momentum"][k], 3) for k in ("r2_mean", "r2_std", "inputs_r2_mean")}
    m = RAW / "ckpt_final" / f"{size.lower()}-lora" / "train_metrics.json"
    if m.exists():
        d = json.load(open(m))
        out["train"][size] = {k: d[k] for k in ("n_train", "lr", "epochs", "lora_r")}

FULL = {}
for size in ("0.8B", "2B", "4B", "9B"):
    for t in ("base", "lora"):
        r = summary(f"full_{t}_{size}", "test")
        if r and r["all"]["n"] == 2000:
            FULL.setdefault(size, {})[t] = r
out["scale_full_test"] = FULL  # headline: the whole 2,000-problem test set

never = scores("full_lora_2B", "test")
sim = {"never": FULL["2B"]["lora"]["next_state"]}
for k, tag in (("choose", "sim2_selective"), ("always", "sim2_always")):
    s = scores("full_" + tag, "test")
    if s:
        c = [i for i, (_, r) in s.items() if r["called"]]
        nc = [i for i in s if i not in set(c)]
        sim[k] = rate(sum(x["correct"] for x, _ in s.values()), len(s))
        sim[k].update(call_rate=round(len(c) / len(s), 4), spec_valid=round(sum(bool(s[i][1]["spec_valid"]) for i in c) / max(1, len(c)), 4),
                      lora_alone_when_called=rate(sum(never[i][0]["correct"] for i in c), len(c)),
                      lora_alone_when_not_called=rate(sum(never[i][0]["correct"] for i in nc), len(nc)) if nc else None)
        if k == "choose":
            # does p(call) rank the problems LoRA alone gets wrong?
            sim[k]["auroc_p_call_vs_lora_error"] = round(auroc([r["p_sim"] for _, r in s.values()], [0 if never[i][0]["correct"] else 1 for i in s]), 3)
    sm = scores(tag, "ood_mag")
    if sm:
        sim[k + "_larger_values"] = rate(sum(x["correct"] for x, _ in sm.values()), len(sm))
sim["oracle_choice"] = {"call_rate": round(1 - sim["never"]["acc"], 4), "note": "call only where LoRA alone is wrong"}
if "always" in sim:
    a = scores("full_sim2_always", "test")
    ok = sum((never[i][0]["correct"]) or a[i][0]["correct"] for i in a)
    sim["oracle_choice"].update(rate(ok, len(a)))
out["simulator"] = sim

rd = lambda f: json.load(open(RAW / "astra2_final" / f))
pick = ("exact", "positions_right", "velocities_right", "positions_copied", "valid_json")
A = {"computed_deltas": json.load(open(sys.argv[3])), "cost_usd_total": round(sum(json.loads(l)["cost"] for l in open(sys.argv[4])), 4),
     "dev_rounds": {r: {k: rd(f"r{r}.json")[k] for k in pick} for r in range(1, 11) if (RAW / "astra2_final" / f"r{r}.json").exists()},
     "dev_base": {k: rd("base.json")[k] for k in pick}, "selected_round": 8, "harness_lost_then_rerun": [1, 2, 4, 6], "replacement_rounds": [7, 8, 9, 10],
     "test_rows": "500:1000"}
for n, f in (("before", "test_base.json"), ("after", "test_astra_r8.json"), ("lora", "test_lora.json")):
    d = rd(f)
    A["test_" + n] = {"exact": rate(d["exact"], d["n"])} | {k: d[k] for k in pick[1:]}
first = {"test_after_first500": summary("astra_r3", "test"), "control_random": summary("astra_ctl_random", "test"),
         "control_shuffled_targets": summary("astra_ctl_shuffle", "test"), "rounds": {}}
for n in ("base", "r1", "r2", "r3", "r4", "r5"):
    f = RAW / "astra_final" / f"{n}.score.json"
    if f.exists():
        d = json.load(open(f))
        first["rounds"][n] = {k: rate(round(d[k]["exact"]["acc"] * d[k]["n"]), d[k]["n"]) for k in ("train40", "dev50")}
A["appendix_first_recipe"] = first
out["astra"] = A
Path("results").mkdir(exist_ok=True)
json.dump(out, open("results/final.json", "w"), indent=1)
print(json.dumps({"scale": {s: {t: v[t]["test"]["next_state"]["acc"] for t in v} for s, v in out["scale"].items()}, "sim": {k: v.get("acc") for k, v in sim.items()},
                  "auroc": sim.get("choose", {}).get("auroc_p_call_vs_lora_error"), "probe": out["probe"], "full": {z: {t: v[t]["next_state"] for t in v} for z, v in FULL.items()}, "astra": {k: A[k] for k in ("test_before", "test_after", "test_lora")}}, indent=0))
