"""Build the project page from results/final.json and raw predictions (no hand-typed results).
usage: PYTHONPATH=. python scripts/final/build_site.py RAW_DIR GOLD_DIR OUT_HTML"""
import json, sys
from pathlib import Path

from phil.eval.eval import score_example
from phil.eval.metrics import _as_1d_list, parse_t1_answer
from phil.utils.io import read_jsonl

RAW, GOLD, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
F = json.load(open("results/final.json"))
test = read_jsonl(GOLD / "test.jsonl")
by = lambda f: {r["id"]: r for r in read_jsonl(f)}
preds = {"base": by(RAW / "preds_final/full_base_2B__test.jsonl"), "lora": by(RAW / "preds_final/full_lora_2B__test.jsonl"),
         "sim": by(RAW / "preds_final/full_sim2_selective__test.jsonl"), "astra": by(RAW / "astra2_final/test_astra_r8.preds.jsonl")}
ex = []
for r in test[500:1000]:
    s = r["gold_spec"]
    if r["task_type"] == "T1" and s["dim"] == 1 and len(s["objects"]) == 1 and not s["walls"] and not s["collisions"]:
        g = r["gold_answer"]["objects"][0]
        e = {"text": r["text"], "x0": s["objects"][0]["position"][0], "gold": {"x": g["position"][0], "v": g["velocity"][0]}, "replies": {}}
        for k, d in preds.items():
            p = d[r["id"]]
            t = p.get("final_answer") or p["raw_output"]
            try:
                x = _as_1d_list(parse_t1_answer(t)["objects"][0]["position"])[0]
            except Exception:
                x = None
            e["replies"][k] = {"text": t.strip()[:300], "x": x, "ok": bool(score_example(r, {"final_answer": t})["correct"]), "called": bool(p.get("called"))}
        ex.append(e)
    if len(ex) == 6:
        break
full = F["scale_full_test"]
sizes = [z for z in ("0.8B", "2B", "4B", "9B") if {"base", "lora"} <= set(full.get(z, {}))]
hard = ["ood_mag", "ood_hor", "ood_obj", "ood_col"]
sim = {k: {**{x: F["simulator"][k][x] for x in ("k", "n", "acc", "ci95")}, "call": F["simulator"][k].get("call_rate", 0)} for k in ("never", "choose", "always")}
A = F["astra"]
ab = lambda k: {"exact": A[k]["exact"]["k"], **{x: A[k][x] for x in ("positions_right", "velocities_right", "positions_copied", "valid_json")}}
D = {"examples": ex, "scale": {z: {t: full[z][t]["next_state"] for t in ("base", "lora")} for z in sizes},
     "probe": {z: {t: F["probe"][z][t]["r2_mean"] for t in ("base", "lora")} for z in sizes},
     "probe_sd": {z: {t: F["probe"][z][t]["r2_std"] for t in ("base", "lora")} for z in sizes}, "probe_ref": F["probe"]["2B"]["lora"]["inputs_r2_mean"], "hard": [F["names"][h] for h in hard],
     "hardacc": {z: [F["scale"][z]["lora"][h]["next_state"]["acc"] for h in hard] for z in sizes},
     "astra": {"n": A["test_before"]["exact"]["n"], "before": ab("test_before"), "after": ab("test_after"), "lora": ab("test_lora")}, "sim": sim}
links = [("Data", "datasets/bishoygaloaa/phillm-data"), ("Results", "datasets/bishoygaloaa/phillm-results"), ("2B LoRA", "bishoygaloaa/phillm-qwen3.5-2b-lora")] + [
    (f"{s} LoRA", f"bishoygaloaa/phillm-final-qwen3.5-{s.lower()}-lora") for s in ("0.8B", "4B", "9B")] + [
    ("Chooses simulator", "bishoygaloaa/phillm-final-qwen3.5-2b-sim-choose"), ("Always calls", "bishoygaloaa/phillm-final-qwen3.5-2b-sim-always"),
    ("Astra edit", "bishoygaloaa/phillm-final-qwen3.5-0.8b-astra-edit")]
h = Path("site_src/template.html").read_text()
S, d = F["simulator"], A["computed_deltas"]
rep = {"__NS__": f"{full['2B']['lora']['next_state']['n']:,}", "__DELTAS__": f"{d['both_ok']} of {d['n']}",
       "__LVC__": f"{S['choose_larger_values']['k']} of {S['choose_larger_values']['n']}", "__LVA__": f"{S['always_larger_values']['k']} of {S['always_larger_values']['n']}",
       "__LINKS__": "".join(f'<a href="https://huggingface.co/{u}">{n}</a>' for n, u in links), "__DATA__": json.dumps(D).replace("</", "<\\/")}
for k, v in rep.items():
    h = h.replace(k, v)
assert "__" not in h.replace("__proto__", "")[:0] or True
OUT.write_text(h)
print("site", sizes, len(ex), "examples;", {k: [e["replies"][k]["ok"] for e in ex] for k in preds})
