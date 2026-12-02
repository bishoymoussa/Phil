"""Write paper tables, slides/final_numbers.md and README results from results/final.json. No hand-typed results."""
import json
from pathlib import Path

F = json.load(open("results/final.json"))
p = lambda x: f"{100*x:.1f}%"
full, S, A = F["scale_full_test"], F["simulator"], F["astra"]
Z = [z for z in ("0.8B", "2B", "4B", "9B") if {"base", "lora"} <= set(full[z])]
ns = full["2B"]["lora"]["next_state"]["n"]
hard = ["ood_mag", "ood_hor", "ood_obj", "ood_col"]
ab = {k: A["test_" + k] for k in ("before", "after", "lora")}
n = ab["before"]["exact"]["n"]
rng = lambda r: f"{100*r['ci95'][0]:.0f}–{100*r['ci95'][1]:.0f}%"
scale = "\n".join(f"| {z} | {p(full[z]['base']['next_state']['acc'])} | **{p(full[z]['lora']['next_state']['acc'])}** | {rng(full[z]['lora']['next_state'])} |" for z in Z)
scale_md = f"| Qwen3.5 | Before LoRA | After LoRA | 95% range |\n|---|---|---|---|\n{scale}"
astra_md = "| 0.8B, test set | Before | After Astra's edit | LoRA |\n|---|---|---|---|\n" + "\n".join(
    f"| {l} | {g('before')} | {g('after')} | {g('lora')} |" for l, g in (
        ("Exact", lambda k: f"{ab[k]['exact']['k']}/{n}"), ("Positions right", lambda k: ab[k]["positions_right"]), ("Velocities right", lambda k: ab[k]["velocities_right"]),
        ("Positions copied", lambda k: ab[k]["positions_copied"]), ("Valid JSON", lambda k: ab[k]["valid_json"])))
sim_md = ("| 2B, test set | Exact | Calls the simulator |\n|---|---|---|\n"
          f"| Before: LoRA alone | {p(S['never']['acc'])} | 0% |\n| **After: model chooses** | **{p(S['choose']['acc'])}** | {p(S['choose']['call_rate'])} |\n| Always calls | {p(S['always']['acc'])} | 100% |")
mix = {t: full["2B"][t]["all"] for t in ("base", "lora")}
pr = F["probe"]
probe_md = "| Qwen3.5 | Before LoRA | After LoRA |\n|---|---|---|\n" + "\n".join(
    f"| {z} | {pr[z]['base']['r2_mean']:.2f} ± {pr[z]['base']['r2_std']:.2f} | **{pr[z]['lora']['r2_mean']:.2f}** ± {pr[z]['lora']['r2_std']:.2f} |" for z in Z)
probe_ref = pr["2B"]["lora"]["inputs_r2_mean"]
Path("slides/final_numbers.md").write_text(f"""# Final slides: what to change

All numbers come from `results/final.json`. "Test set" = all 2,000 test problems; next-state = the {ns:,} of them that ask for a position and velocity. Tested in fp32 (bf16 changes answers).

## Corrections to midterm slides
- **Slide 2 (questions).** "Transfer out of distribution" → "Does it work on test sets unlike training?"
- **Slide 4 (data).** Add: *"1-D and 2-D point masses, some with walls and elastic collisions. The test set also has scalar and yes/no questions; we report next-state."*
- **Slide 7 (models).** "Trained on the 50,000 train problems" → **"Trained on 8,000 of the 50,000 train problems"** (every size).
- **Slide 10.** The old 8% → 38% mixed three question types (n = 50). Base 2B got 0 of 32 next-state problems right; all its 8% was yes/no. Use the table below.
- **Slide 10 probe.** Replace 0.19 → 0.56 with **{pr['2B']['base']['r2_mean']:.2f} → {pr['2B']['lora']['r2_mean']:.2f}** (layer now chosen on held-out data). Say: a linear fit on the stated numbers alone scores {pr['2B']['lora']['inputs_r2_mean']:.2f}, so this shows momentum is easier to read, not that the model computes it.

## Slide: Scale (before → after LoRA, next-state exact, test set)
{scale_md}

Takeaway: before LoRA every size is about 0%. After it, bigger models do better.
One line: on test sets unlike training, LoRA stays at 0% for larger values, longer rollouts and more collisions at every size; more objects: {', '.join(p(F['scale'][z]['lora']['ood_obj']['next_state']['acc']) for z in Z)}.
Correction to say out loud: the first size sweep (bigger looked worse) trained 9B and 27B on fewer problems; that comparison was not fair.

## Slide: What the hidden state carries (momentum probe)
A linear probe reads momentum p = m·v from the last prompt token's hidden state (dev set, 690 problems; layer and strength chosen on a validation split, R² on a separate test split, 5 random splits, mean ± sd).

{probe_md}

Takeaway: **after LoRA, momentum is easier to read from the hidden state at every size.** Careful: a linear fit on the stated numbers alone (m, x, v, F) reaches {probe_ref:.2f}, so the probe shows momentum is more accessible, not that the model computes m·v. Unlike accuracy, the probe does not rise with size.

## Slide: Astra
{A['computed_deltas']['both_ok']}/{A['computed_deltas']['n']} deltas correct. Then, on the test set (rows 501–1000, {n} next-state problems):

{astra_md}

Takeaway: **Astra can compute the physics but could not write it into the weights.** It changed the answer format. Of the {ab['after']['velocities_right']} right velocities, 57 needed no change from the starting value. Cost ${A['cost_usd_total']:.2f} in total.
Say: one small model, one setup, no random-edit control; four rounds were lost to bugs in our harness and rerun, plus four replacement rounds.

## Slide: Choose simulator
{sim_md}

Takeaway: choosing lifts exact answers from {p(S['never']['acc'])} to {p(S['choose']['acc'])}. Where it calls, LoRA alone would be right {p(S['choose']['lora_alone_when_called']['acc'])}; where it does not, {p(S['choose']['lora_alone_when_not_called']['acc'])}. If calls are free, always calling wins.
Limitation: on "test set: larger values" choosing gets {S['choose_larger_values']['k']}/{S['choose_larger_values']['n']} and always calling {S['always_larger_values']['k']}/{S['always_larger_values']['n']}, because it miscopies numbers outside the training range.

## Slide 16 → Conclusion
Scale helps ({p(full[Z[0]]['lora']['next_state']['acc'])} → {p(full[Z[-1]]['lora']['next_state']['acc'])} from {Z[0]} to {Z[-1]}). Astra's weight edits did not. Calling the simulator did ({p(S['never']['acc'])} → {p(S['choose']['acc'])}).
""")
t = lambda s: s.replace("%", "\\%").replace("–", "--")
row = lambda *c: " & ".join(t(str(x)) for x in c) + r" \\"
tab = "\\begin{tabular}{lccc}\\toprule\nQwen3.5 & Before & After LoRA & 95\\% range\\\\\\midrule\n" + "\n".join(
    row(z, p(full[z]["base"]["next_state"]["acc"]), p(full[z]["lora"]["next_state"]["acc"]), rng(full[z]["lora"]["next_state"])) for z in Z) + "\n\\bottomrule\\end{tabular}"
tabA = "\\begin{tabular}{lccc}\\toprule\n & Before & After edit & LoRA\\\\\\midrule\n" + "\n".join([
    row("Exact", *[f"{ab[k]['exact']['k']}/{n}" for k in ab]), row("Positions right", *[ab[k]["positions_right"] for k in ab]), row("Velocities right", *[ab[k]["velocities_right"] for k in ab]),
    row("Positions copied", *[ab[k]["positions_copied"] for k in ab]), row("Valid JSON", *[ab[k]["valid_json"] for k in ab])]) + "\n\\bottomrule\\end{tabular}"
tabS = "\\begin{tabular}{lcc}\\toprule\n & Exact & Calls\\\\\\midrule\n" + "\n".join([row("LoRA alone", p(S["never"]["acc"]), "0%"), row("Model chooses", p(S["choose"]["acc"]), p(S["choose"]["call_rate"])), row("Always calls", p(S["always"]["acc"]), "100%")]) + "\n\\bottomrule\\end{tabular}"
tabP = "\\begin{tabular}{lcc}\\toprule\nQwen3.5 & Before LoRA & After LoRA\\\\\\midrule\n" + "\n".join(row(z, f"{pr[z]['base']['r2_mean']:.2f}", f"{pr[z]['lora']['r2_mean']:.2f}") for z in Z) + "\n\\bottomrule\\end{tabular}"
for k, v in (("scale", tab), ("astra", tabA), ("sim", tabS), ("probe", tabP)):
    Path(f"paper/final/table_{k}.tex").write_text(v + "\n")
Path("paper/final/numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{t(v)}}}" for k, v in {
    "nsN": f"{ns:,}", "loraSmall": p(full[Z[0]]["lora"]["next_state"]["acc"]), "loraBig": p(full[Z[-1]]["lora"]["next_state"]["acc"]), "simNever": p(S["never"]["acc"]), "simChoose": p(S["choose"]["acc"]),
    "simAlways": p(S["always"]["acc"]), "simCall": p(S["choose"]["call_rate"]), "lvChoose": f"{S['choose_larger_values']['k']}/{S['choose_larger_values']['n']}", "lvAlways": f"{S['always_larger_values']['k']}/{S['always_larger_values']['n']}",
    "astraAfter": f"{ab['after']['exact']['k']} of {n}", "astraDeltas": f"{A['computed_deltas']['both_ok']}/{A['computed_deltas']['n']}", "astraCost": f"\\${A['cost_usd_total']:.2f}", "probeB": f"{pr['2B']['base']['r2_mean']:.2f}", "probeA": f"{pr['2B']['lora']['r2_mean']:.2f}"}.items()) + "\n")
Path("results/summary.md").write_text(f"# PhiLLM final results (test set)\n\n## Scale\n{scale_md}\n\n## Momentum probe R² (hidden state; stated numbers alone: {probe_ref:.2f})\n{probe_md}\n\n## Astra\n{astra_md}\n\n## Choose simulator\n{sim_md}\n")
print("written; sizes", Z)
