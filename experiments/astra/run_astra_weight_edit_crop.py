"""Second completion: 64-d crop of the same real head, after the full listing was refused.

Appends to the raw reply log. Does not send the 2048-d dump again.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "astra_full", "/mnt/work/galoaa/phillm/logs/run_astra_weight_edit.py"
)
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)

WORK = full.WORK
MODEL_ID = full.MODEL_ID
K = 64


def log(msg: str) -> None:
    print(msg, flush=True)


def crop_indices(coef: np.ndarray) -> np.ndarray:
    score = np.abs(coef).sum(axis=0)
    chosen = np.argsort(-score)[:K]
    return np.sort(chosen.astype(np.int64))


def slice_head(head: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "coef": head["coef"][:, idx].copy(),
        "intercept": head["intercept"].copy(),
        "scaler_mean": head["scaler_mean"][idx].copy(),
        "scaler_scale": head["scaler_scale"][idx].copy(),
    }


def apply_crop(head: dict[str, np.ndarray], hidden: np.ndarray, idx: np.ndarray) -> np.ndarray:
    x = hidden[:, -1, :].astype(np.float64)[:, idx]
    z = (x - head["scaler_mean"]) / head["scaler_scale"]
    return z @ head["coef"].T + head["intercept"]


def score_crop(head, hidden, ids, gold, idx) -> dict:
    pred = apply_crop(head, hidden, idx)
    finite = bool(np.isfinite(pred).all())
    if not finite:
        return {"n": len(ids), "accuracy": 0.0, "pos_mae": None, "vel_mae": None, "finite": False}
    scores, _ = full.score_predictions(gold, ids, pred, simple_only=True)
    metrics = full.aggregate_scores(scores)
    metrics["finite"] = True
    return full.pack(metrics)


def format_idx(idx: np.ndarray) -> str:
    cells = [str(int(i)) for i in idx]
    lines = ["HEAD_INDEX 64"]
    for i in range(0, len(cells), 16):
        lines.append(" ".join(cells[i : i + 16]))
    return "\n".join(lines)


def build_prompt(idx: np.ndarray, listing: str) -> str:
    idx_txt = ", ".join(str(int(i)) for i in idx)
    return (
        "Weight-space programming. Read the numeric weights and write improved weights "
        "as text. You have no tools, no code execution, and no web access. Do not call "
        "a tool. Do not write code. A previous full 2048-d listing was too long to return; "
        "this message contains only a 64-coordinate crop. You must print every number. "
        "Output only the listing. No prose, no markdown fences, no ellipsis, no JSON. "
        "The first line of your reply must be HEAD_COEF 2 64.\n\n"
        "SCORED MODULE. Crop of the Ridge readout on frozen Qwen/Qwen3.5-2B last-layer "
        "last-prompt-token hidden states (base model, no LoRA in the features). "
        "h is in R^2048. This forward uses only the listed coordinates:\n"
        f"  indices = [{idx_txt}]\n"
        "  h64 = h[indices]\n"
        "  z = (h64 - scaler_mean) / scaler_scale\n"
        "  [x_next, v_next] = z @ coef.T + intercept\n"
        "coef is (2, 64), intercept is (2,), scaler_mean and scaler_scale are (64,). "
        "Row 0 predicts x_next. Row 1 predicts v_next. Values below are the real saved "
        "checkpoint entries at those coordinates, at 4 decimal places. The other 1984 "
        "coordinates are not in this module.\n\n"
        "PHYSICS the outputs should match, 1D, explicit Euler, pre-update velocity:\n"
        "  a = F / m\n"
        "  x_next = x + v * dt\n"
        "  v_next = v + a * dt\n"
        "dt is one of 0.05, 0.1, 0.2. m, x, v, F, and dt sit in the text that produced h. "
        "They are not separate inputs. Rewrite the numbers so this forward is a better "
        "next-state predictor. Keep every shape. Copy any entry you are not changing.\n\n"
        "ALSO INCLUDED, a real crop of a trained Qwen LoRA tensor, "
        f"{full.LORA_NAME}, rows 0:64, shape (64, 16), 6 decimal places. "
        "Full tensor is (512, 16), float32. LoRA on that k_proj is "
        "y = W0 x + (alpha/r) * lora_B @ lora_A @ x with r=16 and alpha=32. "
        "Only these 64 rows of lora_B are shown. Return them at the same shape. "
        "This crop is not loaded into Qwen.\n\n"
        "OUTPUT FORMAT, exactly:\n"
        "HEAD_COEF 2 64\n"
        "<128 numbers, 16 per line, row-major>\n"
        "HEAD_INTERCEPT 2\n"
        "<2 numbers>\n"
        "HEAD_SCALER_MEAN 64\n"
        "<64 numbers, 16 per line>\n"
        "HEAD_SCALER_SCALE 64\n"
        "<64 numbers, 16 per line>\n"
        "LORA_B 64 16\n"
        "<1024 numbers, 16 per line, row-major>\n"
        "END\n\n"
        "Current parameters follow.\n\n"
        f"{format_idx(idx)}\n"
        f"{listing}"
    )


def parse_crop(text: str):
    cleaned = text.replace("```", "")
    blocks: dict[str, list[float]] = {}
    declared: dict[str, tuple[int, ...]] = {}
    current = None
    buf: list[float] = []

    def flush():
        nonlocal buf, current
        if current and current != "END":
            blocks[current] = buf
        buf = []

    specs = {
        "HEAD_COEF": (2, 64),
        "HEAD_INTERCEPT": (2,),
        "HEAD_SCALER_MEAN": (64,),
        "HEAD_SCALER_SCALE": (64,),
        "LORA_B": (64, 16),
    }
    for line in cleaned.splitlines():
        m = full.HEADER_RE.match(line.strip())
        if m and (m.group(2) is not None or m.group(1) == "END"):
            flush()
            current = m.group(1)
            if current == "HEAD_INDEX":
                current = None
                continue
            if current != "END":
                dims = [int(m.group(2))]
                if m.group(3) is not None:
                    dims.append(int(m.group(3)))
                declared[current] = tuple(dims)
            continue
        if current and current != "END":
            buf.extend(float(x) for x in full.FLOAT_RE.findall(line))
    flush()

    errors = []
    head = {}
    extra = {}
    key_map = {
        "HEAD_COEF": "coef",
        "HEAD_INTERCEPT": "intercept",
        "HEAD_SCALER_MEAN": "scaler_mean",
        "HEAD_SCALER_SCALE": "scaler_scale",
    }
    for name, shape in specs.items():
        vals = blocks.get(name)
        if vals is None:
            errors.append(f"missing {name}")
            continue
        if declared.get(name) != shape:
            errors.append(f"{name} declared {declared.get(name)} expected {shape}")
        if len(vals) != int(np.prod(shape)):
            errors.append(f"{name} count {len(vals)} expected {int(np.prod(shape))}")
            continue
        arr = np.asarray(vals, dtype=np.float64).reshape(shape)
        if not np.isfinite(arr).all():
            errors.append(f"{name} non-finite")
            continue
        if name in key_map:
            head[key_map[name]] = arr
        else:
            extra["lora_b"] = arr
    return head, extra, errors


def main() -> None:
    head = full.load_head()
    lora = full.load_lora_b()
    idx = crop_indices(head["coef"])
    energy = float(np.abs(head["coef"][:, idx]).sum() / np.abs(head["coef"]).sum())
    log(f"CROP_IDX {idx.tolist()}")
    log(f"CROP_ABS_MASS {energy:.4f}")
    head_c = slice_head(head, idx)
    lora_c = lora[:K].copy()
    head_q = {k: np.round(v, full.HEAD_DIGITS) for k, v in head_c.items()}
    lora_q = np.round(lora_c, full.LORA_DIGITS)
    parts = [
        full.format_block("HEAD_COEF", head_q["coef"], full.HEAD_DIGITS),
        full.format_block("HEAD_INTERCEPT", head_q["intercept"], full.HEAD_DIGITS),
        full.format_block("HEAD_SCALER_MEAN", head_q["scaler_mean"], full.HEAD_DIGITS),
        full.format_block("HEAD_SCALER_SCALE", head_q["scaler_scale"], full.HEAD_DIGITS),
        full.format_block("LORA_B", lora_q, full.LORA_DIGITS),
        "END",
    ]
    listing = "\n".join(parts) + "\n"
    prompt = build_prompt(idx, listing)
    crop_prompt_path = WORK / "logs/astra_weight_edit_crop_prompt.txt"
    crop_prompt_path.write_text(prompt)
    log(f"CROP_PROMPT_CHARS {len(prompt)}")
    got_h, got_e, errs = parse_crop(listing)
    if errs:
        raise RuntimeError(f"self-parse {errs}")
    for k in head_q:
        if not np.allclose(got_h[k], head_q[k]):
            raise RuntimeError(f"mismatch {k}")
    log("CROP_SELF_PARSE_OK")

    splits = {}
    results = {}
    controls = {
        "crop_f64": head_c,
        "crop_text": head_q,
        "crop_shuffle": {
            **head_q,
            "coef": np.random.default_rng(0).permutation(head_q["coef"].reshape(-1)).reshape(2, K),
        },
        "crop_random": {
            **head_q,
            "coef": np.random.default_rng(1).normal(0.0, float(head_q["coef"].std()), size=(2, K)),
            "intercept": np.random.default_rng(1).normal(0.0, float(head_q["intercept"].std()), size=(2,)),
        },
    }
    for split in ("test", "ood_mag"):
        hidden, ids, gold = full.load_split(split)
        splits[split] = (hidden, ids, gold)
        results[split] = {}
        for name, arrays in controls.items():
            results[split][name] = score_crop(arrays, hidden, ids, gold, idx)
            log(f"CROP_CONTROL {split} {name} {full.fmt_metrics(results[split][name])}")

    system = (
        "You edit neural-network weights given as text. You have no tools. "
        "Output only the numeric listing. Start with HEAD_COEF 2 64. Print every number."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    log("CROP_ROUND_START")
    payload = full.call_astra(messages, max_tokens=8000)
    content, reasoning, finish = full.message_text(payload)
    text = content if "HEAD_COEF" in content else (reasoning if "HEAD_COEF" in reasoning else content)
    source = "content" if "HEAD_COEF" in content else ("reasoning" if "HEAD_COEF" in reasoning else "content")
    full.append_raw(
        "round 2 crop64",
        payload,
        content,
        reasoning,
        finish,
        note=f"parsed_from={source}; 64-d crop after full listing was refused",
    )
    log(f"CROP_ROUND_DONE finish={finish} content_chars={len(content)} reasoning_chars={len(reasoning)} source={source}")
    head_a, extra_a, err_a = parse_crop(text)
    head_errors = [e for e in err_a if "LORA_B" not in e]
    lora_errors = [e for e in err_a if "LORA_B" in e]
    head_ok = not head_errors and len(head_a) == 4
    lora_ok = not lora_errors and "lora_b" in extra_a
    log(f"CROP_PARSE head_ok={head_ok} lora_ok={lora_ok} errors={err_a}")
    if head_ok:
        for split, (hidden, ids, gold) in splits.items():
            results[split]["astra_crop"] = score_crop(head_a, hidden, ids, gold, idx)
            log(f"ASTRA_CROP {split} {full.fmt_metrics(results[split]['astra_crop'])}")
        np.savez(
            WORK / "preds/astra_weight_edit_parsed.npz",
            indices=idx,
            **{f"crop_{k}": v for k, v in head_a.items()},
            **({"crop_lora_b": extra_a["lora_b"]} if lora_ok else {}),
        )

    # No third call. The MAE revision was only for a parsed full-size edit.
    for split in ("test", "ood_mag"):
        prev = json.loads((WORK / "preds" / f"astra_weight_edit_{split}.metrics.json").read_text())
        prev["crop64"] = {
            "indices": idx.tolist(),
            "abs_coef_mass": energy,
            "module": (
                "64 coordinates of the same linear head, chosen as the largest "
                "|coef| columns, plus rows 0:64 of layers.3 k_proj lora_B. "
                "Forward uses only those 64 hidden coordinates."
            ),
            "parse_head": head_ok,
            "parse_lora_b": lora_ok,
            "errors": err_a,
            "conditions": results[split],
        }
        full.write_json(WORK / "preds" / f"astra_weight_edit_{split}.metrics.json", prev)
        log(f"WROTE crop into {split}")

    def row(split, name):
        m = results[split].get(name)
        if not m:
            return f"| {name} | — | — | — |"
        acc = "n/a" if m["accuracy"] is None else f"{100 * m['accuracy']:.1f}%"
        pos = "n/a" if m["pos_mae"] is None else f"{m['pos_mae']:.4f}"
        vel = "n/a" if m["vel_mae"] is None else f"{m['vel_mae']:.4f}"
        return f"| {name} | {acc} | {pos} | {vel} |"

    full_note_controls = json.loads((WORK / "preds/astra_weight_edit_test.metrics.json").read_text())
    # reload after write includes crop; full conditions still under conditions
    test_full = full_note_controls["conditions"]
    ood_full = json.loads((WORK / "preds/astra_weight_edit_ood_mag.metrics.json").read_text())["conditions"]

    def frow(label, m):
        if not m or m.get("accuracy") is None and m.get("pos_mae") is None:
            return f"| {label} | — | — | — |"
        return (
            f"| {label} | {100 * m['accuracy']:.1f}% | {m['pos_mae']:.4f} | {m['vel_mae']:.4f} |"
        )

    note = f"""# Astra text-in / text-out weight edit

Protocol: Takehi et al. 2026, Sparks of Weight-Space Programming. The model reads neural weights as text and is asked to write weights as text. No tools, no code execution, no web. This is not FREIA. FREIA asked for a closed-form design; those buffers were then filled in as identities and Euler matrices without Astra ever seeing a Qwen number. Here Astra was shown real checkpoint numbers.

Model: `{MODEL_ID}`. Confirmed present on `GET /api/v1/models`. Temperature 0. Reasoning effort low. No tools field.

## Call 1 — full readout plus one LoRA matrix

Sent, at 4 decimal places, the saved Ridge head `checkpoints/qwen35-2b-linear-head-base/head.npz`:

| name | shape |
|---|---|
| coef | (2, 2048) |
| intercept | (2,) |
| scaler_mean | (2048,) |
| scaler_scale | (2048,) |

Also sent `{full.LORA_NAME}`, shape (512, 16), at 6 decimal places (3 decimals would zero about 20% of it). Forward stated to the model: `z = (h - mean) / scale`, `[x_next, v_next] = z @ coef.T + intercept`, and `a = F/m`, `x' = x + v dt`, `v' = v + a dt`.

Prompt was 140,667 characters and **252,825 tokens**. Astra finished with `stop` after **418 completion tokens**. The entire reply was:

> I can’t reliably improve these weights without hidden-state examples and target outputs, and the full listing exceeds my response limit.

No array header was present. Parse failed. Those returned strings were not loaded. Qwen generation was not rerun.

Unedited full head on the cached simple 1D slice (n=50), same T1 tolerance as LoRA:

| condition | ID exact | ID pos MAE | ID vel MAE | ood_mag exact | ood pos MAE | ood vel MAE |
|---|---|---|---|---|---|---|
| unedited float64 | {100*test_full['unedited_f64']['accuracy']:.1f}% | {test_full['unedited_f64']['pos_mae']:.4f} | {test_full['unedited_f64']['vel_mae']:.4f} | {100*ood_full['unedited_f64']['accuracy']:.1f}% | {ood_full['unedited_f64']['pos_mae']:.4f} | {ood_full['unedited_f64']['vel_mae']:.4f} |
| 4-decimal text round-trip | {100*test_full['unedited_text']['accuracy']:.1f}% | {test_full['unedited_text']['pos_mae']:.4f} | {test_full['unedited_text']['vel_mae']:.4f} | {100*ood_full['unedited_text']['accuracy']:.1f}% | {ood_full['unedited_text']['pos_mae']:.4f} | {ood_full['unedited_text']['vel_mae']:.4f} |
| shuffle coef | {100*test_full['shuffle']['accuracy']:.1f}% | {test_full['shuffle']['pos_mae']:.4f} | {test_full['shuffle']['vel_mae']:.4f} | {100*ood_full['shuffle']['accuracy']:.1f}% | {ood_full['shuffle']['pos_mae']:.4f} | {ood_full['shuffle']['vel_mae']:.4f} |
| random init | {100*test_full['random_init']['accuracy']:.1f}% | {test_full['random_init']['pos_mae']:.4f} | {test_full['random_init']['vel_mae']:.4f} | {100*ood_full['random_init']['accuracy']:.1f}% | {ood_full['random_init']['pos_mae']:.4f} | {ood_full['random_init']['vel_mae']:.4f} |

LoRA 4B on the mixed-task first-50 is **42% ID / 0% ood_mag**. Zeroshot 2B is about **8% ID** on that mixed slice. The linear head's 0% is a different population: simple 1D single-object T1 only.

## Call 2 — 64-coordinate crop of the same head

The full dump did not come back, so the second completion sent a real crop instead of an error-feedback revision (there was no parsed edit to revise).

- coef columns with the largest absolute mass, then sorted: `{idx.tolist()}`
- Those columns hold **{energy:.1%}** of the total absolute coef mass.
- Shapes returned-requested: coef (2, 64), intercept (2,), scaler_mean (64,), scaler_scale (64,).
- Plus rows 0:64 of the same LoRA-B, shape (64, 16).
- Forward actually scored: `h64 = h[indices]`, `z = (h64 - mean) / scale`, `[x_next, v_next] = z @ coef.T + intercept`. The other hidden coordinates are dropped. This is not a Qwen generation pass.

Parse head: **{"yes" if head_ok else "no"}**. Parse LoRA crop: **{"yes" if lora_ok else "no"}**. Errors: {err_a or "none"}.

| condition | ID exact | ID pos MAE | ID vel MAE |
|---|---|---|---|
{row("test", "crop_f64")}
{row("test", "crop_text")}
{row("test", "crop_shuffle")}
{row("test", "crop_random")}
{row("test", "astra_crop")}

| condition | ood_mag exact | ood pos MAE | ood vel MAE |
|---|---|---|---|
{row("ood_mag", "crop_f64")}
{row("ood_mag", "crop_text")}
{row("ood_mag", "crop_shuffle")}
{row("ood_mag", "crop_random")}
{row("ood_mag", "astra_crop")}

No third call. The LoRA crop was not written into the adapter.

## Files

- Raw replies (both calls): `{full.RAW_PATH}`
- Full prompt: `{full.PROMPT_PATH}`
- Crop prompt: `{crop_prompt_path}`
- Metrics: `{WORK / "preds/astra_weight_edit_test.metrics.json"}`, `{WORK / "preds/astra_weight_edit_ood_mag.metrics.json"}`
"""
    full.NOTE_PATH.write_text(note)
    log(f"WROTE {full.NOTE_PATH}")
    log("CROP_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = full.scrub(__import__("traceback").format_exc())
        log("FAIL")
        log(err)
        with full.RAW_PATH.open("a") as f:
            f.write("\n===== crop exception =====\n")
            f.write(err)
            f.write("\n")
        raise SystemExit(1)
