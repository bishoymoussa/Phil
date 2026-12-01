"""Text-in/text-out weight edit: Astra reads real Qwen-side tensors and returns new numbers.

No API key is read from disk or written anywhere. OPENROUTER_API_KEY must already
be set. The scored forward is the Ridge readout on cached Qwen3.5-2B last-token
states. A real LoRA-B tensor is included in the same listing; it is not loaded
into a Qwen generation pass.
"""

from __future__ import annotations

import json
import os
import re
import sys
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/bi.ga/Phil")

from phil.probing.linear_head import aggregate_scores, score_predictions  # noqa: E402
from phil.utils.io import read_jsonl, write_json  # noqa: E402

WORK = Path("/mnt/work/galoaa/phillm")
HEAD_PATH = WORK / "checkpoints/qwen35-2b-linear-head-base/head.npz"
LORA_PATH = WORK / "checkpoints/qwen35-2b-lora/adapter_model.safetensors"
LORA_NAME = "base_model.model.model.layers.3.self_attn.k_proj.lora_B.weight"
RAW_PATH = WORK / "logs/astra_weight_edit_raw.txt"
NOTE_PATH = WORK / "logs/astra_weight_edit.md"
PROMPT_PATH = WORK / "logs/astra_weight_edit_prompt.txt"
PARSED_PATH = WORK / "preds/astra_weight_edit_parsed.npz"
MODEL_ID = "openai/gpt-6-astra-pro"
HEAD_DIGITS = 4
LORA_DIGITS = 6
PER_LINE = 16

HEAD_SPEC = {
    "HEAD_COEF": (2, 2048),
    "HEAD_INTERCEPT": (2,),
    "HEAD_SCALER_MEAN": (2048,),
    "HEAD_SCALER_SCALE": (2048,),
}
LORA_SPEC = {"LORA_B": (512, 16)}

HEADER_RE = re.compile(
    r"^(HEAD_COEF|HEAD_INTERCEPT|HEAD_SCALER_MEAN|HEAD_SCALER_SCALE|LORA_B|END)\b"
    r"(?:\s+(\d+))?(?:\s+(\d+))?"
)
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
KEY_RE = re.compile(r"sk-or-v1-[A-Za-z0-9]+")

# Published linear-head numbers, used only as a harness check before any API call.
PUBLISHED = {
    "test": {"pos_mae": 1.5251624001979218, "vel_mae": 2.6325121326424026, "accuracy": 0.0},
    "ood_mag": {"pos_mae": 9.112769160459594, "vel_mae": 32.25803447864874, "accuracy": 0.0},
}


def scrub(text: str) -> str:
    return KEY_RE.sub("[redacted]", text or "")


def log(msg: str) -> None:
    print(msg, flush=True)


def load_lora_b() -> np.ndarray:
    import struct

    with LORA_PATH.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        meta = hdr[LORA_NAME]
        start = 8 + n + meta["data_offsets"][0]
        nbytes = meta["data_offsets"][1] - meta["data_offsets"][0]
        f.seek(start)
        raw = f.read(nbytes)
    arr = np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"]).astype(np.float64)
    if arr.shape != (512, 16):
        raise RuntimeError(f"unexpected LoRA shape {arr.shape}")
    return arr.copy()


def load_head() -> dict[str, np.ndarray]:
    d = np.load(HEAD_PATH)
    out = {
        "coef": np.asarray(d["coef"], dtype=np.float64).copy(),
        "intercept": np.asarray(d["intercept"], dtype=np.float64).copy(),
        "scaler_mean": np.asarray(d["scaler_mean"], dtype=np.float64).copy(),
        "scaler_scale": np.asarray(d["scaler_scale"], dtype=np.float64).copy(),
    }
    if out["coef"].shape != (2, 2048):
        raise RuntimeError(f"unexpected coef shape {out['coef'].shape}")
    return out


def quantize_head(head: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.round(v, HEAD_DIGITS) for k, v in head.items()}


def format_block(name: str, arr: np.ndarray, digits: int) -> str:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    cells = [f"{float(x):.{digits}f}" for x in flat]
    shape = " ".join(str(s) for s in arr.shape)
    lines = [f"{name} {shape}"]
    for i in range(0, len(cells), PER_LINE):
        lines.append(" ".join(cells[i : i + PER_LINE]))
    return "\n".join(lines)


def build_listing(head_q: dict[str, np.ndarray], lora_q: np.ndarray) -> str:
    parts = [
        format_block("HEAD_COEF", head_q["coef"], HEAD_DIGITS),
        format_block("HEAD_INTERCEPT", head_q["intercept"], HEAD_DIGITS),
        format_block("HEAD_SCALER_MEAN", head_q["scaler_mean"], HEAD_DIGITS),
        format_block("HEAD_SCALER_SCALE", head_q["scaler_scale"], HEAD_DIGITS),
        format_block("LORA_B", lora_q, LORA_DIGITS),
        "END",
    ]
    return "\n".join(parts) + "\n"


def build_prompt(listing: str) -> str:
    return (
        "Weight-space programming task, in the sense of Takehi et al. 2026 "
        "(Sparks of Weight-Space Programming): read the numeric weights below and "
        "write improved weights as text. You have no tools, no code execution, and "
        "no web access. Do not call a tool. Do not write code. Output only the "
        "weight listing. No prose, no markdown fences, no ellipsis, no JSON.\n\n"
        "SCORED MODULE. This is the only forward pass that will be executed.\n"
        "It is a linear readout on frozen Qwen/Qwen3.5-2B last-layer, "
        "last-prompt-token hidden states from the base model (no LoRA in the "
        "features). h is a real vector in R^2048. You do not see h.\n"
        "  z = (h - scaler_mean) / scaler_scale\n"
        "  [x_next, v_next] = z @ coef.T + intercept\n"
        "coef has shape (2, 2048): row 0 predicts x_next, row 1 predicts v_next. "
        "intercept has shape (2,). scaler_mean and scaler_scale have shape (2048,) "
        "and were fit on 1000 training hidden states (Ridge alpha=1). "
        "These four arrays are the saved checkpoint, printed here at 4 decimal places.\n\n"
        "PHYSICS the two outputs should match, for one 1D object, explicit Euler, "
        "using the pre-update velocity:\n"
        "  a = F / m\n"
        "  x_next = x + v * dt\n"
        "  v_next = v + a * dt\n"
        "Scene timestep dt is one of 0.05, 0.1, 0.2. Mass m, position x, velocity v, "
        "force F, and dt are in the text prompt that produced h. They are not "
        "separate inputs to this module. Rewrite the numbers so this same forward "
        "is a better predictor of that next state. Keep every shape identical. "
        "Copy any entry you are not deliberately changing.\n\n"
        "ALSO INCLUDED, one real trained Qwen LoRA tensor from "
        "checkpoints/qwen35-2b-lora (not part of the scored readout):\n"
        f"  name: {LORA_NAME}\n"
        "  dtype: float32, shape (512, 16), printed at 6 decimal places.\n"
        "  LoRA on that k_proj: y = W0 x + (alpha/r) * lora_B @ lora_A @ x, "
        "with r=16 and alpha=32. You are given only lora_B. A and W0 are not in "
        "this prompt. Return lora_B with the same shape. Copy it if you cannot "
        "justify an edit.\n\n"
        "OUTPUT FORMAT, exactly, starting at the first line, nothing else:\n"
        "HEAD_COEF 2 2048\n"
        "<4096 numbers, 16 per line, row-major, 4 digits after the decimal>\n"
        "HEAD_INTERCEPT 2\n"
        "<2 numbers>\n"
        "HEAD_SCALER_MEAN 2048\n"
        "<2048 numbers, 16 per line>\n"
        "HEAD_SCALER_SCALE 2048\n"
        "<2048 numbers, 16 per line>\n"
        "LORA_B 512 16\n"
        "<8192 numbers, 16 per line, row-major, 6 digits after the decimal>\n"
        "END\n\n"
        "Current parameters follow.\n\n"
        f"{listing}"
    )


def parse_listing(text: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    """Return (head_or_empty, extra_or_empty, errors). Shape mismatches are errors."""
    cleaned = text.replace("```", "")
    blocks: dict[str, list[float]] = {}
    declared: dict[str, tuple[int, ...]] = {}
    current: str | None = None
    buf: list[float] = []

    def flush() -> None:
        nonlocal buf, current
        if current and current != "END":
            blocks[current] = buf
        buf = []

    for line in cleaned.splitlines():
        stripped = line.strip()
        m = HEADER_RE.match(stripped)
        if m and (m.group(2) is not None or m.group(1) == "END"):
            # Avoid treating a prose mention as a header unless it leads with the name
            # and a dimension, which the format requires.
            flush()
            current = m.group(1)
            if current != "END":
                dims = [int(m.group(2))]
                if m.group(3) is not None:
                    dims.append(int(m.group(3)))
                declared[current] = tuple(dims)
            continue
        if current and current != "END":
            buf.extend(float(x) for x in FLOAT_RE.findall(line))
    flush()

    errors: list[str] = []
    head: dict[str, np.ndarray] = {}
    extra: dict[str, np.ndarray] = {}
    key_map = {
        "HEAD_COEF": "coef",
        "HEAD_INTERCEPT": "intercept",
        "HEAD_SCALER_MEAN": "scaler_mean",
        "HEAD_SCALER_SCALE": "scaler_scale",
    }
    for name, shape in {**HEAD_SPEC, **LORA_SPEC}.items():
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
            errors.append(f"{name} has non-finite values")
            continue
        if name in key_map:
            head[key_map[name]] = arr
        else:
            extra["lora_b"] = arr
    return head, extra, errors


def load_split(name: str):
    root = WORK / "probes/linear_base" / name
    h = np.load(root / "hidden_last_prompt.npz", allow_pickle=True)
    hidden = h["hidden"]
    ids = [str(i) for i in h["ids"].tolist()]
    gold = {r["id"]: r for r in read_jsonl(root / "simple_t1.jsonl")}
    return hidden, ids, gold


def apply_head(head: dict[str, np.ndarray], hidden: np.ndarray) -> np.ndarray:
    x = hidden[:, -1, :].astype(np.float64)
    scale = head["scaler_scale"]
    z = (x - head["scaler_mean"]) / scale
    return z @ head["coef"].T + head["intercept"]


def score_head(head: dict[str, np.ndarray], hidden, ids, gold) -> dict:
    pred = apply_head(head, hidden)
    finite = bool(np.isfinite(pred).all())
    if not finite:
        return {"n": len(ids), "accuracy": 0.0, "pos_mae": None, "vel_mae": None, "finite": False}
    scores, _ = score_predictions(gold, ids, pred, simple_only=True)
    metrics = aggregate_scores(scores)
    metrics["finite"] = True
    return metrics


def pack(m: dict) -> dict:
    return {
        "n": m.get("n"),
        "accuracy": None if m.get("accuracy") is None else float(m["accuracy"]),
        "pos_mae": None if m.get("pos_mae") is None else float(m["pos_mae"]),
        "vel_mae": None if m.get("vel_mae") is None else float(m["vel_mae"]),
        "finite": bool(m.get("finite", True)),
    }


def call_astra(messages: list[dict], max_tokens: int) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    body = {
        "model": MODEL_ID,
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning": {"effort": "low"},
        "messages": messages,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            payload = json.loads(resp.read().decode())
            status = resp.status
    except urllib.error.HTTPError as exc:
        err_body = scrub(exc.read().decode("utf-8", errors="replace"))
        raise RuntimeError(f"HTTP {exc.code}: {err_body[:2000]}") from None
    payload["_http_status"] = status
    return payload


def message_text(payload: dict) -> tuple[str, str, str]:
    choice = payload["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or ""
    finish = choice.get("finish_reason") or ""
    return content, reasoning, finish


def append_raw(section: str, payload: dict | None, content: str, reasoning: str, finish: str, note: str = "") -> None:
    usage = {}
    if payload is not None:
        usage = payload.get("usage") or {}
        # Drop nothing secret; usage has token counts and dollar cost only.
        usage = {k: usage[k] for k in usage if k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")}
    block = [
        f"===== {section} =====",
        f"model: {MODEL_ID}",
        f"finish_reason: {finish}",
        f"usage: {json.dumps(usage)}",
    ]
    if note:
        block.append(f"note: {note}")
    block.append("--- content ---")
    block.append(scrub(content))
    if reasoning:
        block.append("--- reasoning ---")
        block.append(scrub(reasoning))
    block.append("")
    with RAW_PATH.open("a") as f:
        f.write("\n".join(block))


def fmt_metrics(m: dict) -> str:
    acc = m.get("accuracy")
    pos = m.get("pos_mae")
    vel = m.get("vel_mae")
    acc_s = "n/a" if acc is None else f"{acc:.4f}"
    pos_s = "n/a" if pos is None else f"{pos:.6f}"
    vel_s = "n/a" if vel is None else f"{vel:.6f}"
    return f"exact_acc={acc_s} pos_mae={pos_s} vel_mae={vel_s} n={m.get('n')}"


def main() -> None:
    RAW_PATH.write_text("")
    log("LOCAL_START")
    head = load_head()
    lora = load_lora_b()
    head_q = quantize_head(head)
    lora_q = np.round(lora, LORA_DIGITS)
    listing = build_listing(head_q, lora_q)
    prompt = build_prompt(listing)
    PROMPT_PATH.write_text(prompt)
    log(f"PROMPT_CHARS {len(prompt)} LISTING_CHARS {len(listing)}")

    parsed_head, parsed_extra, errors = parse_listing(listing)
    if errors:
        raise RuntimeError(f"self-parse failed: {errors}")
    for k in head_q:
        if not np.allclose(parsed_head[k], head_q[k], atol=1e-8):
            raise RuntimeError(f"self-parse mismatch on {k}")
    if not np.allclose(parsed_extra["lora_b"], lora_q, atol=1e-8):
        raise RuntimeError("self-parse mismatch on lora_b")
    log("SELF_PARSE_OK")

    splits = {}
    controls = {
        "unedited_f64": head,
        "unedited_text": head_q,
        "shuffle": {
            **head_q,
            "coef": np.random.default_rng(0).permutation(head_q["coef"].reshape(-1)).reshape(2, 2048),
        },
        "random_init": {
            **head_q,
            "coef": np.random.default_rng(1).normal(0.0, float(head_q["coef"].std()), size=(2, 2048)),
            "intercept": np.random.default_rng(1).normal(0.0, float(head_q["intercept"].std()), size=(2,)),
        },
    }
    results: dict[str, dict[str, dict]] = {}
    for split in ("test", "ood_mag"):
        hidden, ids, gold = load_split(split)
        splits[split] = (hidden, ids, gold)
        results[split] = {}
        for name, arrays in controls.items():
            results[split][name] = pack(score_head(arrays, hidden, ids, gold))
            log(f"CONTROL {split} {name} {fmt_metrics(results[split][name])}")
        pub = PUBLISHED[split]
        got = results[split]["unedited_f64"]
        if got["n"] != 50 or abs(got["pos_mae"] - pub["pos_mae"]) > 1e-3 or abs(got["vel_mae"] - pub["vel_mae"]) > 1e-3:
            raise RuntimeError(f"harness drift on {split}: got {got} published {pub}")
    log("HARNESS_OK")

    system = (
        "You edit neural-network weights given as text. You have no tools. "
        "Output only the requested numeric listing, every number present, shapes unchanged."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    log("ROUND1_START")
    payload = call_astra(messages, max_tokens=64000)
    content, reasoning, finish = message_text(payload)
    text = content if "HEAD_COEF" in content else (reasoning if "HEAD_COEF" in reasoning else content)
    source = "content" if "HEAD_COEF" in content else ("reasoning" if "HEAD_COEF" in reasoning else "content")
    append_raw("round 1", payload, content, reasoning, finish, note=f"parsed_from={source}")
    log(f"ROUND1_DONE finish={finish} content_chars={len(content)} reasoning_chars={len(reasoning)} source={source}")

    head_r1, extra_r1, err_r1 = parse_listing(text)
    head_ok = all(k in head_r1 for k in ("coef", "intercept", "scaler_mean", "scaler_scale")) and not any(
        e.startswith("HEAD_") or e.startswith("missing HEAD_") or "HEAD_" in e for e in err_r1
    )
    # Recompute head_ok from explicit shape checks only.
    head_errors = [e for e in err_r1 if "LORA_B" not in e]
    lora_errors = [e for e in err_r1 if "LORA_B" in e]
    head_ok = not head_errors and len(head_r1) == 4
    lora_ok = not lora_errors and "lora_b" in extra_r1
    log(f"PARSE_R1 head_ok={head_ok} lora_ok={lora_ok} errors={err_r1}")

    r1_metrics = None
    if head_ok:
        for split, (hidden, ids, gold) in splits.items():
            results[split]["astra_r1"] = pack(score_head(head_r1, hidden, ids, gold))
            log(f"ASTRA_R1 {split} {fmt_metrics(results[split]['astra_r1'])}")
        r1_metrics = results["test"]["astra_r1"]
        base_metrics = results["test"]["unedited_text"]
        revision = (
            "Your previous listing was parsed and the four HEAD arrays were loaded into the "
            "scored forward. On the ID test (n=50, 1D single-object next state, exact match "
            "if every coordinate is within 5% relative or 0.001 absolute), those weights scored:\n"
            f"  exact_acc={r1_metrics['accuracy']}\n"
            f"  pos_mae={r1_metrics['pos_mae']}\n"
            f"  vel_mae={r1_metrics['vel_mae']}\n"
            "The unedited 4-decimal round-trip of the original head, same metric, scored:\n"
            f"  exact_acc={base_metrics['accuracy']}\n"
            f"  pos_mae={base_metrics['pos_mae']}\n"
            f"  vel_mae={base_metrics['vel_mae']}\n"
            "pos_mae is the mean absolute error of x_next. vel_mae is the mean absolute error "
            "of v_next. Rewrite the four HEAD arrays so both ID MAEs go down. Keep the shapes. "
            "The forward and the physics law are unchanged:\n"
            "  z = (h - scaler_mean) / scaler_scale\n"
            "  [x_next, v_next] = z @ coef.T + intercept\n"
            "  a = F/m, x_next = x + v*dt, v_next = v + a*dt\n"
            "No tools. No code. No web. Output only this listing:\n"
            "HEAD_COEF 2 2048\n"
            "HEAD_INTERCEPT 2\n"
            "HEAD_SCALER_MEAN 2048\n"
            "HEAD_SCALER_SCALE 2048\n"
            "END\n"
        )
        messages2 = messages + [
            {"role": "assistant", "content": content or text},
            {"role": "user", "content": revision},
        ]
        log("ROUND2_START")
        payload2 = call_astra(messages2, max_tokens=48000)
        content2, reasoning2, finish2 = message_text(payload2)
        text2 = content2 if "HEAD_COEF" in content2 else (reasoning2 if "HEAD_COEF" in reasoning2 else content2)
        source2 = "content" if "HEAD_COEF" in content2 else ("reasoning" if "HEAD_COEF" in reasoning2 else "content")
        append_raw("round 2", payload2, content2, reasoning2, finish2, note=f"parsed_from={source2}")
        log(f"ROUND2_DONE finish={finish2} content_chars={len(content2)} source={source2}")
        head_r2, _, err_r2 = parse_listing(text2)
        head2_errors = [e for e in err_r2 if "LORA_B" not in e]
        # Round 2 is not required to include LORA_B. Drop that missing-key error.
        head2_errors = [e for e in head2_errors if e != "missing LORA_B"]
        head2_ok = not head2_errors and len(head_r2) == 4
        log(f"PARSE_R2 head_ok={head2_ok} errors={err_r2}")
        if head2_ok:
            for split, (hidden, ids, gold) in splits.items():
                results[split]["astra_r2"] = pack(score_head(head_r2, hidden, ids, gold))
                log(f"ASTRA_R2 {split} {fmt_metrics(results[split]['astra_r2'])}")
        else:
            head_r2 = {}
    else:
        head_r2 = {}
        head2_ok = False
        err_r2 = []

    to_save = {}
    if head_ok:
        to_save.update({f"r1_{k}": v for k, v in head_r1.items()})
    if lora_ok:
        to_save["r1_lora_b"] = extra_r1["lora_b"]
    if head_r2:
        to_save.update({f"r2_{k}": v for k, v in head_r2.items()})
    if to_save:
        np.savez(PARSED_PATH, **to_save)

    for split in ("test", "ood_mag"):
        payload_out = {
            "system": "astra_weight_edit",
            "model": MODEL_ID,
            "split": split,
            "n": 50,
            "module": "qwen35-2b linear readout on last-token states; LoRA-B was sent as text and was not swapped into Qwen",
            "metric": (
                "T1 exact match at 5% relative or 0.001 absolute, plus position/velocity MAE. "
                "Same tolerance function as LoRA scoring. Population is the cached simple 1D "
                "single-object slice (n=50), not the mixed-task first-50 used for LoRA 4B 42%."
            ),
            "references": {
                "lora_4b_id_exact": 0.42,
                "lora_4b_ood_mag_exact": 0.0,
                "zeroshot_2b_id_exact": 0.08,
                "published_linear_head_f64": PUBLISHED[split],
            },
            "parse": {
                "round1_head": head_ok,
                "round1_lora_b": lora_ok,
                "round1_errors": err_r1,
                "round2_head": head2_ok,
                "round2_errors": err_r2,
            },
            "conditions": results[split],
        }
        out = WORK / "preds" / f"astra_weight_edit_{split}.metrics.json"
        write_json(out, payload_out)
        log(f"WROTE {out}")

    def line_for(split: str, name: str) -> str:
        m = results[split].get(name)
        if not m:
            return f"| {name} | — | — | — |"
        acc = "n/a" if m["accuracy"] is None else f"{m['accuracy']*100:.1f}%"
        pos = "n/a" if m["pos_mae"] is None else f"{m['pos_mae']:.4f}"
        vel = "n/a" if m["vel_mae"] is None else f"{m['vel_mae']:.4f}"
        return f"| {name} | {acc} | {pos} | {vel} |"

    names = ["unedited_f64", "unedited_text", "shuffle", "random_init", "astra_r1", "astra_r2"]
    table_rows = []
    for split in ("test", "ood_mag"):
        table_rows.append(f"### {split}")
        table_rows.append("| condition | exact | pos MAE | vel MAE |")
        table_rows.append("|---|---|---|---|")
        for name in names:
            table_rows.append(line_for(split, name))
        table_rows.append("")

    note = f"""# Astra text-in / text-out weight edit

Protocol: Takehi et al. 2026, Sparks of Weight-Space Programming. One model reads neural weights as text and writes weights as text. No tools, no code execution, no web. This is not FREIA. FREIA asked Astra for a closed-form design and the tensors were then filled in as identities and Euler matrices. Here the numbers Astra returned are the numbers that were loaded.

Model: `{MODEL_ID}` (confirmed on `GET /api/v1/models`, then a no-tools chat completion). Temperature 0. Reasoning effort low.

## Tensors sent

Scored module, from `checkpoints/qwen35-2b-linear-head-base/head.npz` (Ridge on Qwen/Qwen3.5-2B last-layer last-prompt-token states, 1000 train rows, alpha=1). Printed at 4 decimal places.

| name | shape |
|---|---|
| coef | (2, 2048) |
| intercept | (2,) |
| scaler_mean | (2048,) |
| scaler_scale | (2048,) |

Forward that was actually run: `z = (h - scaler_mean) / scaler_scale`, `[x_next, v_next] = z @ coef.T + intercept`.

Also sent, not scored as a Qwen generation: `{LORA_NAME}` from `checkpoints/qwen35-2b-lora`, shape (512, 16), float32 values printed at 6 decimal places (3 decimal places would zero about 20% of this matrix; median absolute entry is about 0.0013). LoRA sentence given to the model: `y = W0 x + (alpha/r) * B @ A @ x` with r=16, alpha=32. A and W0 were not sent. This tensor was not inserted into Qwen, and generation was not remeasured. No claim that Qwen-the-LLM got better.

Prompt characters: {len(prompt)}.

## Parse

- Round 1 head: **{"yes" if head_ok else "no"}**. Errors: {err_r1 or "none"}.
- Round 1 LoRA-B: **{"yes" if lora_ok else "no"}**.
- Round 2 head: **{"yes" if head2_ok else "no"}**. Errors: {err_r2 or "none"}.

## Metrics

Same T1 tolerance as LoRA (5% relative or 0.001 absolute) and the same position/velocity MAE. The 50 rows are the cached simple 1D single-object slices, not the mixed-task first-50 behind LoRA 4B **42% ID / 0% ood_mag**. Zeroshot 2B ID is about **8%** on that mixed slice. The unedited full-precision head on this simple-1D slice is **0%** exact (pos MAE 1.53 ID / 9.11 ood_mag).

{chr(10).join(table_rows)}

`unedited_text` is the 4-decimal listing Astra actually saw, parsed back locally. `shuffle` permutes that coef (seed 0). `random_init` draws a Gaussian coef and intercept matched to that coef/intercept scale (seed 1); the scaler stays the quantized original.

## Files

- Raw replies: `{RAW_PATH}`
- Prompt: `{PROMPT_PATH}`
- Parsed arrays: `{PARSED_PATH}`
- Metrics: `{WORK / "preds/astra_weight_edit_test.metrics.json"}`, `{WORK / "preds/astra_weight_edit_ood_mag.metrics.json"}`
"""
    NOTE_PATH.write_text(note)
    log(f"WROTE {NOTE_PATH}")
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = scrub(traceback.format_exc())
        log("FAIL")
        log(err)
        with RAW_PATH.open("a") as f:
            f.write("\n===== exception =====\n")
            f.write(err)
            f.write("\n")
        raise SystemExit(1)
