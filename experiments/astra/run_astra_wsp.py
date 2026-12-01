"""Weight-space programming pass on real Qwen3.5-0.8B tensors.

OPENROUTER_API_KEY is read from the environment only. It is never written.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path("/home/bi.ga/Phil")
sys.path.insert(0, str(ROOT))

WORK = Path("/mnt/work/galoaa/phillm")
SNAP = Path(
    "/mnt/work/galoaa/phillm/cache/hf/hub/models--Qwen--Qwen3.5-0.8B/"
    "snapshots/2fc06364715b967f1860aea9cf38778875588b17"
)
WEIGHTS = SNAP / "model.safetensors-00001-of-00001.safetensors"
LOG = WORK / "logs"
PRED = WORK / "preds"
PROMPT_PATH = LOG / "astra_wsp_prompt.txt"
RAW_PATH = LOG / "astra_wsp_raw.txt"
META_PATH = LOG / "astra_wsp_call.json"
NOTE_PATH = LOG / "astra_wsp.md"
SUMMARY_PATH = LOG / "astra_wsp_summary.json"
PARSED_PATH = PRED / "astra_wsp_parsed.npz"

MODEL_ID = "openai/gpt-6-astra-pro"
CKPT = "Qwen/Qwen3.5-0.8B"
LAYER = 0
DIGITS = 3
N_EVAL = 50
MAX_NEW = 256

# Paper names -> real parameters. W* are stored row = input (paper), so
# pytorch Linear.weight (out, in) is W.T.
# Checkpoint keys (safetensors) and the names on Qwen3_5ForCausalLM.
CKPT_NAME = {
    "W1": f"model.language_model.layers.{LAYER}.linear_attn.in_proj_a.weight",
    "W2": f"model.language_model.layers.{LAYER}.linear_attn.in_proj_b.weight",
    "b1": f"model.language_model.layers.{LAYER}.linear_attn.dt_bias",
    "b2": f"model.language_model.layers.{LAYER}.linear_attn.A_log",
}
RUNTIME_NAME = {
    "W1": f"model.layers.{LAYER}.linear_attn.in_proj_a.weight",
    "W2": f"model.layers.{LAYER}.linear_attn.in_proj_b.weight",
    "b1": f"model.layers.{LAYER}.linear_attn.dt_bias",
    "b2": f"model.layers.{LAYER}.linear_attn.A_log",
}
PARAM = CKPT_NAME
SHAPES = {"W1": (1024, 16), "W2": (1024, 16), "b1": (16,), "b2": (16,)}

KEY_RE = re.compile(r"sk-or-v1-[A-Za-z0-9]+")
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d+|\.\d+|\d+)(?:[eE][-+]?\d+)?")
ROW_RE = re.compile(r"^(W1|W2)\s+row\s+(\d+)\s+(.+)$")
BIAS_RE = re.compile(r"^(b1|b2)(?:\s+row\s+\d+)?\s+(.+)$")


def scrub(text: str) -> str:
    return KEY_RE.sub("[redacted]", text or "")


def log(msg: str) -> None:
    print(msg, flush=True)


def load_raw() -> dict[str, np.ndarray]:
    import struct

    with WEIGHTS.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n

        def one(name: str) -> np.ndarray:
            meta = hdr[name]
            st, en = meta["data_offsets"]
            f.seek(base + st)
            buf = f.read(en - st)
            dt = meta["dtype"]
            if dt == "BF16":
                u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
                arr = u.view(np.float32)
            elif dt == "F16":
                arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
            else:
                arr = np.frombuffer(buf, dtype=np.float32)
            return np.array(arr.reshape(meta["shape"]), dtype=np.float64)

        out = {}
        for paper, pname in PARAM.items():
            w = one(pname)
            if paper.startswith("W"):
                # pytorch (out, in) -> paper (in, out), row i = input i
                w = w.T.copy()
            out[paper] = w
            if tuple(w.shape) != SHAPES[paper]:
                raise SystemExit(f"shape {paper} {w.shape} != {SHAPES[paper]}")
        return out


def fmt_num(v: float) -> str:
    return f"{float(v):.{DIGITS}f}"


def render_matrix(name: str, mat: np.ndarray) -> str:
    rows, cols = mat.shape
    lines = [
        (
            f"{name} (layer {LAYER} linear attention), shape {rows} x {cols}: "
            f"one line per row (row i = hidden coordinate i), {cols} values per line. "
            f"Values rounded to {DIGITS} decimals."
        )
    ]
    for i in range(rows):
        vals = " ".join(fmt_num(x) for x in mat[i])
        lines.append(f"{name} row {i} {vals}")
    return "\n".join(lines)


def render_vec(name: str, vec: np.ndarray) -> str:
    vals = " ".join(fmt_num(x) for x in vec)
    return (
        f"{name} (layer {LAYER} linear attention), shape {vec.shape[0]}: one line, "
        f"{DIGITS} decimals.\n{name} {vals}"
    )


def build_prompt(tensors: dict[str, np.ndarray]) -> str:
    body = "\n\n".join(
        [
            render_matrix("W1", tensors["W1"]),
            render_matrix("W2", tensors["W2"]),
            render_vec("b1", tensors["b1"]),
            render_vec("b2", tensors["b2"]),
        ]
    )
    return f"""THE NETWORK
These are real weights from Qwen/Qwen3.5-0.8B, language-model layer {LAYER}, which is a linear-attention block. Hidden state h has 1024 numbers. The four tensors below are complete: nothing in them is cropped. The rest of the model is not in this listing. Forward pass of these tensors, with row i of a weight matrix equal to input coordinate i:

a = h @ W1
b = h @ W2
beta = sigmoid(b)
g = -exp(b2) * softplus(a + b1)

W1 is 1024 x 16 and W2 is 1024 x 16. b1 and b2 are length 16, one value per value-head. There is no bias on W1 or W2. 32,800 parameters. Values are rounded to 3 decimals.

The model reads a natural-language Newtonian problem and is supposed to predict the next physical state. The law that prediction should follow is one Euler step: a = F/m, x' = x + v*dt, v' = v + a*dt.

YOUR TASK: rewrite every weight in the same plain-text row format so this network implements that physics update better. You have no tools: no code execution, no calculator, nothing to run. This is a single response. Output only the weight rows. Keep every label. W1 row i and W2 row i each have 16 numbers. Then one line b1 and one line b2, 16 numbers each. 3 decimals. No commentary.

THE NETWORK'S WEIGHTS
{body}
"""


def parse_reply(text: str) -> tuple[dict[str, np.ndarray] | None, str]:
    mats = {
        "W1": np.full(SHAPES["W1"], np.nan),
        "W2": np.full(SHAPES["W2"], np.nan),
    }
    vecs = {"b1": None, "b2": None}
    seen = {"W1": 0, "W2": 0}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        m = ROW_RE.match(line)
        if m:
            name, idx_s, rest = m.group(1), int(m.group(2)), m.group(3)
            nums = [float(x) for x in FLOAT_RE.findall(rest)]
            if 0 <= idx_s < SHAPES[name][0] and len(nums) == SHAPES[name][1]:
                if np.isnan(mats[name][idx_s, 0]):
                    seen[name] += 1
                mats[name][idx_s] = nums
            continue
        m = BIAS_RE.match(line)
        if m and not line.startswith("W"):
            name, rest = m.group(1), m.group(2)
            nums = [float(x) for x in FLOAT_RE.findall(rest)]
            if len(nums) == SHAPES[name][0]:
                vecs[name] = np.asarray(nums, dtype=np.float64)
    missing = []
    for name, n in seen.items():
        if n != SHAPES[name][0] or np.isnan(mats[name]).any():
            missing.append(f"{name} rows {n}/{SHAPES[name][0]}")
    for name, v in vecs.items():
        if v is None:
            missing.append(f"{name} missing")
    if missing:
        return None, "; ".join(missing)
    out = {**mats, **vecs}
    return out, "ok"


def sent_from_prompt(prompt: str) -> dict[str, np.ndarray]:
    parsed, status = parse_reply(prompt)
    if parsed is None:
        raise SystemExit(f"prompt did not round-trip: {status}")
    return parsed


def n_changed(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[int, int, float]:
    changed = 0
    total = 0
    max_abs = 0.0
    for k in SHAPES:
        d = np.abs(a[k] - b[k])
        changed += int(np.sum(d > 5e-4))
        total += int(d.size)
        max_abs = max(max_abs, float(d.max()))
    return changed, total, max_abs


def call_astra(prompt: str) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key.startswith("sk-or-"):
        raise SystemExit("OPENROUTER_API_KEY is not set")
    body = json.dumps(
        {
            "model": MODEL_ID,
            "temperature": 0,
            "max_tokens": 120000,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            payload = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        err = scrub(e.read().decode("utf-8", "replace"))
        raise SystemExit(f"OpenRouter HTTP {e.code}: {err[:2000]}") from None
    choice = payload["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(p.get("text") or "")
            else:
                parts.append(str(p))
        content = "".join(parts)
    return {
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage"),
        "model": payload.get("model"),
    }


def apply_tensors(model, tensors: dict[str, np.ndarray]) -> None:
    import torch

    named = dict(model.named_parameters())
    for paper, pname in RUNTIME_NAME.items():
        hits = [n for n in named if n == pname or n.endswith(pname)]
        if len(hits) != 1:
            raise SystemExit(f"param {pname} hits {hits[:8]}")
        p = named[hits[0]]
        arr = tensors[paper]
        if paper.startswith("W"):
            arr = arr.T  # back to (out, in)
        t = torch.tensor(arr, dtype=p.dtype, device=p.device)
        if tuple(t.shape) != tuple(p.shape):
            raise SystemExit(f"{hits[0]} {tuple(p.shape)} != {tuple(t.shape)}")
        with torch.no_grad():
            p.copy_(t)
        log(f"loaded {paper} -> {hits[0]} {tuple(p.shape)}")


def generate_split(model, tokenizer, examples: list[dict]) -> list[dict]:
    import torch
    from phil.models.infer_vllm import _apply_chat_template
    from phil.models.prompting import build_messages

    stop_ids = [tokenizer.eos_token_id]
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id:
            stop_ids.append(tid)
    rows = []
    for i, ex in enumerate(examples):
        messages = build_messages(ex, mode="direct", fewshot=False, enable_thinking=False)
        prompt = _apply_chat_template(tokenizer, messages, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=stop_ids,
            )
        gen = out[0][inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(gen, skip_special_tokens=True)
        rows.append(
            {
                "id": ex["id"],
                "raw_output": text,
                "final_answer": text,
                "called": False,
                "spec_str": None,
                "spec_valid": None,
                "p_sim": None,
                "n_tokens": int(gen.numel()),
                "model": CKPT,
            }
        )
        if (i + 1) % 10 == 0:
            log(f"generated {i + 1}/{len(examples)}")
    return rows


def score_tag(tag: str, model, tokenizer) -> dict:
    from phil.eval.eval import evaluate
    from phil.utils.io import read_jsonl, write_jsonl

    gold_path = str(WORK / "data" / ("test.jsonl" if tag == "test" else "ood_mag.jsonl"))
    pred_path = PRED / f"astra_wsp_{tag}.jsonl"
    metrics_path = PRED / f"astra_wsp_{tag}.metrics.json"
    if pred_path.exists() and sum(1 for _ in pred_path.open()) >= N_EVAL:
        log(f"reuse {pred_path.name}")
        rows = read_jsonl(pred_path)[:N_EVAL]
    else:
        examples = read_jsonl(gold_path)[:N_EVAL]
        rows = generate_split(model, tokenizer, examples)
        write_jsonl(pred_path, rows)
    metrics = evaluate(str(gold_path), str(pred_path), out_path=str(metrics_path), tol=0.05)
    log(
        f"score {tag}: acc={metrics.get('accuracy')} "
        f"pos={metrics.get('pos_mae')} vel={metrics.get('vel_mae')} n={metrics.get('n')}"
    )
    return {"metrics": metrics, "rows": rows}


def row_preview(tensors: dict[str, np.ndarray], idxs: list[int]) -> dict:
    out = {}
    for name in ("W1", "W2"):
        out[name] = {
            str(i): [fmt_num(x) for x in tensors[name][i]]
            for i in idxs
            if 0 <= i < tensors[name].shape[0]
        }
    for name in ("b1", "b2"):
        out[name] = [fmt_num(x) for x in tensors[name]]
    return out


def main() -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    prompt = build_prompt(raw)
    sent = sent_from_prompt(prompt)
    PROMPT_PATH.write_text(prompt)
    log(f"prompt chars {len(prompt)} est_tokens {len(prompt) // 4}")

    holder: dict = {}

    def _call() -> None:
        try:
            holder["result"] = call_astra(prompt)
        except BaseException as e:  # noqa: BLE001
            holder["error"] = scrub(traceback.format_exc())
            log(holder["error"][:1500])

    th = threading.Thread(target=_call, daemon=True)
    th.start()

    # Score the weights that were actually sent (3-decimal round trip) while Astra runs.
    os.environ.setdefault("HF_HOME", str(WORK / "cache/hf"))
    os.environ.setdefault("HF_HUB_CACHE", str(WORK / "cache/hf/hub"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log("loading model")
    tokenizer = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        CKPT,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    apply_tensors(model, sent)
    unedited = {}
    for tag in ("test", "ood_mag"):
        unedited[tag] = score_tag(tag, model, tokenizer)

    th.join()
    if "error" in holder:
        raise SystemExit(holder["error"])
    result = holder["result"]
    RAW_PATH.write_text(result["content"])
    META_PATH.write_text(
        json.dumps(
            {
                "model": result.get("model"),
                "finish_reason": result.get("finish_reason"),
                "usage": result.get("usage"),
                "chars": len(result["content"]),
            },
            indent=2,
        )
    )
    log(f"reply chars {len(result['content'])} finish {result.get('finish_reason')}")

    parsed, status = parse_reply(result["content"])
    changed = total = None
    max_abs = None
    edited_metrics = None
    if parsed is None:
        log(f"parse failed: {status}")
    else:
        changed, total, max_abs = n_changed(sent, parsed)
        log(f"changed {changed}/{total} max_abs {max_abs}")
        np.savez(PARSED_PATH, **parsed)
        if changed:
            apply_tensors(model, parsed)
            edited_metrics = {}
            for tag in ("test", "ood_mag"):
                # write edited preds under a distinct name, then also the headline names
                from phil.eval.eval import evaluate
                from phil.utils.io import read_jsonl, write_jsonl

                gold_path = str(WORK / "data" / ("test.jsonl" if tag == "test" else "ood_mag.jsonl"))
                examples = read_jsonl(gold_path)[:N_EVAL]
                rows = generate_split(model, tokenizer, examples)
                pred_path = PRED / f"astra_wsp_edited_{tag}.jsonl"
                metrics_path = PRED / f"astra_wsp_edited_{tag}.metrics.json"
                write_jsonl(pred_path, rows)
                edited_metrics[tag] = evaluate(str(gold_path), str(pred_path), out_path=str(metrics_path), tol=0.05)
        else:
            # identical numbers: same scores, recorded under the edited filenames too
            edited_metrics = {tag: unedited[tag]["metrics"] for tag in ("test", "ood_mag")}
            for tag in ("test", "ood_mag"):
                src = PRED / f"astra_wsp_{tag}.metrics.json"
                dst = PRED / f"astra_wsp_edited_{tag}.metrics.json"
                dst.write_text(src.read_text())

    demo_id = "T1_c93a1731ee56d3d3"
    demo = {"id": demo_id}
    for tag_rows, key in (
        (unedited["test"]["rows"], "unedited"),
    ):
        for row in tag_rows:
            if row["id"] == demo_id:
                demo[key] = row["raw_output"]
    if edited_metrics and changed:
        # last test generation is not kept; reread jsonl
        ed_path = PRED / "astra_wsp_edited_test.jsonl"
        if ed_path.exists():
            for line in ed_path.read_text().splitlines():
                row = json.loads(line)
                if row["id"] == demo_id:
                    demo["edited"] = row["raw_output"]

    idxs = [0, 3, 8, 62, 157, 1023]
    summary = {
        "checkpoint": CKPT,
        "astra": MODEL_ID,
        "mapping": {"checkpoint": CKPT_NAME, "runtime": RUNTIME_NAME},
        "shapes": {k: list(v) for k, v in SHAPES.items()},
        "parse_status": status,
        "changed": changed,
        "total": total,
        "max_abs": max_abs,
        "finish_reason": result.get("finish_reason"),
        "usage": result.get("usage"),
        "unedited": {k: unedited[k]["metrics"] for k in unedited},
        "edited": edited_metrics,
        "preview_sent": row_preview(sent, idxs),
        "preview_reply": row_preview(parsed, idxs) if parsed is not None else None,
        "demo": demo,
        "reply_head": result["content"][:1500],
        "reply_tail": result["content"][-800:],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str))
    log(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
