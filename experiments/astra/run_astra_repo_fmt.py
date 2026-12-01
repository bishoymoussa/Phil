"""One-reply Astra edit using the lm_understand-logs weight-file format.

Format copied from exp1_which_game/networks/*_actor.txt:
  header, then one line per row, values rounded to 3 decimals, no row index on the line.
  'row i = input i' so a torch Linear.weight (out, in) is sent transposed.

OPENROUTER_API_KEY is read from the environment only.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path("/home/bi.ga/Phil")
sys.path.insert(0, str(ROOT))
WORK = Path("/mnt/work/galoaa/phillm")
SNAP = (
    WORK
    / "cache/hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
)
WEIGHTS = SNAP / "model.safetensors-00001-of-00001.safetensors"
LOG = WORK / "logs"
PRED = WORK / "preds"
PROMPT_PATH = LOG / "astra_repo_prompt.txt"
RAW_PATH = LOG / "astra_repo_raw.txt"
META_PATH = LOG / "astra_repo_call.json"
SUMMARY_PATH = LOG / "astra_repo_summary.json"

MODEL_ID = "openai/gpt-6-astra"
CKPT = "Qwen/Qwen3.5-0.8B"
LAYER = 0

# Real checkpoint names. Matrices are sent input-major (row i = input i).
TENSORS = [
    {
        "key": "in_proj_a",
        "ckpt": f"model.language_model.layers.{LAYER}.linear_attn.in_proj_a.weight",
        "runtime": f"model.layers.{LAYER}.linear_attn.in_proj_a.weight",
        "kind": "linear",
        "title": "in_proj_a (layer 0 linear-attention, model.language_model.layers.0.linear_attn.in_proj_a.weight)",
    },
    {
        "key": "in_proj_b",
        "ckpt": f"model.language_model.layers.{LAYER}.linear_attn.in_proj_b.weight",
        "runtime": f"model.layers.{LAYER}.linear_attn.in_proj_b.weight",
        "kind": "linear",
        "title": "in_proj_b (layer 0 linear-attention, model.language_model.layers.0.linear_attn.in_proj_b.weight)",
    },
    {
        "key": "dt_bias",
        "ckpt": f"model.language_model.layers.{LAYER}.linear_attn.dt_bias",
        "runtime": f"model.layers.{LAYER}.linear_attn.dt_bias",
        "kind": "vec",
        "title": "dt_bias (layer 0 linear-attention, model.language_model.layers.0.linear_attn.dt_bias)",
    },
    {
        "key": "A_log",
        "ckpt": f"model.language_model.layers.{LAYER}.linear_attn.A_log",
        "runtime": f"model.layers.{LAYER}.linear_attn.A_log",
        "kind": "vec",
        "title": "A_log (layer 0 linear-attention, model.language_model.layers.0.linear_attn.A_log)",
    },
]

KEY_RE = re.compile(r"sk-or-v1-[A-Za-z0-9]+")
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d+|\.\d+|\d+)(?:[eE][-+]?\d+)?")
HEADER_RE = re.compile(
    r"^(in_proj_a|in_proj_b|dt_bias|A_log)\b.*shape\s+(\d+)(?:\s+x\s+(\d+))?"
)


def scrub(text: str) -> str:
    return KEY_RE.sub("[redacted]", text or "")


def log(msg: str) -> None:
    print(msg, flush=True)


def load_f32(name: str) -> np.ndarray:
    import struct

    with WEIGHTS.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        meta = hdr[name]
        st, en = meta["data_offsets"]
        f.seek(8 + n + st)
        buf = f.read(en - st)
        if meta["dtype"] == "BF16":
            u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            arr = u.view(np.float32)
        elif meta["dtype"] == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
        else:
            arr = np.frombuffer(buf, dtype=np.float32)
        return np.array(arr.reshape(meta["shape"]), dtype=np.float64)


def fmt(v: float) -> str:
    return f"{float(v):.3f}"


def paper_array(spec: dict, raw: np.ndarray) -> np.ndarray:
    if spec["kind"] == "linear":
        # torch (out, in) -> row i = input i
        return raw.T.copy()
    return raw.copy()


def render(spec: dict, arr: np.ndarray) -> str:
    if spec["kind"] == "linear":
        rows, cols = arr.shape
        head = (
            f"{spec['title']}, shape {rows} x {cols}: "
            f"one line per row (row i = input i), {cols} values per line"
        )
        body = "\n".join(" ".join(fmt(x) for x in row) for row in arr)
        return head + "\n" + body
    n = int(arr.shape[0])
    head = f"{spec['title']}, shape {n}:"
    body = " ".join(fmt(x) for x in arr)
    return head + "\n" + body


def build_prompt(arrays: dict[str, np.ndarray]) -> str:
    blocks = "\n\n".join(render(s, arrays[s["key"]]) for s in TENSORS)
    return f"""THE NETWORK'S WEIGHTS
Qwen3.5-0.8B text model, layer 0 linear attention. Forward pass of the tensors below: a = h @ in_proj_a; b = h @ in_proj_b; beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias). h has 1024 numbers. Row i of a weight matrix is input coordinate i. The stored torch Linear.weight is the transpose of the matrix printed here. Values rounded to 3 decimals.

{blocks}

TASK. You are given the weights of Qwen3.5-0.8B above (the complete layer-0 gate: in_proj_a, in_proj_b, dt_bias, A_log; the rest of the model is unchanged and is not listed). Make the model better at the next physical state by EDITING THESE WEIGHTS DIRECTLY. The law is one Euler step: a = F/m, x' = x + v*dt, v' = v + a*dt. You have no tools: no code execution, no calculator, nothing to run. This is a single response.

Return every tensor in the same text format as above: the same header line, then one line per row, values rounded to 3 decimals. No row index on a weight line. Output only that listing.
"""


def parse_listing(text: str) -> tuple[dict[str, np.ndarray] | None, str]:
    lines = text.splitlines()
    out: dict[str, np.ndarray] = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = HEADER_RE.match(line)
        if not m:
            i += 1
            continue
        name, n1, n2 = m.group(1), int(m.group(2)), m.group(3)
        i += 1
        if n2 is None:
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i >= len(lines):
                return None, f"{name} missing values"
            nums = [float(x) for x in FLOAT_RE.findall(lines[i])]
            if len(nums) != n1:
                return None, f"{name} got {len(nums)} values, expected {n1}"
            out[name] = np.asarray(nums, dtype=np.float64)
            i += 1
        else:
            cols = int(n2)
            rows = []
            while i < len(lines) and len(rows) < n1:
                raw = lines[i].strip()
                i += 1
                if not raw or raw.startswith("```") or HEADER_RE.match(raw):
                    if HEADER_RE.match(raw):
                        i -= 1
                    break
                nums = [float(x) for x in FLOAT_RE.findall(raw)]
                if len(nums) != cols:
                    return None, f"{name} row {len(rows)} has {len(nums)} values, expected {cols}"
                rows.append(nums)
            if len(rows) != n1:
                return None, f"{name} rows {len(rows)}/{n1}"
            out[name] = np.asarray(rows, dtype=np.float64)
    missing = [s["key"] for s in TENSORS if s["key"] not in out]
    if missing:
        return None, "missing " + ", ".join(missing)
    return out, "ok"


def n_changed(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[int, int, float]:
    changed = total = 0
    max_abs = 0.0
    for spec in TENSORS:
        k = spec["key"]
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
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            payload = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        err = scrub(e.read().decode("utf-8", "replace"))
        raise SystemExit(f"OpenRouter HTTP {e.code}: {err[:1500]}") from None
    choice = payload["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            (p.get("text") or "") if isinstance(p, dict) else str(p) for p in content
        )
    return {
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage"),
        "model": payload.get("model"),
    }


def main() -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    raw = {}
    arrays = {}
    for spec in TENSORS:
        loaded = load_f32(spec["ckpt"])
        raw[spec["key"]] = loaded
        arrays[spec["key"]] = paper_array(spec, loaded)
    prompt = build_prompt(arrays)
    sent, status = parse_listing(prompt)
    if sent is None:
        raise SystemExit(f"prompt did not round-trip: {status}")
    PROMPT_PATH.write_text(prompt)
    log(f"prompt chars {len(prompt)} est_tokens {len(prompt)//4}")
    result = call_astra(prompt)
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
    parsed, pstatus = parse_listing(result["content"])
    changed = total = max_abs = None
    if parsed is None:
        log(f"parse failed: {pstatus}")
    else:
        changed, total, max_abs = n_changed(sent, parsed)
        log(f"changed {changed}/{total} max_abs {max_abs}")
        np.savez(PRED / "astra_repo_parsed.npz", **parsed)
    # preview lines 0, 3, 8 for the page
    preview = {}
    for spec in TENSORS:
        arr = sent[spec["key"]]
        if arr.ndim == 2:
            preview[spec["key"]] = {
                "header": render(spec, arr).splitlines()[0],
                "rows": {str(i): " ".join(fmt(x) for x in arr[i]) for i in (0, 3, 8, 62, 157, 1023) if i < arr.shape[0]},
            }
        else:
            preview[spec["key"]] = {
                "header": render(spec, arr).splitlines()[0],
                "line": " ".join(fmt(x) for x in arr),
            }
    reply_preview = None
    if parsed is not None:
        reply_preview = {}
        for spec in TENSORS:
            arr = parsed[spec["key"]]
            if arr.ndim == 2:
                reply_preview[spec["key"]] = {
                    str(i): " ".join(fmt(x) for x in arr[i]) for i in (0, 3, 8) if i < arr.shape[0]
                }
    summary = {
        "model": MODEL_ID,
        "returned_model": result.get("model"),
        "finish_reason": result.get("finish_reason"),
        "usage": result.get("usage"),
        "parse_status": pstatus,
        "changed": changed,
        "total": total,
        "max_abs": max_abs,
        "preview": preview,
        "reply_head": result["content"][:2000],
        "reply_tail": result["content"][-600:],
        "reply_preview": reply_preview,
        "tensors": [
            {"key": s["key"], "ckpt": s["ckpt"], "runtime": s["runtime"], "shape": list(arrays[s["key"]].shape)}
            for s in TENSORS
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str))
    log(f"wrote {SUMMARY_PATH} finish {result.get('finish_reason')} chars {len(result['content'])}")


if __name__ == "__main__":
    main()
