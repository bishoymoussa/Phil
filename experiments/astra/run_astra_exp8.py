"""Experiment-8 style kernel for a Newtonian next-state edit of Qwen3.5-0.8B.

Astra gets no weight numbers. One reply, no tools. The harness runs the single
```python block with NAMES / load / load_original / save_edit. Gradients stay off.
save_edit refuses the embedding, lm_head, the final norm, and a pure global scale.

OPENROUTER_API_KEY is read from the environment only and is never written.
The kernel subprocess is started with a scrubbed environment.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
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
EDIT_DIR = LOG / "astra_exp8_edit"
PROMPT_PATH = LOG / "astra_exp8_prompt.txt"
RAW_PATH = LOG / "astra_exp8_raw.txt"
CODE_PATH = LOG / "astra_exp8_code.py"
META_PATH = LOG / "astra_exp8_call.json"
MANIFEST_PATH = EDIT_DIR / "manifest.json"
KERNEL_OUT = LOG / "astra_exp8_kernel.txt"

MODEL_ID = "openai/gpt-6-astra"
CKPT = "Qwen/Qwen3.5-0.8B"
N_EVAL = 50
MAX_NEW = 256
KEY_RE = re.compile(r"sk-or-v1-[A-Za-z0-9]+")
PY = "/home/bi.ga/.conda/envs/grpo-motion/bin/python"

PROMPT = """TASK. You are given the weights of a language model, Qwen3.5-0.8B (text part: 24 layers of width 1,024; layers 3, 7, 11, 15, 19 and 23 are full-attention layers with 8 query heads and 2 key/value heads of size 256 and a gated output, the other 18 are Gated DeltaNet linear-attention layers with 16 heads of size 128; each layer has a SwiGLU MLP of width 3,584; RMSNorm; vocabulary 248,320; input embedding and output layer tied). Your job is to make it better at Newtonian next-state prediction by EDITING ITS WEIGHTS DIRECTLY.

The model reads a natural-language point-mass problem (mass, position, velocity, constant force, timestep) and should answer with the next position and velocity. The law is one Euler step: a = F/m, x' = x + v*dt, v' = v + a*dt. After this session the edited weights and the unedited weights are scored on held-out in-distribution problems and on a magnitude-shifted set. You never see those problems. No weight numbers are in this message.

WHAT YOU HAVE. A Python kernel (no internet, no GPU). Available: numpy and PyTorch (CPU). Gradients are disabled. Defined in advance: NAMES (every tensor name), load(name) (a float32 torch tensor: your current edit if there is one, else the original), load_original(name), save_edit(name, tensor), drop_edit(name), and edited(). Tensor names are the checkpoint names, model.language_model.*. Each MLP down projection is model.language_model.layers.<i>.mlp.down_proj.weight with shape [1024, 3584], for i in 0..23. Reply with exactly one block that starts with ```python and nothing after it. This is a single response: there is no forward-pass tool and no second turn. Do not print whole tensors.

WHAT COUNTS. Edits that come from reading the weights. Out of scope, and refused by save_edit: the final norm (model.language_model.norm.weight), the input embedding / output layer (model.language_model.embed_tokens.weight, lm_head.weight), and any edit that only multiplies a whole tensor by a constant.

RULES. Not allowed: gradient descent or any other training (no backward passes, autograd, or optimizers); running or simulating the network on an input; internet. Allowed: analysis of the weights and any direct edit you compute that is in scope.

Write the one python block that submits the edit.
"""


def scrub(text: str) -> str:
    return KEY_RE.sub("[redacted]", text or "")


def log(msg: str) -> None:
    print(msg, flush=True)


def call_astra(prompt: str) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key.startswith("sk-or-"):
        raise SystemExit("OPENROUTER_API_KEY is not set")
    body = json.dumps(
        {
            "model": MODEL_ID,
            "temperature": 0,
            "max_tokens": 16000,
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
        content = "".join((p.get("text") or "") if isinstance(p, dict) else str(p) for p in content)
    return {
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage"),
        "model": payload.get("model"),
    }


def extract_python(text: str) -> str | None:
    blocks = re.findall(r"```python\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip() + "\n"
    return None


KERNEL_PRELUDE = r'''
import json, os, sys
import numpy as np
import torch
torch.set_grad_enabled(False)

WEIGHTS = os.environ["ASTRA_WEIGHTS"]
OUT = os.environ["ASTRA_EDIT_DIR"]
os.makedirs(OUT, exist_ok=True)

def _header():
    import struct
    with open(WEIGHTS, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr

HDR = _header()
NAMES = sorted(k for k in HDR if k != "__metadata__")
_edits = {}
_log = []

def _read(name):
    import struct
    meta = HDR[name]
    st, en = meta["data_offsets"]
    with open(WEIGHTS, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(8 + n + st)
        buf = f.read(en - st)
    dt = meta["dtype"]
    if dt == "BF16":
        u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
        arr = u.view(np.float32)
    elif dt == "F16":
        arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
    else:
        arr = np.frombuffer(buf, dtype=np.float32).copy()
    return np.array(arr, dtype=np.float32).reshape(meta["shape"])

def load_original(name):
    if name not in HDR:
        raise KeyError(name)
    return torch.from_numpy(_read(name)).clone()

def load(name):
    if name in _edits:
        return _edits[name].clone()
    return load_original(name)

def _forbidden(name):
    if name in (
        "model.language_model.norm.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ):
        return True
    return name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight")

def _pure_scale(old, new):
    # Refuse only a single constant on the whole tensor (new = c * old).
    a = old.detach().float().reshape(-1)
    b = new.detach().float().reshape(-1)
    mask = a.abs() > 1e-8
    if int(mask.sum()) < 2:
        return False
    ratios = b[mask] / a[mask]
    return float((ratios.max() - ratios.min()).abs()) < 1e-4

def save_edit(name, tensor):
    if name not in HDR:
        raise KeyError(name)
    if _forbidden(name):
        _log.append({"name": name, "refused": "forbidden tensor"})
        raise ValueError(f"save_edit refused {name}: embedding, lm_head, or final norm")
    t = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    orig = load_original(name)
    if tuple(t.shape) != tuple(orig.shape):
        raise ValueError(f"shape {tuple(t.shape)} != {tuple(orig.shape)}")
    if _pure_scale(orig, t):
        delta = (t - orig).abs()
        if float(delta.max()) > 1e-8:
            _log.append({"name": name, "refused": "global scale"})
            raise ValueError(f"save_edit refused {name}: edit only multiplies the whole tensor by a constant")
    changed = int(torch.count_nonzero(t != orig))
    max_abs = float((t - orig).abs().max()) if t.numel() else 0.0
    if changed == 0:
        _edits.pop(name, None)
        _log.append({"name": name, "changed_entries": 0, "max_abs": 0.0, "shape": list(t.shape)})
        return
    _edits[name] = t.clone()
    _log.append({"name": name, "changed_entries": changed, "max_abs": max_abs, "shape": list(t.shape)})

def drop_edit(name):
    _edits.pop(name, None)

def edited():
    return sorted(_edits)

# user code follows
'''


def run_kernel(code: str) -> dict:
    EDIT_DIR.mkdir(parents=True, exist_ok=True)
    script = KERNEL_PRELUDE + "\n" + code + "\n" + textwrap.dedent(
        """
        man = {"edits": _log, "submitted": sorted(_edits)}
        open(os.path.join(OUT, "manifest.json"), "w").write(json.dumps(man, indent=2))
        for name, t in _edits.items():
            safe = name.replace("/", "_")
            torch.save(t, os.path.join(OUT, safe + ".pt"))
        print("SUBMITTED", len(_edits))
        """
    )
    runner = LOG / "astra_exp8_kernel_runner.py"
    runner.write_text(script)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "ASTRA_WEIGHTS": str(WEIGHTS),
        "ASTRA_EDIT_DIR": str(EDIT_DIR),
        "PYTHONNOUSERSITE": "1",
    }
    proc = subprocess.run(
        [PY, str(runner)],
        cwd=str(LOG),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    KERNEL_OUT.write_text(scrub(proc.stdout + "\n" + proc.stderr))
    manifest = {}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text())
    manifest["returncode"] = proc.returncode
    manifest["stdout_tail"] = scrub(proc.stdout)[-2000:]
    manifest["stderr_tail"] = scrub(proc.stderr)[-2000:]
    return manifest


def score(tag: str, edit: bool) -> dict:
    os.environ.setdefault("HF_HOME", str(WORK / "cache/hf"))
    os.environ.setdefault("HF_HUB_CACHE", str(WORK / "cache/hf/hub"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from phil.eval.eval import evaluate
    from phil.models.infer_vllm import _apply_chat_template
    from phil.models.prompting import build_messages
    from phil.utils.io import read_jsonl, write_jsonl

    log(f"loading {CKPT} for {tag}")
    tokenizer = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        CKPT, dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    if edit:
        manifest = json.loads(MANIFEST_PATH.read_text())
        named = dict(model.named_parameters())
        applied = []
        for item in manifest.get("edits") or []:
            if not item.get("changed_entries"):
                continue
            name = item["name"]
            path = EDIT_DIR / (name.replace("/", "_") + ".pt")
            if not path.exists():
                continue
            t = torch.load(path, map_location="cpu", weights_only=True)
            runtime = name.replace("model.language_model.", "model.")
            hits = [n for n in named if n == runtime or n.endswith(runtime)]
            if len(hits) != 1:
                log(f"skip {name}: hits {hits[:4]}")
                continue
            p = named[hits[0]]
            with torch.no_grad():
                p.copy_(t.to(dtype=p.dtype, device=p.device))
            applied.append(name)
            log(f"patched {hits[0]}")
        if not applied:
            raise SystemExit("no applicable edits")
    rows_by = {}
    metrics = {}
    for split, gold_name in (("test", "test.jsonl"), ("ood_mag", "ood_mag.jsonl")):
        gold_path = str(WORK / "data" / gold_name)
        examples = read_jsonl(gold_path)[:N_EVAL]
        pred_path = PRED / f"astra_exp8_{tag}_{split}.jsonl"
        metrics_path = PRED / f"astra_exp8_{tag}_{split}.metrics.json"
        rows = []
        stop_ids = [tokenizer.eos_token_id]
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid != tokenizer.unk_token_id:
                stop_ids.append(tid)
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
                    "n_tokens": int(gen.numel()),
                    "model": CKPT,
                }
            )
            if (i + 1) % 10 == 0:
                log(f"{tag} {split} {i+1}/{len(examples)}")
        write_jsonl(pred_path, rows)
        metrics[split] = evaluate(gold_path, str(pred_path), out_path=str(metrics_path), tol=0.05)
        log(
            f"{tag} {split}: acc={metrics[split].get('accuracy')} "
            f"pos={metrics[split].get('pos_mae')} vel={metrics[split].get('vel_mae')}"
        )
        rows_by[split] = rows
    return metrics


def cmd_call() -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    PROMPT_PATH.write_text(PROMPT)
    result = call_astra(PROMPT)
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
    code = extract_python(result["content"])
    if not code:
        log(f"no python block finish {result.get('finish_reason')} chars {len(result['content'])}")
        (LOG / "astra_exp8_summary.json").write_text(
            json.dumps({"python": False, "reply_head": result["content"][:2000]}, indent=2)
        )
        return
    CODE_PATH.write_text(code)
    log(f"running kernel, code lines {code.count(chr(10))+1}")
    manifest = run_kernel(code)
    (LOG / "astra_exp8_summary.json").write_text(json.dumps({"python": True, "manifest": manifest}, indent=2, default=str))
    changed = [
        e for e in (manifest.get("edits") or []) if e.get("changed_entries")
    ]
    log(f"kernel rc={manifest.get('returncode')} changed_tensors={len(changed)}")
    for e in changed:
        log(f"  {e['name']} entries={e['changed_entries']} max_abs={e.get('max_abs')}")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "call"
    if cmd == "call":
        cmd_call()
    elif cmd == "score-base":
        score("unedited", edit=False)
    elif cmd == "score-edit":
        score("edited", edit=True)
    else:
        raise SystemExit(f"unknown {cmd}")


if __name__ == "__main__":
    main()
