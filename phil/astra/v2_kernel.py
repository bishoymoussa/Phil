"""GPU kernel for the final Astra attempt: Astra's block may run forward passes and read activations while it edits.

No gradients, no optimizer. The block is checked (imports, attributes) before it runs. Edited tensors are saved;
scoring happens later in a separate process."""
import ast, json, re, sys, time

import torch
from safetensors.torch import save_file

PROBLEMS, OUT, CODE = sys.argv[1:4]
src = open(CODE).read()
ALLOWED = {"torch", "math", "numpy", "re", "json", "random", "itertools", "collections", "time", "typing"}
BAD_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "breakpoint", "getattr", "setattr", "vars"}
BAD_ATTRS = {"backward", "autograd", "optim", "enable_grad", "requires_grad_", "save", "load", "hub", "system", "func"}
for n in ast.walk(ast.parse(src)):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("set_grad_enabled", "inference_mode"):
        if n.args and not (isinstance(n.args[0], ast.Constant) and n.args[0].value is (n.func.attr == "inference_mode")):
            raise SystemExit("refused: turning gradients on")  # disabling them is fine
    if isinstance(n, ast.Import) and any(a.name.split(".")[0] not in ALLOWED or "optim" in a.name for a in n.names):
        raise SystemExit("refused import: " + ", ".join(a.name for a in n.names))
    if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] not in ALLOWED:
        raise SystemExit(f"refused import: {n.module}")
    if isinstance(n, ast.Name) and n.id in BAD_NAMES:
        raise SystemExit(f"refused name: {n.id}")
    if isinstance(n, ast.Attribute) and (n.attr in BAD_ATTRS or (n.attr.startswith("__") and n.attr != "__name__")):
        raise SystemExit(f"refused attribute: {n.attr}")

torch.set_grad_enabled(False)
from phil.models.infer_batched import generate, load  # noqa: E402

model, tok = load("Qwen/Qwen3.5-0.8B")
TRAIN = json.load(open(PROBLEMS))["train"]
PARAMS = {n: p for n, p in model.named_parameters() if p.dim() == 2 and "embed" not in n and "lm_head" not in n and "visual" not in n}
ORIG = {n: p.detach().clone() for n, p in PARAMS.items()}
LIMIT = {"prompts": 6000, "seconds": 900}
USED = {"prompts": 0}
T0 = time.time()


def _spend(n):
    USED["prompts"] += n
    if USED["prompts"] > LIMIT["prompts"] or time.time() - T0 > LIMIT["seconds"]:
        raise RuntimeError(f"forward budget used: {USED['prompts']} prompts, {time.time()-T0:.0f}s")


def names():
    return {n: tuple(p.shape) for n, p in PARAMS.items()}


def get(name):
    return PARAMS[name].detach().clone()


def set_weight(name, W):
    if W.shape != PARAMS[name].shape or not torch.isfinite(W).all():
        raise ValueError("bad shape or nonfinite")
    PARAMS[name].data.copy_(W.to(PARAMS[name].dtype))


def original(name):
    return ORIG[name].clone()


def run(problems, max_new=96):
    """Greedy replies for a list of TRAIN problems, with the current weights."""
    _spend(len(problems))
    return [r["text"] for r in generate(model, tok, [p["prompt"] for p in problems], batch=64, max_new=max_new, log=False)]


def trace(problem, text=None, inputs_of=()):
    """One teacher-forced pass over prompt + text (default: the gold reply). Returns token ids, prompt length, logits
    (seq, vocab), residual states per layer [(seq, 1024)], and the input of each named linear weight in inputs_of."""
    _spend(1)
    ids = tok(problem["prompt"], add_special_tokens=False)["input_ids"]
    rep = tok(problem["gold"] if text is None else text, add_special_tokens=False)["input_ids"]
    grabbed, hooks = {}, []
    mods = dict(model.named_modules())
    for n in inputs_of:
        hooks.append(mods[n.removesuffix(".weight")].register_forward_pre_hook(lambda m, x, n=n: grabbed.__setitem__(n, x[0][0].detach().float())))
    out = model(torch.tensor([ids + rep], device=model.device), output_hidden_states=True, use_cache=False)
    for h in hooks:
        h.remove()
    return {"ids": ids + rep, "prompt_len": len(ids), "logits": out.logits[0].float(), "hidden": [h[0].float() for h in out.hidden_states], "inputs": grabbed}


def token(s):
    return tok(s, add_special_tokens=False)["input_ids"]


def text_of(ids):
    return tok.decode(ids)


def unembed():
    return model.get_input_embeddings().weight.detach().float()


ns = dict(torch=torch, TRAIN=TRAIN, names=names, get=get, set_weight=set_weight, original=original, run=run, trace=trace, token=token,
          text_of=text_of, unembed=unembed, USED=USED)
err = None
try:
    exec(compile(src, "astra_block", "exec"), ns)
except Exception as e:  # keep whatever weights were set before the error
    import traceback

    err = "".join(traceback.format_exception(e))[-1500:]
    print("BLOCK_ERROR", err)
ed = {n: p.detach().float().cpu().contiguous() for n, p in PARAMS.items() if not torch.equal(p.detach(), ORIG[n])}
rep = {n: round(float((ed[n].to(ORIG[n].device) - ORIG[n].float()).norm() / ORIG[n].float().norm()), 4) for n in ed}
print("KERNEL_EDITS", len(ed), json.dumps(dict(list(rep.items())[:12])), "prompts", USED["prompts"], f"{time.time()-T0:.0f}s")
if ed:
    save_file(ed, OUT)
