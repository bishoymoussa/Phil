"""API driver (Journey CPU). compute: Astra returns deltas. embed: one round of the edit loop.
OPENROUTER_API_KEY is read from the environment, never written. Hard budget across all calls."""
import argparse, json, os, re, subprocess, sys, urllib.request
from pathlib import Path

MODEL = "openai/gpt-6-astra"
CAP = 16.0
KEY_RE = re.compile(r"sk-[A-Za-z0-9-]+")


def call(prompt, led, effort, max_tokens=32000):
    spent = sum(json.loads(l)["cost"] for l in open(led)) if os.path.exists(led) else 0.0
    if spent + max_tokens * 5e-5 + len(prompt) / 3 * 1e-5 > CAP:
        raise SystemExit(f"budget: spent {spent:.2f}, worst case would pass {CAP}")
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "reasoning": {"effort": effort},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=1800))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: " + KEY_RE.sub("[redacted]", e.read().decode()[:800]))
    u = d.get("usage", {})
    rec = {"model": d.get("model"), "cost": float(u.get("cost", 0)), "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"),
           "finish": d["choices"][0].get("finish_reason")}
    open(led, "a").write(json.dumps(rec) + "\n")
    print("[call]", rec, f"total {spent + rec['cost']:.3f}")
    return d["choices"][0]["message"]["content"] or ""


def compute(a):
    P = json.load(open(f"{a.prep}/prep.json"))
    q = "\n\n".join(f"### Problem {i}\n{p['text'].split('Return JSON')[0].strip()}" for i, p in enumerate(P["problems"]))
    t = call("For each 1D problem below, the object takes the stated number of Euler steps of the stated size, where each step is "
             "x' = x + v*dt (old v), v' = v + (F/m)*dt. Work in SI (m, m/s, kg); convert g, cm, cm/s. For each problem give "
             "dx = final x - initial x and dv = final v - initial v. Reply with only a JSON list of 40 objects "
             '[{"i":0,"dx":...,"dv":...}, ...].\n\n' + q, a.ledger, "medium")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "compute_raw.txt").write_text(t)
    got = {o["i"]: o for o in json.loads(t[t.index("[") : t.rindex("]") + 1])}
    ok = lambda x, y: abs(x - y) <= max(0.05 * abs(y), 1e-3)
    s = [(i in got and ok(got[i]["dx"], p["delta"][0]), i in got and ok(got[i]["dv"], p["delta"][1])) for i, p in enumerate(P["problems"])]
    res = {"n": len(s), "dx_ok": sum(x for x, _ in s), "dv_ok": sum(y for _, y in s), "both_ok": sum(x and y for x, y in s)}
    json.dump(res, open(Path(a.out, "compute.json"), "w"))
    print(res)


INTRO = """TASK. Edit the weights of a small language model, Qwen3.5-0.8B, so that it answers 1D point-mass problems with the right next state. No gradient descent and no optimizer. You write one python block; it runs on CPU and must finish in 10 minutes and 24 GB.

WHAT THE MODEL MUST DO. Prompt: a problem such as
{example}
Correct reply: {gold}
The physics is n Euler steps: x' = x + v*dt (old v), v' = v + (F/m)*dt. You already computed the deltas dx, dv for the 40 problems below (DELTAS[i] = (dx, dv)). The model can copy numbers from the prompt but does not add the delta.

WHAT YOU HAVE (defined in the block already): torch, np, META, DELTAS, LAYERS (0..23),
 load_down(layer) -> current mlp.down_proj.weight, float32 (1024, 3584)
 keys(layer) -> (N, 3584): the input to that down_proj at every answer position of the 40 correct replies (teacher forced). Row j is described by META[j] = {{problem, field ('header'|'position'|'velocity'), token_id (the token that should come next), token, is_number, base_top1 (token id the unedited model predicts), correct_before}}
 background(layer) -> (2000, 3584): keys from other prompts; the edit should leave W @ key nearly unchanged there
 unembed(token_id) -> (1024,): direction that raises that token's logit (tied embedding row)
 save_edit(layer, W): submit the new matrix. Pure scaling of a whole matrix is refused.
N = {N}; {nnum} rows are number tokens, of which the unedited model already gets {nok}. A closed-form associative update works in this interface: solve for dW with dW @ k_j ~ alpha * (u_target - u_base) on the wrong number rows and dW @ b ~ 0 on background and on already-correct rows (ridge, low rank). MLP output is added to the residual stream, then a final RMSNorm precedes the unembedding; residual norms are large, so a useful alpha must be found.

SCORING. The edited model is run greedily on the same 40 train problems (memorised?) and on 50 unseen dev problems (generalised?). "exact" = every number within 5%. You get up to 5 rounds with the scores as feedback. Aim for dev, not only train.
"""


def embed(a):
    P = json.load(open(f"{a.prep}/prep.json"))
    out = Path(a.out)
    nm = [m for m in P["meta"] if m["is_number"]]
    prompt = INTRO.format(example=P["problems"][0]["text"], gold=P["problems"][0]["gold"], N=len(P["meta"]), nnum=len(nm),
                          nok=sum(m["correct_before"] for m in nm))
    base = out / "base.score.json"
    if base.exists():
        prompt += "\nUNEDITED MODEL: " + base.read_text()
    for r in range(1, a.round):
        prompt += f"\n\n=== ROUND {r}: YOUR BLOCK ===\n{(out / f'r{r}.py').read_text()}\n=== KERNEL ===\n{(out / f'r{r}.kernel.txt').read_text()[-2500:]}"
        s = out / f"r{r}.score.json"
        prompt += f"\n=== SCORES ===\n{s.read_text() if s.exists() else 'not scored (block failed)'}"
    prompt += f"\n\nThis is round {a.round} of 5. Write the one ```python block, nothing after it. Do not print tensors; printing a few short diagnostics is fine and you will see them next round."
    (out / f"r{a.round}.prompt.txt").write_text(prompt)
    t = call(prompt, a.ledger, "high")
    (out / f"r{a.round}.raw.txt").write_text(t)
    code = re.search(r"```python\s*(.*?)```", t, re.S)
    if not code:
        (out / f"r{a.round}.py").write_text(""), (out / f"r{a.round}.kernel.txt").write_text("no python block found")
        raise SystemExit("no block")
    (out / f"r{a.round}.py").write_text(code.group(1))
    run_kernel(a, out / f"r{a.round}.py", out / f"r{a.round}.safetensors", out / f"r{a.round}.kernel.txt")


def run_kernel(a, code, weights_out, log, shuffle=False):
    cmd = ["unshare", "-rn", "timeout", "900", sys.executable, "-I", str(Path(__file__).with_name("kernel.py")), a.prep, a.weights,
           str(weights_out), str(code)] + (["shuffle"] if shuffle else [])
    p = subprocess.run(cmd, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "16"})
    Path(log).write_text((p.stdout + "\n" + p.stderr)[-6000:])
    print("kernel rc", p.returncode, (p.stdout + p.stderr)[-400:])


def controls(a):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    out = Path(a.out)
    run_kernel(a, out / f"r{a.round}.py", out / "ctl_shuffle.safetensors", out / "ctl_shuffle.kernel.txt", shuffle=True)
    E, f, R = load_file(out / f"r{a.round}.safetensors"), safe_open(a.weights, "pt"), {}
    g = torch.Generator().manual_seed(0)
    for k, W in E.items():
        o = f.get_tensor(k).float()
        s = torch.linalg.svdvals(W.float() - o)
        n = len(s)
        U, _ = torch.linalg.qr(torch.randn(o.shape[0], n, generator=g))
        V, _ = torch.linalg.qr(torch.randn(o.shape[1], n, generator=g))
        R[k] = (o + U @ torch.diag(s) @ V.T).to(torch.bfloat16).contiguous()
    save_file(R, out / "ctl_random.safetensors")
    print("controls written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compute", "embed", "controls"])
    for x in ("prep", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--weights")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--ledger", default=None)
    a = ap.parse_args()
    a.ledger = a.ledger or str(Path(a.out) / "ledger.jsonl")
    {"compute": compute, "embed": embed, "controls": controls}[a.cmd](a)
