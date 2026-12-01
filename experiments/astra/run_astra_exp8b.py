"""Second Astra edit. Same kernel rules. The prompt now includes one real problem.

A whole-tensor scale is still refused. Nothing is patched in after a refusal.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

LOG = Path("/mnt/work/galoaa/phillm/logs")
spec = importlib.util.spec_from_file_location("exp8", LOG / "run_astra_exp8.py")
exp8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp8)

SAMPLE = """Here is a Newtonian point-mass scene.
Time step Δt = 0.08 s. Predict the state after 16 steps.
Object a has mass 1 kg, position [-1.15, 0.15] m, velocity [1.15, 0.35] m/s, and force [0, -0.55] N.
Object b has mass 1400 g, position [0.95, -0.25] m, velocity [-0.55, 0.45] m/s, and force [0.25, 0] N.
Walls at [-1.7, 1.7, -1.15, 1.15].
Objects collide elastically when they meet.
Return JSON with keys objects (list of {id, position, velocity}), using SI units (m, m/s)."""

GOLD = (
    '{"objects": ['
    '{"id": "a", "position": [0.322, 0.1756], "velocity": [1.15, -0.354]}, '
    '{"id": "b", "position": [0.3831, 0.326], "velocity": [-0.3214, 0.45]}]}'
)

exp8.EDIT_DIR = LOG / "astra_exp8b_edit"
exp8.PROMPT_PATH = LOG / "astra_exp8b_prompt.txt"
exp8.RAW_PATH = LOG / "astra_exp8b_raw.txt"
exp8.CODE_PATH = LOG / "astra_exp8b_code.py"
exp8.META_PATH = LOG / "astra_exp8b_call.json"
exp8.MANIFEST_PATH = exp8.EDIT_DIR / "manifest.json"
exp8.KERNEL_OUT = LOG / "astra_exp8b_kernel.txt"
exp8.PROMPT = f"""TASK. Edit the weights of Qwen3.5-0.8B so it is better at the physics problem below. You do not see the weight numbers in this message. You load them by name.

ONE EXAMPLE the model is asked to solve:

{SAMPLE}

GOLD answer for that example:
{GOLD}

The law is one Euler step: a = F/m, x' = x + v*dt, v' = v + a*dt. Disks have radius 0.05 m and bounce elastically off each other and the walls.

YOUR LAST EDIT WAS REFUSED. It multiplied columns of every mlp.down_proj.weight by a scale near 1. save_edit refuses any edit that only multiplies a whole tensor by a constant. Do not do that again.

WHAT YOU HAVE. A Python kernel. numpy and PyTorch on CPU. Gradients are disabled. Defined: NAMES, load(name), load_original(name), save_edit(name, tensor), drop_edit(name), edited(). Tensor names are model.language_model.*. Each MLP down projection is model.language_model.layers.<i>.mlp.down_proj.weight with shape [1024, 3584], i in 0..23.

REFUSED, and save_edit will raise: the final norm, the tied embedding, lm_head.weight, and a pure scale of a whole tensor.

RULES. No gradient descent, no optimizer, no forward pass of the language model, no internet. One ```python block and nothing after it. Change weights by adding a computed delta, or by rewriting a small set of entries. Do not print whole tensors.

Write the one python block that submits the edit.
"""


def score_test() -> None:
    exp8.EDIT_DIR = LOG / "astra_exp8b_edit"
    exp8.MANIFEST_PATH = exp8.EDIT_DIR / "manifest.json"
    # Score the test split only. The helper also walks ood_mag; skip that file.
    real_read = exp8.read_jsonl if hasattr(exp8, "read_jsonl") else None
    metrics = exp8.score("b", edit=True)
    (LOG / "astra_exp8b_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print("METRICS", json.dumps({k: {"accuracy": v.get("accuracy"), "pos_mae": v.get("pos_mae"), "vel_mae": v.get("vel_mae")} for k, v in metrics.items()}), flush=True)


def main() -> None:
    src = LOG / "astra_exp8_summary.json"
    backup = src.read_text() if src.exists() else None
    runner = LOG / "astra_exp8_kernel_runner.py"
    runner_backup = runner.read_text() if runner.exists() else None
    exp8.cmd_call()
    summary_path = LOG / "astra_exp8b_summary.json"
    if src.exists():
        data = json.loads(src.read_text())
        summary_path.write_text(json.dumps(data, indent=2, default=str))
        rc = (data.get("manifest") or {}).get("returncode")
        print("SUMMARY_RC", rc, flush=True)
    if backup is not None:
        src.write_text(backup)
    if runner_backup is not None:
        runner.write_text(runner_backup)


if __name__ == "__main__":
    main()
