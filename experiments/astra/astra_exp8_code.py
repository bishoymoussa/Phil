import torch

# Conservative, weight-only heuristic: mildly suppress extreme MLP path gains.
# This does not identify a physics circuit or guarantee a task improvement.
# No inference, gradients, training, or protected-tensor edits are used.
torch.set_grad_enabled(False)

names = set(NAMES)
eps = torch.finfo(torch.float32).tiny

for i in range(24):
    prefix = f"model.language_model.layers.{i}.mlp."
    dn = prefix + "down_proj.weight"
    un = prefix + "up_proj.weight"
    gn = prefix + "gate_proj.weight"

    if not {dn, un, gn}.issubset(names):
        continue

    down = load(dn)
    up = load(un)
    gate = load(gn)

    if (
        tuple(down.shape) != (1024, 3584)
        or tuple(up.shape) != (3584, 1024)
        or tuple(gate.shape) != (3584, 1024)
    ):
        continue

    # Each channel's product of incoming and outgoing norms approximates
    # its multiplicative gain in the locally bilinear part of SwiGLU.
    log_gain = (
        torch.linalg.vector_norm(down, dim=0).clamp_min(eps).log()
        + torch.linalg.vector_norm(up, dim=1).clamp_min(eps).log()
        + torch.linalg.vector_norm(gate, dim=1).clamp_min(eps).log()
    )
    del up, gate

    if not torch.isfinite(log_gain).all().item():
        continue

    # Leave at least 99% of channels untouched; reduce the remaining
    # channels by no more than 1%, with data-dependent attenuation.
    cutoff = torch.quantile(log_gain, 0.99)
    excess = (log_gain - cutoff).clamp_min(0.0)
    scale = torch.exp(-0.1 * excess).clamp_min(0.99)
    affected = scale < 1.0

    if not affected.any().item():
        continue

    result = down.clone()
    result[:, affected] = down[:, affected] * scale[affected].unsqueeze(0)
    save_edit(dn, result)
    del down, result
