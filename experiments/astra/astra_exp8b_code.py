import torch

# Conservative, activation-free heuristic: attenuate a small number of
# unusually large individual connections, not entire tensors or columns.
# Physics accuracy cannot be verified without evaluation.
with torch.no_grad():
    for layer in range(8, 16):
        name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
        original = load_original(name)
        w = original.detach().to(device="cpu", dtype=torch.float32).clone()

        row_rms = w.square().mean(dim=1, keepdim=True).sqrt()
        col_rms = w.square().mean(dim=0, keepdim=True).sqrt()
        global_rms = w.square().mean().sqrt()
        expected = (row_rms * col_rms / global_rms.clamp_min(1e-12))
        score = w.abs() / expected.clamp_min(1e-12)

        # Rewrite only 256 of the 3,670,016 entries in each selected matrix.
        values, indices = torch.topk(score.flatten(), k=256, sorted=True)
        strength = (
            0.015625
            + 0.015625
            * (values - values[-1])
            / (values[0] - values[-1]).clamp_min(1e-12)
        )

        flat = w.view(-1)
        delta = -flat[indices] * strength
        flat[indices] += delta
        candidate = w.to(dtype=original.dtype, device=original.device)

        changed = (candidate != original).sum().item()
        if not 0 < changed <= 256:
            raise RuntimeError(f"Unexpected edit size for {name}: {changed}")
        if not torch.isfinite(candidate).all().item():
            raise RuntimeError(f"Nonfinite values in {name}")

        save_edit(name, candidate)
