"""Frozen Rational Euler–Impulse Adapter (FREIA).

Closed-form Newtonian weights from openai/gpt-6-astra-pro
(see logs/astra_physics_weights.md). Buffers are set, never trained:

  a = A F / m                         A = I
  [x*, v*] = E [x, v, dt*v, dt*a]     explicit Euler, old velocity
  u' = C b / (mi + mj)                1D elastic normal map, e = 1
  v' = R [v, du * n]
  v_wall = H_axis v                   Householder flip on the hit axis

Event *timing* follows the PhiLLM generator (constant-velocity quadratic
contacts, radius 0.05, earliest event, 1e-9 separation). Velocity updates
go through the tensors above, not through phil.sim.simulator.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from phil.eval.eval import evaluate
from phil.utils.io import read_jsonl, write_json, write_jsonl

EPS = 1e-12
DYNAMICAL = ("A", "E", "Dx", "C", "Du", "R", "H")


class FrozenNewton(torch.nn.Module):
    """Analytic d-dimensional Newtonian update. d in {1, 2}."""

    def __init__(self, d: int):
        super().__init__()
        if d not in (1, 2):
            raise ValueError(f"FREIA supports dim 1 or 2, got {d}")
        self.d = d
        eye = torch.eye(d, dtype=torch.float64)
        zero = torch.zeros_like(eye)
        eye2 = torch.eye(2, dtype=torch.float64)
        self.register_buffer("A", eye.clone())
        self.register_buffer(
            "E",
            torch.cat(
                [
                    torch.cat([eye, zero, eye, zero], dim=1),
                    torch.cat([zero, eye, zero, eye], dim=1),
                ],
                dim=0,
            ),
        )
        self.register_buffer("Dx", torch.cat([-eye, eye], dim=1))
        self.register_buffer(
            "C",
            torch.tensor(
                [
                    [1.0, -1.0, 0.0, 2.0],
                    [2.0, 0.0, -1.0, 1.0],
                ],
                dtype=torch.float64,
            ),
        )
        self.register_buffer("Du", torch.cat([-eye2, eye2], dim=1))
        self.register_buffer("R", torch.cat([eye, eye], dim=1))
        self.register_buffer(
            "H",
            torch.stack([eye - 2.0 * torch.outer(eye[a], eye[a]) for a in range(d)]),
        )
        # Generator geometry, not part of the dynamical law (not shuffled).
        self.register_buffer("radius", torch.tensor(0.05, dtype=torch.float64))
        self.register_buffer("sep", torch.tensor(1e-9, dtype=torch.float64))
        self.eval()
        for p in self.buffers():
            p.requires_grad_(False)

    def acceleration(self, force: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
        # force (..., d), mass (...), A = I so this is F/m exactly.
        return F.linear(force, self.A) * mass.reciprocal().unsqueeze(-1)

    def euler(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        acceleration: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt_t = torch.tensor(dt, dtype=torch.float64, device=x.device)
        q = torch.cat([x, v, dt_t * v, dt_t * acceleration], dim=-1)
        y = F.linear(q, self.E)
        x_new, v_new = y.split(self.d, dim=-1)
        return x_new, v_new

    def contact_normal(
        self,
        xi: torch.Tensor,
        xj: torch.Tensor,
        vi: torch.Tensor,
        vj: torch.Tensor,
    ) -> torch.Tensor | None:
        delta = F.linear(torch.cat([xi, xj], dim=-1), self.Dx)
        dist = torch.linalg.vector_norm(delta)
        if float(dist) < EPS:
            delta = F.linear(torch.cat([vi, vj], dim=-1), self.Dx)
            dist = torch.linalg.vector_norm(delta)
            if float(dist) < EPS:
                return None
        return delta / dist

    def collide(
        self,
        xi: torch.Tensor,
        xj: torch.Tensor,
        vi: torch.Tensor,
        vj: torch.Tensor,
        mi: torch.Tensor,
        mj: torch.Tensor,
        normal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if normal is None:
            normal = self.contact_normal(xi, xj, vi, vj)
            if normal is None:
                return None
        u = torch.stack(
            [
                (vi * normal).sum(dim=-1),
                (vj * normal).sum(dim=-1),
            ],
            dim=-1,
        )
        masses = torch.stack([mi, mj], dim=-1)
        features = (u[..., :, None] * masses[..., None, :]).flatten(-2)
        up = F.linear(features, self.C) * masses.sum(dim=-1, keepdim=True).reciprocal()
        du = F.linear(torch.cat([u, up], dim=-1), self.Du)
        vi_new = F.linear(torch.cat([vi, du[..., 0, None] * normal], dim=-1), self.R)
        vj_new = F.linear(torch.cat([vj, du[..., 1, None] * normal], dim=-1), self.R)
        return vi_new, vj_new

    def wall_velocity(self, v: torch.Tensor, axis: int) -> torch.Tensor:
        return F.linear(v, self.H[axis])


def shuffle_dynamical_(law: FrozenNewton, seed: int = 0) -> FrozenNewton:
    """Permute entries of the law tensors. Geometry buffers stay put."""
    g = torch.Generator()
    g.manual_seed(seed)
    with torch.no_grad():
        for name in DYNAMICAL:
            buf = getattr(law, name)
            flat = buf.reshape(-1).clone()
            perm = torch.randperm(flat.numel(), generator=g)
            buf.copy_(flat[perm].reshape(buf.shape))
    return law


def _as_f64(rows: list[list[float]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float64)


def scene_kind(spec: dict[str, Any]) -> str:
    n = len(spec["objects"])
    walls = spec.get("walls") is not None
    pairs = bool(spec.get("collisions", True)) and n > 1
    if walls and pairs:
        return "walls+pairs"
    if walls:
        return "walls"
    if pairs:
        return "pairs"
    return "event_free"


def _wall_times(pos, vel, walls, dim: int) -> list[tuple[float, str, int, int]]:
    events: list[tuple[float, str, int, int]] = []
    for i in range(pos.shape[0]):
        for axis in range(dim):
            lo = float(walls[2 * axis])
            hi = float(walls[2 * axis + 1])
            x = float(pos[i, axis])
            v = float(vel[i, axis])
            if abs(v) < EPS:
                continue
            t = (lo - x) / v if v < 0 else (hi - x) / v
            if t > EPS:
                events.append((t, "wall", i, axis))
    return events


def _pair_times(pos, vel, radius: float) -> list[tuple[float, str, int, int]]:
    events: list[tuple[float, str, int, int]] = []
    n = pos.shape[0]
    diam = (2.0 * radius) ** 2
    for i in range(n):
        for j in range(i + 1, n):
            dx = pos[i] - pos[j]
            dv = vel[i] - vel[j]
            a = float(torch.dot(dv, dv))
            if a < EPS:
                continue
            b = 2.0 * float(torch.dot(dx, dv))
            c = float(torch.dot(dx, dx)) - diam
            disc = b * b - 4.0 * a * c
            if disc < 0.0:
                continue
            sqrt_disc = disc ** 0.5
            for sign in (-1.0, 1.0):
                t = (-b + sign * sqrt_disc) / (2.0 * a)
                if t > EPS and float(torch.dot(dx, dv)) < 0.0:
                    events.append((t, "pair", i, j))
                    break
    return events


def rollout(law: FrozenNewton, spec: dict[str, Any]) -> dict[str, Any]:
    """One scene. `law.d` must equal spec['dim']."""
    dim = int(spec["dim"])
    if dim != law.d:
        raise ValueError(f"law dim {law.d} != spec dim {dim}")
    objs = spec["objects"]
    x = _as_f64([list(o["position"]) for o in objs])
    v = _as_f64([list(o["velocity"]) for o in objs])
    m = torch.tensor([float(o["mass"]) for o in objs], dtype=torch.float64)
    force_rows = []
    for o in objs:
        f = o.get("force")
        force_rows.append([0.0] * dim if f is None else [float(c) for c in f])
    force = _as_f64(force_rows)
    g = spec.get("gravity")
    if g is not None:
        force = force + m[:, None] * torch.tensor(list(g), dtype=torch.float64)
    a = law.acceleration(force, m)
    walls = spec.get("walls")
    do_pairs = bool(spec.get("collisions", True)) and len(objs) > 1
    radius = float(law.radius)
    sep = float(law.sep)
    k = int(spec["horizon"])
    dt = float(spec["dt"])
    n_collisions = 0

    for _ in range(k):
        remaining = dt
        safety = 0
        while remaining > EPS and safety < 10_000:
            safety += 1
            events: list[tuple[float, str, int, int]] = []
            if walls is not None:
                events.extend(_wall_times(x, v, walls, dim))
            if do_pairs:
                events.extend(_pair_times(x, v, radius))
            events = [e for e in events if e[0] <= remaining + EPS]
            if not events:
                x, v = law.euler(x, v, a, remaining)
                break
            events.sort(key=lambda e: e[0])
            t_hit, kind, i, j = events[0]
            t_hit = max(0.0, min(t_hit, remaining))
            if t_hit > EPS:
                x, v = law.euler(x, v, a, t_hit)
                remaining -= t_hit
            if kind == "wall":
                v = v.clone()
                v[i] = law.wall_velocity(v[i], j)
                if walls is not None:
                    lo = float(walls[2 * j])
                    hi = float(walls[2 * j + 1])
                    x = x.clone()
                    xa = float(x[i, j])
                    x[i, j] = lo + sep if abs(xa - lo) < abs(xa - hi) else hi - sep
            else:
                updated = law.collide(x[i], x[j], v[i], v[j], m[i], m[j])
                if updated is not None:
                    vi_new, vj_new = updated
                    v = v.clone()
                    v[i] = vi_new
                    v[j] = vj_new
                    normal = law.contact_normal(x[i], x[j], v[i], v[j])
                    # Separation uses the pre-impulse geometry. Recompute from Dx on positions.
                    delta = F.linear(torch.cat([x[i], x[j]], dim=-1), law.Dx)
                    dist = torch.linalg.vector_norm(delta)
                    if float(dist) > EPS:
                        nrm = delta / dist
                        x = x.clone()
                        x[i] = x[i] - sep * nrm
                        x[j] = x[j] + sep * nrm
                    elif normal is not None:
                        x = x.clone()
                        x[i] = x[i] - sep * normal
                        x[j] = x[j] + sep * normal
            n_collisions += 1
    return {
        "objects": [
            {
                "id": objs[i]["id"],
                "position": [float(t) for t in x[i].tolist()],
                "velocity": [float(t) for t in v[i].tolist()],
            }
            for i in range(len(objs))
        ],
        "n_collisions": n_collisions,
    }


def laws_for(dims: set[int], *, shuffle: bool, seed: int = 0) -> dict[int, FrozenNewton]:
    out: dict[int, FrozenNewton] = {}
    for d in sorted(dims):
        law = FrozenNewton(d)
        if shuffle:
            shuffle_dynamical_(law, seed=seed + d)
        out[d] = law
    return out


def predict_split(
    rows: list[dict[str, Any]],
    *,
    shuffle: bool,
    seed: int = 0,
) -> list[dict[str, Any]]:
    dims = {int(r["gold_spec"]["dim"]) for r in rows if r.get("task_type") == "T1"}
    laws = laws_for(dims, shuffle=shuffle, seed=seed)
    preds: list[dict[str, Any]] = []
    tag = "freia_shuffled" if shuffle else "freia"
    for row in rows:
        base = {
            "id": row["id"],
            "called": False,
            "spec_str": None,
            "spec_valid": None,
            "p_sim": None,
            "n_tokens": 0,
            "model": "freia",
            "adapter": tag,
        }
        if row.get("task_type") != "T1":
            base["raw_output"] = ""
            base["final_answer"] = ""
            preds.append(base)
            continue
        spec = row["gold_spec"]
        ans = rollout(laws[int(spec["dim"])], spec)
        text = json.dumps({"objects": ans["objects"]})
        base["raw_output"] = text
        base["final_answer"] = text
        base["n_collisions"] = ans["n_collisions"]
        base["scene_kind"] = scene_kind(spec)
        preds.append(base)
    return preds


def _kind_breakdown(gold_rows: list[dict[str, Any]], metrics_scores_path: str | None = None) -> dict[str, int]:
    c: Counter[str] = Counter()
    for r in gold_rows:
        if r.get("task_type") != "T1":
            continue
        c[scene_kind(r["gold_spec"])] += 1
    return dict(c)


def run_eval(
    data_dir: Path,
    pred_dir: Path,
    *,
    limit: int = 50,
    splits: tuple[str, ...] = ("test", "ood_mag"),
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "method": "FREIA",
        "model_consulted": "openai/gpt-6-astra-pro",
        "weights": "analytic buffers A,E,Dx,C,Du,R,H (not trained)",
        "limit": limit,
        "lora_4b_reference": {
            "id_exact": 0.42,
            "id_t1_exact": 0.46875,
            "id_n": 50,
            "id_t1_n": 32,
            "ood_mag_exact": 0.0,
            "ood_mag_pos_mae": 7.074563384938331,
            "ood_mag_vel_mae": 34.678968710462016,
            "ood_mag_n": 50,
        },
        "splits": {},
    }
    for split in splits:
        gold_path = data_dir / f"{split}.jsonl"
        gold_rows = read_jsonl(gold_path)[:limit]
        kinds = _kind_breakdown(gold_rows)
        for shuffle, tag in ((False, "freia"), (True, "freia_shuffled")):
            preds = predict_split(gold_rows, shuffle=shuffle, seed=0)
            pred_path = pred_dir / f"physics_weights_{tag}_{split}.jsonl"
            metrics_path = pred_dir / f"physics_weights_{tag}_{split}.metrics.json"
            write_jsonl(pred_path, preds)
            # evaluate() reads files; write a temp gold slice so n matches LoRA's first-50 protocol.
            gold_slice = pred_dir / f"_gold_slice_{split}.jsonl"
            write_jsonl(gold_slice, gold_rows)
            metrics = evaluate(str(gold_slice), str(pred_path), out_path=str(metrics_path))
            metrics["scene_kinds_t1"] = kinds
            metrics["method"] = tag
            metrics["shuffle"] = shuffle
            write_json(metrics_path, metrics)
            summary["splits"][f"{tag}_{split}"] = {
                "accuracy": metrics.get("accuracy"),
                "pos_mae": metrics.get("pos_mae"),
                "vel_mae": metrics.get("vel_mae"),
                "n": metrics.get("n"),
                "by_task": metrics.get("by_task"),
                "scene_kinds_t1": kinds,
                "metrics_path": str(metrics_path),
                "pred_path": str(pred_path),
            }
        gold_slice.unlink(missing_ok=True)
    # Persist the intact law so the tensors are an artifact, not only code.
    ckpt = Path("/mnt/work/galoaa/phillm/checkpoints/freia")
    ckpt.mkdir(parents=True, exist_ok=True)
    for d, law in laws_for({1, 2}, shuffle=False).items():
        torch.save(law.state_dict(), ckpt / f"freia_d{d}.pt")
    summary["checkpoints"] = [str(ckpt / "freia_d1.pt"), str(ckpt / "freia_d2.pt")]
    summary_path = pred_dir / "physics_weights_freia_summary.json"
    write_json(summary_path, summary)
    return summary


def _toy_euler_check() -> None:
    """Astra identity: event-free explicit Euler must match the closed form."""
    law = FrozenNewton(1)
    m, x0, v0, f, dt, k = 2.0, 1.0, -0.5, 4.0, 0.1, 3
    spec = {
        "dim": 1,
        "dt": dt,
        "horizon": k,
        "objects": [
            {"id": "o0", "mass": m, "position": [x0], "velocity": [v0], "force": [f]}
        ],
        "walls": None,
        "collisions": False,
        "gravity": None,
        "restitution": 1.0,
    }
    pred = rollout(law, spec)["objects"][0]
    a = f / m
    x = x0 + k * dt * v0 + (k * (k - 1) / 2.0) * dt * dt * a
    v = v0 + k * dt * a
    assert abs(pred["position"][0] - x) < 1e-12, (pred, x)
    assert abs(pred["velocity"][0] - v) < 1e-12, (pred, v)
    shuffled = shuffle_dynamical_(FrozenNewton(1), seed=0)
    bad = rollout(shuffled, spec)["objects"][0]
    assert abs(bad["position"][0] - x) > 1e-3 or abs(bad["velocity"][0] - v) > 1e-3


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate analytic FREIA weights on ID and ood_mag.")
    p.add_argument("--data", default="/mnt/work/galoaa/phillm/data")
    p.add_argument("--preds", default="/mnt/work/galoaa/phillm/preds")
    p.add_argument("--limit", type=int, default=50)
    args = p.parse_args(argv)
    _toy_euler_check()
    summary = run_eval(Path(args.data), Path(args.preds), limit=args.limit)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
