# Astra weight-space Newtonian design
- model_id: `openai/gpt-6-astra-pro`
- requested: `openai/gpt-6-astra-pro`
- usage: `{"prompt_tokens": 19671, "completion_tokens": 16395, "total_tokens": 36066, "cost": 1.01646, "is_byok": false, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0, "video_tokens": 0}, "cost_details": {"upstream_inference_cost": 1.01646, "upstream_inference_prompt_cost": 0.19671, "upstream_inference_completions_cost": 0.81975}, "completion_tokens_details": {"reasoning_tokens": 11462, "image_tokens": 0, "audio_tokens": 0}}`

## Answer

## 1. Method: Frozen Rational Euler–Impulse Adapter (FREIA)

Attach a small, frozen PyTorch arithmetic module to the Qwen inference pipeline. **Do not edit Qwen’s existing matrices.** This improves the prediction system; it does not establish that Qwen’s hidden states have learned mechanics.

**Forward pass — 11 steps**
1. Read only the stated structured fields; preserve object IDs and ordering.
2. Convert mass, position, velocity, force, time, wall bounds, and radius into the generator’s computation units.
3. Build float64 tensors \(m,x,v,F,\Delta t\), object masks, and per-example horizon \(k\).
4. Compute inverse masses with an explicit reciprocal activation.
5. Apply the frozen acceleration tensor: \(a=A_FF/m\), with \(A_F=I\).
6. Construct bilinear features \([x,v,\Delta t\,v,\Delta t\,a]\) from the **old** state.
7. Apply the frozen Euler matrix to produce provisional positions and velocities.
8. At the generator’s specified event stage, apply frozen wall-reflection and pair-collision tensors.
9. Repeat with the **same tensors** for \(k\in\{1,\ldots,5\}\), keeping force constant.
10. Convert outputs to the required answer units and serialize `{objects:[{id,position,velocity}]}`.
11. Bypass Qwen’s numerical generation on supported scenes; use Qwen only for surrounding language tasks.

The primary implementation uses structured inputs, not a learned router. There is no optimization or trajectory fitting.

---

## 2. Frozen tensors, equations, shapes, ranks, and initialization

Use separate instances for \(d=1\) and \(d=2\). All tensors below are registered float64 buffers, saved in `state_dict`, and used directly in `forward`.

### A. Acceleration

\[
a=r_m A_FF,\qquad r_m=\operatorname{reciprocal}(m).
\]

| Tensor | Shape | Exact initialization | Matrix rank |
|---|---:|---|---:|
| \(A_F\) | \(d\times d\) | \(I_d\) | \(d\) |

The multiplication \(r_m(A_FF)\) is a bilinear activation, not a fitted approximation.

### B. Explicit Euler

Define

\[
q=
\begin{bmatrix}
x\\v\\\Delta t\,v\\\Delta t\,a
\end{bmatrix},
\qquad
E=
\begin{bmatrix}
I_d&0&I_d&0\\
0&I_d&0&I_d
\end{bmatrix}.
\]

Then

\[
\begin{bmatrix}x^*\\v^*\end{bmatrix}
=Eq
=
\begin{bmatrix}
x+\Delta t\,v\\
v+\Delta t\,F/m
\end{bmatrix}.
\]

| Tensor | Shape | Exact initialization | Matrix rank |
|---|---:|---|---:|
| \(E\) | \(2d\times4d\) | Block matrix above | \(2d\) |

**Both output blocks consume the old \(v\).** There is no use of \(v^*\) in the position update.

### C. Elastic pair-collision velocities

For a detected collision, let

\[
n=\frac{x_j-x_i}{\|x_j-x_i\|},\qquad
u_i=v_i^\top n,\quad u_j=v_j^\top n.
\]

Form bilinear features

\[
b=
\begin{bmatrix}
m_i u_i\\m_j u_i\\m_i u_j\\m_j u_j
\end{bmatrix},
\qquad
C=
\begin{bmatrix}
1&-1&0&2\\
2&0&-1&1
\end{bmatrix}.
\]

The normal velocities after collision are

\[
u'=\frac{Cb}{m_i+m_j}.
\]

Thus,

\[
u_i'=\frac{(m_i-m_j)u_i+2m_j u_j}{m_i+m_j},
\quad
u_j'=\frac{2m_i u_i+(m_j-m_i)u_j}{m_i+m_j}.
\]

Lift the normal correction back into the full velocity:

\[
\Delta u=D_u[u;u'],\qquad D_u=[-I_2\ \ I_2],
\]

\[
v_i'=R[v_i;\Delta u_i n],\qquad
v_j'=R[v_j;\Delta u_j n],
\quad R=[I_d\ \ I_d].
\]

| Tensor | Shape | Exact initialization | Matrix rank |
|---|---:|---|---:|
| \(D_x\) | \(d\times2d\) | \([-I_d\ \ I_d]\), for \(x_j-x_i\) | \(d\) |
| \(C\) | \(2\times4\) | Numerical matrix above | \(2\) |
| \(D_u\) | \(2\times4\) | \([-I_2\ \ I_2]\) | \(2\) |
| \(R\) | \(d\times2d\) | \([I_d\ \ I_d]\) | \(d\) |

Tangential velocity is unchanged. In 1D, this reduces to the supplied scalar elastic-collision equations.

### D. Axis-aligned wall velocities

For wall axis \(a\),

\[
H_a=I_d-2e_ae_a^\top,\qquad v'=H_av.
\]

Store \(H\) with shape \((d,d,d)\), indexed as `[axis, output, input]`. Every slice has rank \(d\).

- 1D: \(H_0=[-1]\).
- 2D: \(H_0=\operatorname{diag}(-1,1)\), \(H_1=\operatorname{diag}(1,-1)\).

These tensors encode the velocity reflection. Wall position handling must match the generator separately; see §6.

---

## 3. Minimal PyTorch arithmetic module

This implements the numerical laws. Event detection and ordering deliberately remain outside these methods because they are generator-specific.

```python
import torch
import torch.nn as nn
import torch.nn.functional as NF

class FrozenNewton(nn.Module):
    def __init__(self, d):
        super().__init__()
        assert d in (1, 2)
        self.d = d
        I = torch.eye(d, dtype=torch.float64)
        Z = torch.zeros_like(I)
        I2 = torch.eye(2, dtype=torch.float64)

        self.register_buffer("A", I.clone())
        self.register_buffer("E", torch.cat([
            torch.cat([I, Z, I, Z], dim=1),
            torch.cat([Z, I, Z, I], dim=1),
        ], dim=0))
        self.register_buffer("Dx", torch.cat([-I, I], dim=1))
        self.register_buffer("C", torch.tensor([
            [1., -1.,  0., 2.],
            [2.,  0., -1., 1.],
        ], dtype=torch.float64))
        self.register_buffer("Du", torch.cat([-I2, I2], dim=1))
        self.register_buffer("R", torch.cat([I, I], dim=1))
        self.register_buffer("H", torch.stack([
            I - 2.0 * torch.outer(I[a], I[a]) for a in range(d)
        ]))

    def acceleration(self, force, mass):
        # force: [..., d]; mass: [...], strictly positive
        return NF.linear(force, self.A) * mass.reciprocal()[..., None]

    def euler(self, x, v, acceleration, dt):
        # dt must broadcast to x, e.g. [B, 1, 1] for x=[B,N,d].
        q = torch.cat([x, v, dt * v, dt * acceleration], dim=-1)
        return NF.linear(q, self.E).split(self.d, dim=-1)

    def collide(self, xi, xj, vi, vj, mi, mj, normal=None):
        # Call only when the generator's collision predicate fires.
        # vi and vj must both be the pre-collision velocities.
        if normal is None:
            delta = NF.linear(torch.cat([xi, xj], dim=-1), self.Dx)
            distance = torch.linalg.vector_norm(
                delta, dim=-1, keepdim=True
            )
            if torch.any(distance == 0):
                raise ValueError("Use generator's coincident-center normal")
            normal = delta / distance

        u = torch.stack([
            (vi * normal).sum(dim=-1),
            (vj * normal).sum(dim=-1),
        ], dim=-1)
        masses = torch.stack([mi, mj], dim=-1)
        features = (u[..., :, None] * masses[..., None, :]).flatten(-2)
        up = NF.linear(features, self.C) * (
            masses.sum(dim=-1, keepdim=True).reciprocal()
        )
        du = NF.linear(torch.cat([u, up], dim=-1), self.Du)

        vi_new = NF.linear(torch.cat([
            vi, du[..., 0, None] * normal
        ], dim=-1), self.R)
        vj_new = NF.linear(torch.cat([
            vj, du[..., 1, None] * normal
        ], dim=-1), self.R)
        return vi_new, vj_new

    def wall_velocity(self, v, axis):
        return NF.linear(v, self.H[axis])
```

Run this module outside Qwen’s mixed-precision/autocast region. Do not cast its buffers to bf16 when casting the language model.

---

## 4. Division by mass

Use **explicit reciprocal activations**:

\[
r_i=1/m_i,\qquad r_{ij}=1/(m_i+m_j).
\]

Implementation: `torch.reciprocal` in float64, followed by multiplication through the frozen circuit.

- Validate \(m_i>0\).
- Do **not** replace \(m_i\) with \(m_i+\epsilon\); that changes the law and can introduce systematic OOD error.
- No ID-range normalization, clipping, reciprocal regression, or finite lookup table.
- No claim of accuracy over arbitrary floating-point extremes: inputs and intermediate results must remain numerically representable.

**Why not a Qwen linear/LoRA edit?** A linear adapter on raw stated fields cannot exactly represent \(F/m\) over a continuous mass range. One on Qwen hidden states would require a known exact reciprocal feature, which the reported head experiment does not establish. The rational adapter supplies that operation explicitly.

The honest interpretation is: **fixed weights plus a specified arithmetic architecture encode the laws**. Reciprocal, multiplication, and event branching are architectural primitives—not secretly learned capabilities.

---

## 5. Variable \(\Delta t\) and horizon

Neither changes the stored weights.

- \(\Delta t\) enters the bilinear features \(\Delta t\,v\) and \(\Delta t\,a\).
- \(k\) controls a tied recurrent unroll.
- Compute acceleration once because force and mass are constant.

For a batch, iterate five times and commit updates only for examples with \(t<k_b\). Apply event handling only to active examples and real, unpadded objects.

```text
a = acceleration(F, m)
for t = 0,...,4:
    active = (t < k)
    for each active example:
        execute its generator-matched step schedule,
        using euler(), wall_velocity(), and collide()
```

Without contacts, an independent unit-test identity is

\[
v_k=v_0+k\Delta t\,F/m,
\qquad
x_k=x_0+k\Delta t\,v_0+
       \frac{k(k-1)}{2}\Delta t^2F/m.
\]

Use this for testing, not as a separate inference shortcut that could bypass the shuffled tensors.

---

## 6. Collision/wall exactness and the missing generator details

**The supplied description determines event-free integration and collision velocity maps, but does not uniquely determine an interacting rollout.** It does not specify:

- event checks before or after integration;
- strict versus non-strict overlap thresholds;
- whether separating overlaps collide;
- wall clipping, mirrored overshoot, or velocity-flip-only behavior;
- disk overlap correction;
- coincident-center normals;
- simultaneous-contact ordering or repeated collision passes.

Those choices can materially change gold answers.

### Required implementation contract

Port those predicates, ordering, and position-repair rules from the actual data generator. **Do not call its simulator or its velocity-update routine.** Execute every Euler update through \(E\), every pair velocity update through \(C,D_u,R\), and every wall flip through \(H_a\).

For radius \(0.05\), the nominal pair-contact distance is \(0.1\), but the predicate and any approach-direction test must match the source.

Position repairs can also be compiled into fixed affine maps when appropriate:

- Mirrored overshoot about boundary \(b\): \(x_a'=[-1,\ 2][x_a,b]^\top\).
- Clipping to \(b\): \(x_a'=[0,\ 1][x_a,b]^\top\).

Choose only the rule actually used by the generator. Effective bounds may also depend on its radius convention.

**Exactness claim:**
- Unconditionally, to floating-point accuracy: scenes with no wall or pair events during the rollout.
- For interacting scenes: the supplied velocity laws are exact; the complete rollout is exact only after matching the event policy.
- If that policy is unavailable tonight, route scenes with walls/collisions disabled through FREIA and retain the existing predictor elsewhere. Do not advertise full interacting-scene exactness.

---

## 7. Minimal experiment and shuffled-weight control

### Test selection

Freeze two disjoint held-out sets before running anything:

- 50 ID examples.
- 50 `ood_mag` examples.

Use the same examples for every condition. No fitting or test-driven weight selection. Include the suite’s normal event mixture, and record counts of event-free, wall, and pair-collision scenes.

### Conditions

1. Existing LoRA-SFT Qwen.
2. Qwen pipeline with intact FREIA.
3. Same pipeline with **shuffled dynamical tensors**.

Evaluate all 50 examples per split. Also report event-category breakdowns; do not silently
