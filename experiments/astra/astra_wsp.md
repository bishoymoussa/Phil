# Astra weight-space programming (Qwen3.5-0.8B)

Protocol follows the text-in weight listing in Takehi et al., Sparks of Weight-Space Programming (Nov 2026): one completion, no tools, values at 3 decimals, one plain-text row per input coordinate (`W1 row i f1 f2 …`). Blog demo: https://rikiyat.github.io/blog/weight-space-programming/

## Checkpoint

`Qwen/Qwen3.5-0.8B`, snapshot `2fc06364715b967f1860aea9cf38778875588b17`.

Astra model: `openai/gpt-6-astra-pro` (still listed on OpenRouter). Temperature 0. No tools. Finish reason `stop`. Completion 335 tokens (163 of them reasoning). The reply is 351 characters and contains no weight rows.

## Tensors sent (complete, not cropped)

Paper name → checkpoint parameter. `W*` are stored with row i = hidden coordinate i, so the PyTorch `Linear.weight` of shape (out, in) is `W.T`.

| Name | Shape sent | Checkpoint tensor | Runtime name on `Qwen3_5ForCausalLM` |
|---|---|---|---|
| W1 | 1024 × 16 | `model.language_model.layers.0.linear_attn.in_proj_a.weight` (16 × 1024) | `model.layers.0.linear_attn.in_proj_a.weight` |
| W2 | 1024 × 16 | `model.language_model.layers.0.linear_attn.in_proj_b.weight` (16 × 1024) | `model.layers.0.linear_attn.in_proj_b.weight` |
| b1 | 16 | `model.language_model.layers.0.linear_attn.dt_bias` | `model.layers.0.linear_attn.dt_bias` |
| b2 | 16 | `model.language_model.layers.0.linear_attn.A_log` | `model.layers.0.linear_attn.A_log` |

32,800 numbers. Layer 0 is a linear-attention block. These four tensors are the whole gate: `a = h @ W1`, `b = h @ W2`, `beta = sigmoid(b)`, `g = -exp(b2) * softplus(a + b1)`. The rest of the 0.8B model was not in the prompt.

Prompt: `logs/astra_wsp_prompt.txt`. Reply: `logs/astra_wsp_raw.txt`.

## What Astra returned

It refused. It did not copy the rows and it did not rewrite any number. No array was parsed, so nothing was written back into Qwen and no new model was uploaded.

> I can’t determine improved weights from these tensors alone. They produce attention gates, not physical-state outputs; the encoding of F, m, x, v, dt in h and the downstream computation are unspecified. Without the rest of the model and evaluation data, rewriting these weights would be arbitrary, with no basis for claiming a better Euler update.

## Scores

The forward pass that was scored is the 0.8B model with these four tensors replaced by the 3-decimal values that were sent (the unedited listing). Astra’s reply was not loaded. Same tolerance as other Phil evals (relative error 0.05, absolute floor 1e-3). First 50 rows of each split, no few-shot, max 256 new tokens.

| Weights | Split | Exact | Pos MAE | Vel MAE | n |
|---|---|---|---|---|---|
| Sent listing (3 decimals) | test (ID) | 8% | 20.01 | 153.04 | 50 |
| Sent listing (3 decimals) | ood_mag | 0% | 31.99 | 812.38 | 50 |
| Astra reply | — | not loaded | — | — | — |

4B LoRA remains 42% ID / 0% OOD. This does not replace it.

An earlier attempt, a 64-d crop of the 2B linear head, is unchanged in `preds/astra_weight_edit_*`. That crop was an exact copy (0 of 1,282 entries). It is not this protocol.

Files: `preds/astra_wsp_test.metrics.json`, `preds/astra_wsp_ood_mag.metrics.json`, `preds/astra_wsp_test.jsonl`, `preds/astra_wsp_ood_mag.jsonl`.
