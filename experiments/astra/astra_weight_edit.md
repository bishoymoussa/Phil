# Astra text-in / text-out weight edit

Protocol: Takehi et al. 2026, Sparks of Weight-Space Programming. The model reads neural weights as text and is asked to write weights as text. No tools, no code execution, no web. This is not FREIA. FREIA asked for a closed-form design; those buffers were then filled in as identities and Euler matrices without Astra ever seeing a Qwen number. Here Astra was shown real checkpoint numbers.

Model: `openai/gpt-6-astra-pro`. Confirmed present on `GET /api/v1/models`. Temperature 0. Reasoning effort low. No tools field.

## Call 1 — full readout plus one LoRA matrix

Sent, at 4 decimal places, the saved Ridge head `checkpoints/qwen35-2b-linear-head-base/head.npz`:

| name | shape |
|---|---|
| coef | (2, 2048) |
| intercept | (2,) |
| scaler_mean | (2048,) |
| scaler_scale | (2048,) |

Also sent `base_model.model.model.layers.3.self_attn.k_proj.lora_B.weight`, shape (512, 16), at 6 decimal places (3 decimals would zero about 20% of it). Forward stated to the model: `z = (h - mean) / scale`, `[x_next, v_next] = z @ coef.T + intercept`, and `a = F/m`, `x' = x + v dt`, `v' = v + a dt`.

Prompt was 140,667 characters and **252,825 tokens**. Astra finished with `stop` after **418 completion tokens**. The entire reply was:

> I can’t reliably improve these weights without hidden-state examples and target outputs, and the full listing exceeds my response limit.

No array header was present. Parse failed. Those returned strings were not loaded. Qwen generation was not rerun.

Unedited full head on the cached simple 1D slice (n=50), same T1 tolerance as LoRA:

| condition | ID exact | ID pos MAE | ID vel MAE | ood_mag exact | ood pos MAE | ood vel MAE |
|---|---|---|---|---|---|---|
| unedited float64 | 0.0% | 1.5252 | 2.6325 | 0.0% | 9.1128 | 32.2580 |
| 4-decimal text round-trip | 0.0% | 1.5253 | 2.6317 | 0.0% | 9.1122 | 32.2567 |
| shuffle coef | 0.0% | 17.8426 | 21.6172 | 0.0% | 26.1661 | 37.6897 |
| random init | 0.0% | 17.3834 | 34.3820 | 0.0% | 24.1942 | 35.3232 |

LoRA 4B on the mixed-task first-50 is **42% ID / 0% ood_mag**. Zeroshot 2B is about **8% ID** on that mixed slice. The linear head's 0% is a different population: simple 1D single-object T1 only.

## Call 2 — 64-coordinate crop of the same head

The full dump did not come back, so the second completion sent a real crop instead of an error-feedback revision (there was no parsed edit to revise).

- coef columns with the largest absolute mass, then sorted: `[43, 46, 56, 91, 106, 118, 165, 173, 177, 197, 266, 312, 318, 393, 546, 619, 625, 661, 699, 728, 751, 755, 889, 951, 965, 993, 998, 1014, 1027, 1150, 1202, 1253, 1259, 1266, 1277, 1362, 1370, 1430, 1479, 1519, 1645, 1671, 1703, 1706, 1743, 1745, 1754, 1777, 1788, 1805, 1806, 1836, 1850, 1854, 1864, 1872, 1879, 1888, 1920, 1951, 1970, 1988, 1989, 2044]`
- Those columns hold **8.3%** of the total absolute coef mass.
- Shapes returned-requested: coef (2, 64), intercept (2,), scaler_mean (64,), scaler_scale (64,).
- Plus rows 0:64 of the same LoRA-B, shape (64, 16).
- Forward actually scored: `h64 = h[indices]`, `z = (h64 - mean) / scale`, `[x_next, v_next] = z @ coef.T + intercept`. The other hidden coordinates are dropped. This is not a Qwen generation pass.

Parse head: **yes**. Parse LoRA crop: **yes**. Errors: none.

The parsed arrays match the sent text exactly. Max absolute difference is 0 on coef (128 entries), intercept (2), scaler mean (64), scaler scale (64), and the LoRA crop (1024). Astra copied the listing. It did not change a weight. The ID MAE revision round was not run: the two completions were the refused full dump and this crop.

| condition | ID exact | ID pos MAE | ID vel MAE |
|---|---|---|---|
| crop_f64 | 0.0% | 5.5014 | 15.4507 |
| crop_text | 0.0% | 5.5017 | 15.4501 |
| crop_shuffle | 0.0% | 13.9047 | 9.8731 |
| crop_random | 0.0% | 7.6037 | 11.7293 |
| astra_crop | 0.0% | 5.5017 | 15.4501 |

| condition | ood_mag exact | ood pos MAE | ood vel MAE |
|---|---|---|---|
| crop_f64 | 0.0% | 11.8295 | 35.2777 |
| crop_text | 0.0% | 11.8295 | 35.2779 |
| crop_shuffle | 0.0% | 16.7725 | 37.3366 |
| crop_random | 0.0% | 13.8866 | 35.4592 |
| astra_crop | 0.0% | 11.8295 | 35.2779 |

No third call. The LoRA crop was not written into the adapter.

## Files

- Raw replies (both calls): `/mnt/work/galoaa/phillm/logs/astra_weight_edit_raw.txt`
- Full prompt: `/mnt/work/galoaa/phillm/logs/astra_weight_edit_prompt.txt`
- Crop prompt: `/mnt/work/galoaa/phillm/logs/astra_weight_edit_crop_prompt.txt`
- Metrics: `/mnt/work/galoaa/phillm/preds/astra_weight_edit_test.metrics.json`, `/mnt/work/galoaa/phillm/preds/astra_weight_edit_ood_mag.metrics.json`
