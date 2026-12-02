# PhiLLM final results (test set)

## Scale
| Qwen3.5 | Before LoRA | After LoRA | 95% range |
|---|---|---|---|
| 0.8B | 0.0% | **33.7%** | 31–36% |
| 2B | 0.1% | **38.8%** | 36–41% |
| 4B | 0.2% | **48.7%** | 46–51% |
| 9B | 0.8% | **51.5%** | 49–54% |

## Momentum probe R² (hidden state; stated numbers alone: 0.83)
| Qwen3.5 | Before LoRA | After LoRA |
|---|---|---|
| 0.8B | 0.36 ± 0.07 | **0.61** ± 0.06 |
| 2B | 0.41 ± 0.01 | **0.69** ± 0.04 |
| 4B | 0.42 ± 0.03 | **0.55** ± 0.05 |
| 9B | 0.40 ± 0.10 | **0.64** ± 0.04 |

## Astra
| 0.8B, test set | Before | After Astra's edit | LoRA |
|---|---|---|---|
| Exact | 0/359 | 1/359 | 115/359 |
| Positions right | 4 | 9 | 142 |
| Velocities right | 30 | 59 | 232 |
| Positions copied | 208 | 162 | 8 |
| Valid JSON | 321 | 358 | 359 |

## Choose simulator
| 2B, test set | Exact | Calls the simulator |
|---|---|---|
| Before: LoRA alone | 38.8% | 0% |
| **After: model chooses** | **92.0%** | 67.3% |
| Always calls | 99.9% | 100% |
