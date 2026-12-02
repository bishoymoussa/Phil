# PhiLLM final results (test set)

## Scale
| Qwen3.5 | Before LoRA | After LoRA | 95% range |
|---|---|---|---|
| 0.8B | 0.0% | **33.7%** | 31–36% |
| 2B | 0.1% | **38.8%** | 36–41% |
| 4B | 0.2% | **48.7%** | 46–51% |
| 9B | 0.8% | **51.5%** | 49–54% |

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
