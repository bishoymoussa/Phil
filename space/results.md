# PhiLLM: can a language model take an Euler step?

Every result is **before → after on the test set** (Qwen3.5). *Exact* = every number in the next-state answer within 5% of the simulator. Whole 2,000-problem test set; the next-state problems are 1,393 of them.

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

**Takeaways.** LoRA takes every size from about 0% to 34–52%, and bigger models do better. After LoRA, momentum is easier to read from the hidden state at every size, but a linear fit on the stated numbers alone reaches 0.83, so the probe does not show the model computes m·v. Astra (GPT-6) computed all 40 deltas yet its weight edits did not carry the calculation (0 → 1 of 359). Letting the 2B model choose to call the simulator lifts exact answers from 38.8% to 92.0%. All of them fail on values outside the training range.

[Site](https://bishoymoussa.github.io/Phil/) · [Code](https://github.com/bishoymoussa/Phil) · [All results](https://huggingface.co/datasets/bishoygaloaa/phillm-results/tree/main/final) · Models: [0.8B](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-0.8b-lora) · [2B](https://huggingface.co/bishoygaloaa/phillm-qwen3.5-2b-lora) · [4B](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-4b-lora) · [9B](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-9b-lora) · [chooses simulator](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-2b-sim-choose) · [Astra edit](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-0.8b-astra-edit)
