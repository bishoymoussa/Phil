# Final slides: what to change

All numbers come from `results/final.json`. "Test set" = all 2,000 test problems; next-state = the 1,393 of them that ask for a position and velocity. Tested in fp32 (bf16 changes answers).

## Corrections to midterm slides
- **Slide 2 (questions).** "Transfer out of distribution" → "Does it work on test sets unlike training?"
- **Slide 4 (data).** Add: *"1-D and 2-D point masses, some with walls and elastic collisions. The test set also has scalar and yes/no questions; we report next-state."*
- **Slide 7 (models).** "Trained on the 50,000 train problems" → **"Trained on 8,000 of the 50,000 train problems"** (every size).
- **Slide 10.** The old 8% → 38% mixed three question types (n = 50). Base 2B got 0 of 32 next-state problems right; all its 8% was yes/no. Use the table below.
- **Slide 10 probe.** Replace 0.19 → 0.56 with **0.41 → 0.69** (layer now chosen on held-out data). Say: a linear fit on the stated numbers alone scores 0.83, so this shows momentum is easier to read, not that the model computes it.

## Slide: Scale (before → after LoRA, next-state exact, test set)
| Qwen3.5 | Before LoRA | After LoRA | 95% range |
|---|---|---|---|
| 0.8B | 0.0% | **33.7%** | 31–36% |
| 2B | 0.1% | **38.8%** | 36–41% |
| 4B | 0.2% | **48.7%** | 46–51% |
| 9B | 0.8% | **51.5%** | 49–54% |

Takeaway: before LoRA every size is about 0%. After it, bigger models do better.
One line: on test sets unlike training, LoRA stays at 0% for larger values, longer rollouts and more collisions at every size; more objects: 4.0%, 6.0%, 10.5%, 15.5%.
Correction to say out loud: the first size sweep (bigger looked worse) trained 9B and 27B on fewer problems; that comparison was not fair.

## Slide: What the hidden state carries (momentum probe)
A linear probe reads momentum p = m·v from the last prompt token's hidden state (dev set, 690 problems; layer and strength chosen on a validation split, R² on a separate test split, 5 random splits, mean ± sd).

| Qwen3.5 | Before LoRA | After LoRA |
|---|---|---|
| 0.8B | 0.36 ± 0.07 | **0.61** ± 0.06 |
| 2B | 0.41 ± 0.01 | **0.69** ± 0.04 |
| 4B | 0.42 ± 0.03 | **0.55** ± 0.05 |
| 9B | 0.40 ± 0.10 | **0.64** ± 0.04 |

Takeaway: **after LoRA, momentum is easier to read from the hidden state at every size.** Careful: a linear fit on the stated numbers alone (m, x, v, F) reaches 0.83, so the probe shows momentum is more accessible, not that the model computes m·v. Unlike accuracy, the probe does not rise with size.

## Slide: Astra
40/40 deltas correct. Then, on the test set (rows 501–1000, 359 next-state problems):

| 0.8B, test set | Before | After Astra's edit | LoRA |
|---|---|---|---|
| Exact | 0/359 | 1/359 | 115/359 |
| Positions right | 4 | 9 | 142 |
| Velocities right | 30 | 59 | 232 |
| Positions copied | 208 | 162 | 8 |
| Valid JSON | 321 | 358 | 359 |

Takeaway: **Astra can compute the physics but could not write it into the weights.** It changed the answer format. Of the 59 right velocities, 57 needed no change from the starting value. Cost $12.59 in total.
Say: one small model, one setup, no random-edit control; four rounds were lost to bugs in our harness and rerun, plus four replacement rounds.

## Slide: Choose simulator
| 2B, test set | Exact | Calls the simulator |
|---|---|---|
| Before: LoRA alone | 38.8% | 0% |
| **After: model chooses** | **92.0%** | 67.3% |
| Always calls | 99.9% | 100% |

Takeaway: choosing lifts exact answers from 38.8% to 92.0%. Where it calls, LoRA alone would be right 22.0%; where it does not, 73.4%. If calls are free, always calling wins.
Limitation: on "test set: larger values" choosing gets 1/200 and always calling 2/200, because it miscopies numbers outside the training range.

## Slide 16 → Conclusion
Scale helps (33.7% → 51.5% from 0.8B to 9B). Astra's weight edits did not. Calling the simulator did (38.8% → 92.0%).
