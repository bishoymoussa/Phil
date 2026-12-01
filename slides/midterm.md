# PhiLLM — midterm talk

One question. One dataset split. Two measurements. One extra experiment.

## 1. Question

Can a language model understand a simple physical system?

We look in two places:

- **What it says.** It reads a point-mass problem and predicts the next position and velocity, one token at a time.
- **What is inside.** A linear probe reads a hidden state and tries to recover the same physical quantities.

## 2. The world

A point mass, a force, and one Euler step: \(a = F/m\), \(x' = x + v\Delta t\), \(v' = v + a\Delta t\).

The simulator is exact. If the model copies the simulator’s answer, it scores 100%.

## 3. Data

| Split | Role | Size |
|---|---|---|
| Train | LoRA fine-tuning | 50,000 |
| Validation | choose the checkpoint | 1,000 |
| Test | the only score we report | 2,000 (we score 50) |

Same kind of problem in every split. No second test.

## 4. How we train

Start from Qwen3.5-2B. Fit a LoRA adapter on the train set so the model writes the next state. Pick the checkpoint on validation. Score exact match on the test slice.

## 5. What “exact” means

Read the JSON in the reply. Same objects as the gold answer. Every position and velocity number must be within 5% of the gold value, or within 0.001 if the gold value is near zero. One miss fails the whole problem. The percentages below are the share of 50 test problems that pass.

On the sample scene, gold \(x\) for disk \(a\) is 0.322 m. 0.330 m counts (2.5% off). 0.400 m does not (24% off).

## 6. One right, one wrong

Qwen3.5-2B after LoRA, test set.

**Right.** One step, Δt = 0.2 s. Mass 6.533 kg at 2.441 m, moving at 2.159 m/s, force 11.93 N. Gold end is 2.873 m, 2.524 m/s. The model wrote 2.873 m, 2.519 m/s. Inside 5%. Exact.

**Wrong.** Three steps, Δt = 0.1 s. Mass 1.194 kg at −0.157 m, velocity written as −770.3 cm/s, force 12.31 N. Gold end is −2.159 m, −4.61 m/s. The model wrote −2.903 m. That is 34% off, so the whole answer fails.

## 7. What it says (test set, n = 50)

| | Exact next state | Position error |
|---|---|---|
| Simulator | 100% | 0 |
| Qwen3.5-2B, before LoRA | 8% | 13.5 |
| Qwen3.5-2B, after LoRA | **38%** | **0.82** |

LoRA makes the written answer much closer. It is still wrong more often than it is right.

## 8. What is inside

After LoRA, a linear readout of the hidden state recovers derived quantities better than before. Momentum \(R^2\) goes from 0.19 to 0.56. Velocity at the next step goes from 0.23 to 0.51.

The written answer and the probe are the two measurements of the same question.

## 9. Astra

Separate, smaller model: Qwen3.5-0.8B.

Astra does not see the weights as text. It gets a Python kernel and may edit named tensors.

The first reply scaled whole columns. The kernel refused it. Shown one real problem and its gold answer, the second reply changed 256 entries in layers 8–15 (2,048 numbers, largest change 0.0037). The kernel accepted that edit. All 50 test answers are still identical to the unedited model.

| | Test exact | Position error |
|---|---|---|
| 0.8B before Astra | 8% | 20.0 |
| 0.8B after the accepted edit | 8% | 20.0 |

Sheet: https://bishoymoussa.github.io/Phil/docs/astra-io.html

## 10. Close

Fine-tuning changes what the 2B model writes (8% → 38% on the test set) and makes physics easier to read out of its states. Editing the 0.8B weights with Astra, once, leaves the test score where it started.

## Links

Site https://bishoymoussa.github.io/Phil/ · Demo https://huggingface.co/spaces/bishoygaloaa/phillm-demo · Data https://huggingface.co/datasets/bishoygaloaa/phillm-data
