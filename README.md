# PhiLLM (Phil)

**Can a language model take an Euler step?** We state a small point-mass problem in words and ask Qwen3.5 for the next position and velocity. Site: [bishoymoussa.github.io/Phil](https://bishoymoussa.github.io/Phil) (interactive). Slides: [slides/final_numbers.md](slides/final_numbers.md). Paper: [paper/final](paper/final).

## Final results (whole test set, before → after)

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

Exact = every number within 5% of the simulator. All results come from `results/final.json` (built by `scripts/final/aggregate.py`), evaluated in float32. Full details and caveats: [slides/final_numbers.md](slides/final_numbers.md).

## Quick start

```bash
# Install (Journey or Explorer)
pip install -e ".[dev]"

# Run simulator tests
pytest tests/ -q

# Generate a tiny inspection set
python -m phil.data.generate --level 0 --n 50 --out data/inspect_50.jsonl

# Full ID/OOD splits (writes under --out-dir)
python -m phil.data.generate --full --out-dir /mnt/work/galoaa/phillm/data
```

## Artifacts

| Kind | Location |
|------|----------|
| Dataset | [`bishoygaloaa/phillm-data`](https://huggingface.co/datasets/bishoygaloaa/phillm-data) |
| Results | [`bishoygaloaa/phillm-results`](https://huggingface.co/datasets/bishoygaloaa/phillm-results) |
| LoRA 0.8B / 2B / 4B / 9B | [`phillm-final-qwen3.5-0.8b-lora`](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-0.8b-lora) · [`phillm-qwen3.5-2b-lora`](https://huggingface.co/bishoygaloaa/phillm-qwen3.5-2b-lora) · [`phillm-final-qwen3.5-4b-lora`](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-4b-lora) · [`phillm-final-qwen3.5-9b-lora`](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-9b-lora) |
| Chooses simulator / always calls (2B) | [`phillm-final-qwen3.5-2b-sim-choose`](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-2b-sim-choose) · [`phillm-final-qwen3.5-2b-sim-always`](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-2b-sim-always) |
| Astra weight edit (0.8B) | [`phillm-final-qwen3.5-0.8b-astra-edit`](https://huggingface.co/bishoygaloaa/phillm-final-qwen3.5-0.8b-astra-edit) |
| Midterm-era models | `phillm-qwen3.5-{4b,9b,27b}-lora` were trained on fewer problems and are superseded |
| Demo Space | [`bishoygaloaa/phillm-demo`](https://huggingface.co/spaces/bishoygaloaa/phillm-demo) |
| Project site | [bishoymoussa.github.io/Phil](https://bishoymoussa.github.io/Phil) |

## Layout

```
phil/sim/          Newtonian simulator + JSON tool interface
phil/data/         NL problem generator, ID/OOD splits
phil/eval/         Metrics (MAE, tolerance accuracy, U_λ, AUROC)
phil/models/       Prompting, vLLM infer, LoRA / probe-guided / agent
phil/probing/      Hidden-state extraction + controlled probes
phil/weightspace/  Tiny neural sims + weight-reading eval
scripts/explorer/  SLURM sbatch scripts
scripts/journey/   Local CPU/orchestration helpers
```

## Compute

- **Journey** (`/mnt/work/galoaa/phillm`): data gen, tests, probe fitting, light inference
- **Explorer** (`/scratch/galoaa.b/phillm`): final training and evaluation (`scripts/final/`); mirrored to HF

## Citation

```bibtex
@misc{galoaa2026phillm,
  title        = {PhiLLM: Physically Grounded Language Models},
  author       = {Galoaa, Bishoy and Sullivan, Jonathan and Luo, Yunhua},
  year         = {2026},
  howpublished = {\url{https://github.com/bishoymoussa/Phil}}
}
```
