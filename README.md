# LLM Batch Size Results

> How concurrent batch size changes per token latency for **Llama 3.1 8B AWQ** on one H100, with a compact empirical model.

[![Live Report](https://img.shields.io/badge/Live%20Report-GitHub%20Pages-2ea44f?style=flat-square)](https://eve123xy.github.io/llm-batch-size-results/)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20H100-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)

## Overview

Six concurrent batch sizes `N ∈ {1, 2, 4, 8, 16, 32}` were measured with 256 input and 512 output tokens across two engine launches. The relative slowdown of inter token latency (ITL) is summarized by a hinge model:

```
R(N) = 1 + 0.00762 (N − 1) + 0.00379 max(N − 16, 0)
```

with a baseline ITL of about 4.16 ms at `N = 1`.

## Results

| N | Observed increase | Formula increase |
| :-: | :-: | :-: |
| 2 | 0.95% | 0.76% |
| 4 | 2.82% | 2.29% |
| 8 | 5.73% | 5.33% |
| 16 | 11.12% | 11.43% |
| 32 | 29.67% | 29.67% |

Fit RMSE is 0.34 percentage points. Coefficient intervals come from a 10,000 resample paired seed bootstrap. See [`MODEL.md`](MODEL.md) for the full statistical specification, uncertainty and scope.

<p align="center"><img src="fit.png" width="600" alt="Model fit"></p>

## Repository Structure

```
.
├── index.html                  # interactive report
├── MODEL.md                    # statistical model and scope
├── fit.png / fit.pdf           # fitted curve
├── results.json                # per size measurements
├── model_comparison.json       # linear, log, quadratic, power, hinge fits
├── coefficient_intervals.json  # bootstrap intervals
├── run_agent_probe.py          # agent style workload probe
├── run_kv_delay_probe.py       # KV cache delay probe
├── run_kv_delay_probe.sbatch   # Slurm launcher
└── launch0.md / launch1.md     # per engine launch logs
```

## Reproduce

```bash
sbatch run_kv_delay_probe.sbatch     # on a Slurm cluster with one H100
python run_agent_probe.py            # optional agent workload probe
```

Then open `index.html` to browse the results.

## Author

**Eve Li**, New York University · [GitHub](https://github.com/eve123xy)
