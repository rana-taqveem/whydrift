# Why Do Learned Simulators Drift?

AI651 · Deep Learning for Time, Space and Graphs · LUMS · Fall 2026

Rana Taqveem Ul Hassan · Saad Ali · Muhammad Sami Ul Basit

**[Read the final report](report/report_final.pdf)** · [All 73 configurations](results/all73.csv) · [Frozen verdicts](results/verdicts.json) · [Exploratory checks](results/robustness.csv) · [Extensions](docs/extensions.md)

A simulator can stay on the right energy surface and still move around its orbit at the wrong speed. We studied both failures on a mass–spring oscillator, a pendulum and an eight-mass nonlinear chain. The final branch combines the original experimental grid, the learning-rate sensitivity study and the timing and projection experiments.

| Question | Finding |
|---|---|
| Which one-step measure ranks final energy drift? | Across the frozen grid, absolute energy bias outperformed MSE on all three systems. The chain result depended on the configurations included. |
| Should we select checkpoints by energy bias? | On the chain this reduced valid prediction time by 2.7 time units. |
| Does correcting energy fix timing? | In separate experiments, projection reduced median final pendulum error by factors of 9.57 and 19.82 for B1 and M1. Phase errors persisted on the mass–spring. |

## Reproduce from saved results

Use Python 3.11 or newer with Git LFS. The final checks used Python 3.13. Run from the repository root in an activated virtual environment.

```sh
git clone --branch final https://github.com/rana-taqveem/whydrift.git
cd whydrift
git lfs pull
python -m venv .venv
```

Activate with `.venv/Scripts/Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m whydrift.analysis.hypotheses --out verdicts-local.json
python -m whydrift.analysis.supplement
python -m whydrift.analysis.lr_sensitivity
python -m whydrift.extensions.analyse results/extensions/runs
python -m whydrift.extensions.paired
```

Compare the parsed local verdicts with [the archived file](results/verdicts.json). Line endings may vary. Undefined correlations on capped outcomes and zero denominators in bootstrap resamples can produce NumPy warnings. The [report build](report/README.md) can regenerate the plots and tables in one command.

## Experiment map

| Set | Data and interpretation |
|---|---|
| [Frozen grid](whydrift/train/configs/grid) | 73 configurations × 10 seeds × 20 checkpoints. 14,600 matched test rows, 4,600 high-energy pendulum rows and 600 integrator swaps. Oracle scores are separate. |
| [Schedule sensitivity](results/lr_sensitivity) | 12 cosine-decay configurations with ten seeds. Compare B1, M1, M2 and M3 against constant-rate runs. |
| [Forecasts and interventions](results/extensions) | 19 retrained baseline configurations and seven penalty configurations, ten seeds each. Baseline forecasts exclude penalty experiments. |
| [Robustness](results/robustness.csv) | Secondary analyses of the frozen grid at fixed step size, on Table 2 settings and using validation predictors. |

The [frozen protocol](DECISIONS.md) and tag [rules-frozen](https://github.com/rana-taqveem/whydrift/tree/rules-frozen) predate the main verdicts. The additional experiments are exploratory. [Original planning notes](docs/original-plan.md) record earlier design choices.

In [all73.csv](results/all73.csv), the drift statistic is the mean across seeds of log10 per-seed median relative drift. VPT is in physical time units. The non-finite rate excludes trajectories that remain finite despite large energy errors. Intervals use 10,000 bootstrap draws over seeds. [Paired results](results/extensions/paired.csv) report plain/projected ratios for projection and penalty/baseline ratios for training.

## Code and data

- [Reference generation](whydrift/physics), [integrators](whydrift/integrators.py), [architectures](whydrift/models), [training](whydrift/train) and [evaluation](whydrift/eval).
- [Data checksums](data/SHA256SUMS) and [core runs](runs) include the saved reference data and core checkpoints through Git LFS. Exploratory reruns include scores and logs without model weights.
- [Analysis](whydrift/analysis) and [extension methods](whydrift/extensions) use the saved score files. See [extension instructions](docs/extensions.md) for separate retraining.
- To retrain the core grid in a fresh directory, run `python scripts/run_grid.py --runs runs_local`. CPU and GPU training can diverge over 20,000 updates.
- The final report includes the LLM usage statement. All inputs are simulated from known equations.
