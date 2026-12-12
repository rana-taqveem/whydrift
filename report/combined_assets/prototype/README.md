# drift — baseline v0 (data, splits, oracle, B1 run)

> **Prototype, not the project package.** This is a self-contained numpy prototype (Sami, Dec 3),
> kept here for its results and findings. The project code is `whydrift/` (JAX, see the root README
> and `rana/foundations`). Nothing in this folder is imported by `whydrift/`, and its data are not
> the project's data. Where they differ, `whydrift/` wins:
>
> | | this prototype | `whydrift/` |
> |---|---|---|
> | framework | numpy (B1 hand-written backprop) | JAX + Equinox + Optax |
> | system names | `S1`, `S2`, `S3` | `s1`, `s2`, `s3` |
> | data lengths | train/val 10 time units, test 100 | train/val 40, test 400 (full horizon at Δt = 0.4) |
> | solver tolerance | 1e-10 (energy check still < 1e-8 at t = 100) | 1e-12 |
> | S3 | β-FPUT, β = 1, E ∈ [0.5, 4] (provisional) | α/β both explicit, still [OPEN] |
>
> What should carry over: the evaluator's metric definitions (`drift/eval/metrics.py`), the bootstrap helpers
> (`drift/eval/stats.py`) and the six findings below. Porting them into `whydrift/eval/` against
> `whydrift/contracts.py` is the next step.
>
> Run everything from this folder (`cd prototypes/baseline_v0`).

The common starting point for "Why Do Learned Simulators Drift?" (AI651). Every later run uses these
data files, this loader and this evaluator, so results stay comparable.

```
python -m drift.physics.generate          # regenerate data/ (~30 s, deterministic)
python -m pytest tests                    # 7 tests: physics, energy, disjoint splits, integrator order
python scripts/run_baseline.py            # B0 oracle + B1 (10 seeds), ~12 min on 2 CPU cores
python scripts/summarise.py               # results/ tables + figures
```
Needs only numpy, scipy, pandas, matplotlib. No autodiff framework yet: that is still open (JAX or PyTorch).

## Data card (version v0)

| | S1 mass–spring | S2 pendulum | S3 β-FPUT chain |
|---|---|---|---|
| Equations | q̇=p, ṗ=−q | q̇=p, ṗ=−sin q | 8 unit masses, fixed ends, V(r)=r²/2+r⁴/4 |
| State dim | 2 | 2 | 16 (q₁..q₈, p₁..p₈) |
| Energy range (train/val/test) | E∈[0.1, 1.6] | E∈[0.1, 1.6] | E∈[0.5, 4.0] |
| train | 500 ICs × 10 time units | same | same |
| val | 100 ICs × 10 time units | same | same |
| test | 100 ICs × 100 time units | same | same |
| test_ood | – | 100 ICs, E∈[1.7, 1.95] | – |

- Solver: SciPy `solve_ivp` DOP853, rtol = atol = 1e-10, one trajectory at a time.
- Stored every **0.05** time units, so `load_split(system, split, dt)` subsamples for Δt = 0.05, 0.1, 0.2, 0.4.
  At Δt = 0.1, train has 100 steps per trajectory (50,000 transitions) and test has 1,000 steps.
- Every trajectory passes a relative energy check below 1e-8. Worst case is 5e-9, and none were rejected.
- Splits are disjoint: each split has its own seed (system base 1000/2000/3000 + 0/1/2/3).
- Sampling: S1 uses a uniform phase on the energy circle. S2 draws q uniformly in the allowed range, with p from energy and a random sign. S3 draws a random Gaussian direction in (q, p), rescaled by root-finding to hit the target E.
- Files: `data/{S}_{split}.npz` holds `states [N,T+1,d]`, `energy [N,T+1]`, `x0 [N,d]`, `t`. Each has a matching `.meta.json` with all settings.
- Normalisation (`norm_stats`): per-dimension mean and std of the training states and of the one-step deltas at the chosen Δt.

## Evaluator contract (`drift/eval/metrics.py`)
`evaluate(stepper, system, split="test", dt=0.1)` takes any `stepper(x[N,d]) -> x_next` on numpy arrays.
Wrap a torch or JAX model in a numpy adapter. It returns one metrics row, per-IC arrays (for bootstrap over seeds × ICs), and curves.

| Metric | Definition used |
|---|---|
| `vpt` | first time standardised state RMSE > 0.25; capped at the horizon (100) |
| `vpt_rel` (S3) | VPT ÷ VPT of the RK4 oracle at the same Δt, per IC |
| `log10_drift_final` | mean over ICs of log10 \|E(t)−E(0)\|/max(\|E(0)\|, 1% median train E) at the last step (capped at 1e8) |
| `drift_slope_median` | slope of drift over the second half of the rollout |
| `one_step_mse` | standardised MSE over all test transitions |
| `b`, `s`, `b_rel`, `s_rel`, `b_rel_bins` | one-step change in **true** energy under the learned map, absolute and relative, plus 5 energy bins |
| `blowup_rate` | share of rollouts that go non-finite or beyond 1e3 standardised units |

Note on b: Φ* is the exact flow, so E(Φ*(x)) = E(x). The design's definition (vs Φ*) is therefore the proposal's numerator. The two differ only by dividing by E(x), and both are reported.

## Baseline v0 results (Δt = 0.1, 1,000 steps, test split)
B1 = residual MLP, 2×64 tanh, K = 1, σ = 0, Adam 20k steps with cosine LR, 10 seeds trained together. Brackets give the 95% bootstrap CI over seeds.

| System | Model | VPT (of 100) | log10 drift @1000 | \|b_rel\| | one-step MSE |
|---|---|---|---|---|---|
| S1 | B0 RK4 / leapfrog / Euler | 100 / 100 / 5.4 | −4.9 / −3.2 / +4.3 | 1e-8 / 3e-6 / 1e-2 | – |
| S1 | B1 | 100 [100, 100] | −2.11 [−2.28, −1.97] | 6.7e-6 | 6.0e-9 |
| S2 | B0 RK4 / leapfrog / Euler | 100 / 100 / 5.6 | −5.1 / −3.3 / +0.9 | | |
| S2 | B1 | 95.8 [94.0, 97.5] | −1.95 [−2.12, −1.79] | 8.7e-6 | 1.0e-8 |
| S2 ood | B1 | **8.8** [7.9, 9.8] | −1.50 [−1.70, −1.28] | 4.2e-5 | 1.1e-5 |
| S3 | B0 RK4 / leapfrog / Euler | 99.8 / 64.1 / 1.4 (blows up) | −2.8 / −2.6 / – | | |
| S3 | B1 | 4.4 [3.7, 5.3] (rel 0.044) | −0.63 [−0.65, −0.61] | 2.9e-4 | 3.0e-4 |

Full tables: `results/baseline_summary.csv` and `results/oracle_dt_sweep.csv`. Figures: `results/fig1_*.png` and `results/fig2_*.png`.

## What the baseline already tells us (to discuss)
1. **The oracle matches the design's hand numbers.** Euler at Δt = 0.1 gains exactly 1% energy per step on S1, and its drift at step 1,000 is 2×10⁴. RK4 drift is about 1e-5.
2. **S1 VPT hits the ceiling.** Even B1 never crosses 0.25 within 100 time units, so VPT cannot separate models on S1. Use drift there, or lower the threshold or lengthen the horizon *before* the main runs.
3. **The S2 out-of-range test is strong.** VPT falls from 96 to 9 just below the separatrix.
4. **S3 B1 underfits.** Train loss is about 7e-3, versus 1e-6 on S1/S2. Width 64 is small for 16-dim inputs. Parameter matching must be settled with this in mind.
5. **H4 warning from the oracle alone.** On S3, leapfrog at Δt = 0.4 is near its stability limit (13% of rollouts blow up, drift ≈ 1). "Leapfrog bounded for all Δt ≤ 0.4" will likely fail on S3, and S3's leapfrog VPT is already 64 at Δt = 0.1. Decide before the main runs whether S3 sweeps stop at 0.2.
6. **H5 pilot (B1 only, 10 seeds × 10 checkpoints).** Spearman ρ(|b|, drift) = 0.94 / 0.95 / 0.65 versus ρ(MSE, drift) = 0.74 / 0.70 / 0.38 for S1 / S2 / S3. This is encouraging but **confounded by training progress**, because early checkpoints are worse on both measures. The real H5 test should compare within a checkpoint index or across final models.

## Open decisions this version fixes provisionally (change on purpose, then bump the version)
- β-FPUT (from proposal v2, β = 1), not α. The S3 energy range [0.5, 4] and sizes 500/100/100 are this version's choice.
- The Δt sweep uses a fixed physical horizon of 100 time units, so Δt = 0.4 gets 250 steps. The other reading (1,000 steps at every Δt) would need test data out to 400 time units.
- Val trajectories are 10 time units long, like train.
- Drift is averaged over ICs as a mean of log10 (a geometric mean).
