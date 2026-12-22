# Extensions: two one-step numbers for two kinds of failure (exploratory)

Integrated from saad/extensions, 22 Dec 2026. **Exploratory**: added after the frozen rules and
verdicts, no pass rule, and nothing here changes a core module, rule or verdict.
New code is in `whydrift/extensions/` and `tests/test_extensions.py`.

## The idea

H5 showed that the one-step energy bias **b** predicts energy drift. But a rollout
fails in two ways (report Fig. 1): it can drift off its energy, or keep its energy
and fall out of phase. b says nothing about the second.

Every one-step error e = x̂ₜ₊₁ − xₜ₊₁ can be split by direction:

- **along ∇E** → it changes the energy. The mean over states is b (to first order).
- **along the true flow f(xₜ₊₁)** → it moves the state forward or back along its own
  orbit: the model runs early or late. The time shift is τ = ⟨e, f⟩ / ⟨f, f⟩, and we
  report it per step as a fraction of Δt.

A systematic τ adds up over n steps just like b does, but in the timing, not the
energy. For a one-degree-of-freedom system this gives a phase forecast made only of
one-step numbers (`extensions/forecast.py`):

    phase error after n steps ≈ | ω(E₀)·n·Δt·τ  +  ½·ω′(E₀)·b·E₀·Δt·n² |
                                   direct timing      energy-driven timing

The second term is there because a pendulum's frequency ω depends on its energy, so
a drifting energy also drifts the timing. For the mass–spring ω is constant and only
the first term remains. ω(E) is the true system's frequency (1 for S1;
π / 2K(E/2) for S2). τ and b are taken per energy bin.

We also measure log|det J| of one step: the change of phase-space volume. A symplectic
step keeps it at 0.

## Checks against known numerical analysis (`tests/test_extensions.py`, 6 tests)

| Oracle step | Quantity | Measured | Theory |
|---|---|---|---|
| leapfrog, S1, Δt = 0.1 | τ | 4.179 × 10⁻⁴ | (2/h)·asin(h/2) − 1 = 4.171 × 10⁻⁴ |
| leapfrog | log det J | 0 (to 10⁻¹⁷) | 0 (symplectic) |
| RK4, S1 | log det J | −1.39 × 10⁻⁸ | log(1 − h⁶/72 + h⁸/576) |
| Euler, S1 | log det J | 9.95 × 10⁻³ | log(1 + h²) |
| projection | energy error | 4 × 10⁻¹⁶ | 0 |

## Setup

- **Data:** regenerated with `whydrift.physics.generate`. S3 matches the committed
  array fingerprints exactly. S1/S2 differ in the last bits; a retrained B1 matches the
  committed `train_log.csv` to 13 digits at step 1,000.
- **Models:** the base cell (K = 1, σ = 0, Δt = 0.1), retrained with the frozen
  configs and pipeline: B1, M1, M2, M3, M2-s, M3-s on S1/S2, plus G3 on S3; 10 seeds each.
- **Evaluation:** `whydrift.eval.evaluate` (unchanged) plus `whydrift.extensions.run`.
- **Statistics:** the same seed-clustered bootstrap as H5a (`analysis.stats`), 2,000
  resamples.

## Results

Spearman ρ, with 95% CI from a bootstrap over seeds. Rows are the final checkpoint of
every base-cell model and seed: 60 rows on S1/S2 and 70 on S3. A larger ρ means a
better predictor. "Final state error" is `err_t1000`.

### X2a. Which one-step number predicts which failure?

| | S1 mass–spring | S2 pendulum | S3 chain |
|---|---|---|---|
| **Energy drift** ← \|b\| | **0.91** [0.86, 0.95] | **0.95** [0.91, 0.97] | 0.80 [0.72, 0.87] |
| Energy drift ← \|log det J\| | 0.90 [0.86, 0.94] | 0.86 [0.81, 0.92] | 0.84 [0.80, 0.88] |
| Energy drift ← one-step MSE | 0.37 [0.19, 0.56] | 0.38 [0.20, 0.53] | **0.87** [0.85, 0.88] |
| **Final state error** ← \|τ\| | **0.77** [0.61, 0.90] | 0.19 [−0.03, 0.36] | 0.49 [0.34, 0.61] |
| Final state error ← one-step MSE | 0.53 [0.34, 0.68] | 0.29 [0.10, 0.46] | **0.88** [0.86, 0.91] |
| Final state error ← \|b\| | 0.09 [−0.15, 0.30] | **0.75** [0.64, 0.83] | 0.77 [0.68, 0.85] |

- **S1:** b predicts the energy and τ predicts the trajectory. τ beats one-step MSE by
  +0.24 [0.03, 0.49].
- **S2:** b predicts both, because the pendulum's frequency depends on its energy, so
  energy drift becomes timing drift. τ alone does not predict the trajectory.
- **S3:** one-step MSE is the best predictor of both. In one degree of freedom, every
  one-step error lies in the plane spanned by ∇E and f, which are perpendicular, so b
  and τ describe it completely. The chain's 16-dimensional state has 14 more directions,
  for example energy moving between masses. The local projections span the oscillator state space away from equilibrium. Their averages discard variation across states.
- log|det J| is about as good as b for drift, but not better.
- **Including early checkpoints** (1,200 rows): on S1, one-step MSE matches τ (0.65 vs
  0.58), because undertrained models are bad at everything.

### X2b. A one-step forecast of the phase error (1-DOF)

| | S1 | S2 |
|---|---|---|
| Global τ only: measured / forecast (median) | 1.02 | 2.98 |
| Global τ only: ρ(forecast, measured) | 0.94 [0.87, 0.97] | 0.20 [−0.03, 0.39] |
| Energy-binned direct timing only, ρ | 0.981 | 0.291 |
| **Two-term forecast: measured / forecast (median)** | **1.05** | **1.02** |
| **Two-term forecast: ρ** | **0.98** [0.95, 0.99] | **0.98** [0.96, 0.99] |
| Share of the energy-driven term (median) | 0 | 0.68 |

The forecast uses averages from 10,000 one-step test transitions and the true frequency law. The median absolute percentage errors are 6.3% on S1 and 8.6% on S2. Relative to the same binned direct term, adding the energy term raises S2 rank correlation from 0.291 to 0.984. S1 has constant frequency. Its two binned forecasts coincide. The reported 0.68 on S2 is a magnitude share of forecast terms, not a causal attribution of observed error.

### X1. Does fixing the energy fix the trajectory?

Every step is projected back onto E₀. Final-checkpoint medians over seeds:

| Model | S1 state error (plain → projected) | S1 phase error | S2 state error | S2 phase error | S2 VPT |
|---|---|---|---|---|---|
| B1 | 0.074 → 0.047 | 0.052 → 0.050 | **0.303 → 0.032** | **0.36 → 0.037** | 89.7 → 100 |
| M1 | 0.045 → 0.035 | 0.033 → 0.036 | **0.437 → 0.022** | **0.48 → 0.031** | 73.8 → 100 |
| M2 | 0.037 → 0.016 | 0.019 → 0.019 | **0.240 → 0.030** | **0.28 → 0.039** | 98.9 → 100 |
| M3 | 0.028 → 0.028 | 0.026 → 0.027 | 0.025 → 0.016 | 0.030 → 0.018 | 100 → 100 |
| M2-s / M3-s | unchanged | unchanged | unchanged | unchanged | 100 → 100 |

On S3 the largest VPT increase was for M2 (26.0 → 36.1).

- **S2:** projection reduces median final state error by factors of 9.57 and 19.82 for the black boxes,
  because their timing error is mostly energy-driven.
- **S1:** projection removes the amplitude error but not the phase error, which comes
  from τ.

The forecast's energy share (0 on S1, 0.68 on S2) predicts when projection will help.

### X3. Intervention: train with a penalty on the bias

The penalty is λ·bias², with bias² estimated without bias as the product of the means
over the two halves of each batch.

**Timing penalty, S1, M3-s, λ = 0.03 (10 seeds, same seeds and initialisations as base):**

| | base | timing penalty |
|---|---|---|
| \|τ\| (mean) | 8.0 × 10⁻⁴ [6.0, 10.4] | **4.4 × 10⁻⁴** [2.8, 5.8] |
| Phase error (mean) | 0.081 [0.061, 0.106] | **0.047** [0.034, 0.060] |
| Phase error / base | 1 | **0.58** [0.44, 0.77] |
| Final state error | 0.082 | 0.048 |
| One-step MSE | 2.4 × 10⁻⁸ | 5.9 × 10⁻⁸ (worse) |
| Energy drift | 0.07% | 0.11% |

Phase error fell in 9 of 10 seeds. The ratio interval above uses 10,000 paired seed resamples in paired.csv. The older JSON summaries sampled arms independently. The mean MSE rose, but the paired interval for its ratio includes one. The result is exploratory and specific to this selected setting.

**What did not work:**

- **Naive estimator (mean of the batch, squared):** τ dropped sharply in about half the
  seeds, but others did not improve, and at λ = 0.3 some became unstable.
- **λ = 10:** too strong in every form; one-step MSE was up to 75× worse.
- **Energy-bias penalty, S2, M1:** failed at λ = 10 with both estimators and at 100 with the split estimator. |b|
  rose instead of falling (8.9 × 10⁻⁵ → 1.6 × 10⁻⁴ at λ = 10) and the trajectory got
  worse. We do not have an explanation yet. One candidate: the per-state relative energy
  change scatters far more than its mean, so the minibatch gradient is mostly noise.

### Limits

- Base cell only (K = 1, σ = 0, Δt = 0.1), not the full grid.
- Retrained models, not the committed checkpoints, so absolute numbers differ slightly
  from the report.
- The penalty result covers one model on one system.
- The forecast is for 1-DOF systems and uses the true ω(E).
- No pass rule: these are exploratory findings for discussion, not verdicts.

## Reproduce from the combined archive

Run from the root in the project environment.

    python -m whydrift.extensions.analyse results/extensions/runs
    python -m whydrift.extensions.paired
    python report/build.py --refresh

The last command also refreshes the figures and other report tables. Baseline analysis reads only directories beginning with s1_, s2_ or s3_ without penalty.json. Check for 60, 60 and 70 final rows. The seven penalty metadata files document estimator, bias type and coefficient inferred from the experiment folder names. The extension summary represents undefined correlations and missing S3 phase as JSON null.

## Retrain separately

Use a fresh output directory and an appropriate grid YAML. Use the seven learned models from Table 2 on S3 and the six applicable models on S1 and S2. Do not include the extra M3-s RK4 runs. The historical extension data were regenerated, so results from the committed S1 and S2 arrays may differ.

    python -m whydrift.train.loop --config CONFIG.yaml --data data --out runs_x
    python -m whydrift.eval.evaluate RUN_DIR --data data
    python -m whydrift.extensions.run RUN_DIR --data data --projection
    python -m whydrift.extensions.analyse runs_x --data data --out local_scores
    python -m whydrift.extensions.figures runs_x --out local_scores

To train a timing penalty use the S1 M3-s leapfrog configuration. For the energy penalty use S2 M1 and replace tau with b. The estimator options are split and naive. Run evaluation and extension scoring on each resulting directory as above.

    python -m whydrift.extensions.penalty --config CONFIG.yaml --penalty tau --lam 0.03 --estimator split --data data --out runs_x3
