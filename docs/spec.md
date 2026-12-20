# whydrift: Team Implementation Spec

**Snapshot: 14 Dec 2026** · branch `rana/foundations` · commit `43eacf8` · 130 tests passing

Audience: the whydrift team. This document sets out:
1. what is built;
2. how the pieces fit together;
3. the methods we follow;
4. an exact build spec for each remaining task.

The [README](../README.md) is still the project spec. Where this document says **[PROPOSED]**, it is a suggestion that needs team agreement. Once agreed, copy the decision into the README.

---

## 0. Abbreviations

**Systems**

| Abbreviation | Full name | Meaning |
|---|---|---|
| S1 | Mass–spring | simple harmonic oscillator: q̇ = p, ṗ = −q |
| S2 | Ideal pendulum | q̇ = p, ṗ = −sin q |
| S3 | FPUT chain | 8 masses joined by nonlinear springs, ends fixed (16-number state) |
| FPUT | Fermi–Pasta–Ulam–Tsingou | the nonlinear chain model used for S3 (α or β form) |

**Models and baselines**

| Abbreviation | Full name | What it learns |
|---|---|---|
| B0 | Oracle baseline | no learning: the true equations stepped with an integrator, which isolates integrator error |
| B1 | Residual MLP | the state change per step directly: x_{t+1} = x_t + h_θ(x_t) |
| M1 | Neural ODE | the full vector field ẋ = f_θ(q, p) |
| M2 | Acceleration ODE | only the acceleration: q̇ = p, ṗ = g_θ(q, p) |
| M3 | Hamiltonian Neural Network (HNN) | one energy function H_θ(q, p); motion follows from its gradients |
| M2-s (M2s) | Separable acceleration ODE | acceleration from position only: ṗ = g_θ(q) |
| M3-s (M3s) | Separable HNN | a potential V_θ(q), with H = ½p² + V_θ(q) |
| G3 | Edge-potential graph neural network | one shared spring potential for every bond of the S3 chain |

**Hypotheses**

| Abbreviation | Question |
|---|---|
| H1 | Does one-step accuracy predict long-run stability? |
| H2a | How much of the HNN's advantage comes from modelling acceleration (M1 → M2 → M3)? |
| H2b | When does energy structure start to matter (M2-s vs M3-s, S1/S2 vs S3)? |
| H3 | Do multi-step loss and training noise reduce drift for every model? |
| H4 | At what Δt does integrator error take over? Does leapfrog stay bounded? |
| H5 | Does the energy bias b predict drift better than one-step MSE? |

**Methods, metrics and symbols**

| Abbreviation | Full name / meaning |
|---|---|
| RK4 | 4th-order Runge–Kutta integrator (the default) |
| Leapfrog | velocity Verlet: a 2nd-order symplectic integrator that keeps energy bounded |
| Euler | 1st-order forward Euler integrator (oracle only) |
| DOP853 | 8th-order Dormand–Prince solver in SciPy, used for the reference data |
| ODE | ordinary differential equation |
| HNN | Hamiltonian Neural Network |
| MLP | multilayer perceptron (fully connected network) |
| GNN | graph neural network |
| q, p | position and momentum; the state is x = [q, p] |
| H, E, V | Hamiltonian (total energy), true energy, potential energy |
| Δt (dt) | time step between predictions |
| K | number of steps unrolled in the training loss (K = 1 is one-step training) |
| σ_noise, ε | standard deviation of the training input noise, and the noise itself |
| Φ_θ, Φ* | learned one-step map; exact one-step map |
| b, s | energy bias (mean per-step energy error), and its spread (standard deviation) |
| `b_val` | b computed on validation states, used to select checkpoints |
| VPT | valid prediction time: how long a rollout stays within error 0.25 |
| MSE | mean squared error |
| AUC | area under the error-vs-time curve |
| r | gap-closure ratio (e_M1 − e_M2)/(e_M1 − e_M3), used by H2a |
| ρ | Spearman rank correlation |
| CI | confidence interval (bootstrap over seeds) |
| IC | initial condition (the starting state of a rollout) |
| OOD | out of distribution (`test_ood`: S2 energies 1.7–1.95, outside training) |
| ckpt | checkpoint (saved model parameters) |
| T1–T10 | the next implementation tasks in §4 |

---

## 1. Where we are

### 1.1 Status by module

| # | Task | Developer | Status | Where / gap |
|---|---|---|---|---|
| 1 | S1 mass–spring, S2 pendulum | Rana | ✅ Done | `physics/systems.py` |
| 2 | S3 FPUT chain class | Rana | 🟡 Partial | `FPUTChain(alpha, beta)` works, including the escape barrier. Its form and values are **[OPEN]** |
| 3 | S1/S2 data plus `load_split` | Rana | ✅ Done | `physics/generate.py`; `data/` holds S1 and S2 train/val/test and S2 `test_ood`; 0 rejections |
| 4 | S3 data |  | ⬜ Not started | blocked by task 2 |
| 5 | Data audit | Rana | ✅ Done | `physics/checks.py` |
| 6 | RK4, leapfrog and Euler (differentiable, rules enforced) | Rana | ✅ Done | `integrators.py` |
| 7 | B0 oracle stepper | Rana | ✅ Done | `oracle_stepper()` |
| 8 | B0 Δt sweep (input to H4) |  | ⬜ Not started | spec in §4, T7 |
| 9 | Contracts, constants, config checker | Rana | ✅ Done | `contracts.py`, `common.py`, `train/config.py` |
| 10 | Rollout | Rana | ✅ Done | `eval/rollout.py`: freezes a blown-up trajectory as NaN instead of dropping it |
| 11 | M3 HNN, M3-s | Rana | ✅ Done | `models/m3.py`, `models/separable.py`, `models/base.py` |
| 12 | B1, M1, M2, M2-s |  | ⬜ Not started | spec in §4, T1 |
| 13 | G3 |  | ⬜ Not started | blocked by S3 |
| 14 | Data windows and normalisation statistics |  | ⬜ Not started | spec in §4, T2 |
| 15 | K-step loss and trainer (vmap over seeds, checkpoints) |  | ⬜ Not started | spec in §4, T3 |
| 16 | Metrics (VPT, drift, MSE, …) |  | ⬜ Not started | spec in §4, T4 |
| 17 | Energy bias b, s |  | ⬜ Not started | spec in §4, T5 |
| 18 | `evaluate()` → metrics rows |  | ⬜ Not started | spec in §4, T6 |
| 19 | Statistics, frozen pass rules, figures |  | ⬜ Not started | spec in §4, T8 |
| 20 | Run grid (configs) | Rana | 🟡 Partial | only `example_s1.yaml`, with nulls |
| 21 | Pilot → main runs → final report |  | ⬜ Not started | due **Dec 22** |

### 1.2 What the tests already guarantee

- The physics shapes and dtypes are right, and `true_accel` equals the p-part of `true_rhs`, on all three systems.
- Generated splits are disjoint and reproducible, and the stride in `load_split` is correct.
- RK4 and leapfrog show their expected local and global order on S1. Euler's energy grows by ×(1 + Δt²) per step. Leapfrog energy stays bounded on S1 and S2. RK4 drifts slowly.
- Guards are enforced in code. Leapfrog refuses non-separable models. Euler refuses learned models. B1 refuses any Δt other than the one it was trained at.
- Gradients flow through RK4, and through the HNN input derivatives combined with multi-step integration.
- The config loader rejects missing or unknown keys, invalid integrator pairs, and an invalid Δt.

### 1.3 Behind schedule

The Dec 1–14 milestone ("matched training comparisons, integrator analysis") is not met. **The trainer is the critical path.** Everything in Section 4 is ordered to unblock it first.

---

## 2. Overall design

### 2.1 Principles

1. **One state convention:** x = [q, p], positions first, shape `[..., d]`, d = 2n. Everything outside a model is in **physical units**. Standardisation lives *inside* the model, so autodiff returns physical derivatives.
2. **One stepper abstraction:** `Stepper = x -> x_next`. Training, rollout, b and the oracle all go through `make_stepper` / `oracle_stepper`. Nobody writes their own integration loop.
3. **Rules live in code, not in convention:** the integrator rules, the B1 Δt lock and the energy metric are enforced by guards, and each guard has a test.
4. **The true energy only:** drift and b always use `System.energy`. `model.energy` exists only to produce the dynamics.
5. **Reproducible:** one config plus a seed list fully defines a run. `common.prng_key(seed)` is the only way to make keys. Library versions are pinned.

### 2.2 Module architecture

```mermaid
flowchart LR
    subgraph physics["physics/ (Rana) ✅"]
        SYS["systems.py<br/>S1 S2 S3<br/>true_rhs · true_accel · energy · sample_x0"]
        GEN["generate.py<br/>DOP853 1e-12 · splits · load_split"]
        CHK["checks.py"]
    end
    DATA[("data/*.npz<br/>stored Δt = 0.05")]
    INT["integrators.py (Rana) ✅<br/>step · make_stepper · oracle_stepper"]
    subgraph models["models/ (Rana: M3, M3-s)"]
        M3["M3 · M3-s ✅"]
        MX["B1 · M1 · M2 · M2-s ⬜"]
        G3["G3 ⬜"]
    end
    subgraph train["train/ (Rana: config.py)"]
        CFG["config.py ✅"]
        WIN["data.py ⬜<br/>windows · stats"]
        LOSS["losses.py ⬜"]
        LOOP["loop.py ⬜<br/>vmap seeds · ckpts"]
    end
    RUNS[("runs/{run_id}/<br/>config · stats · ckpts")]
    subgraph eval["eval/ (Rana: rollout.py)"]
        ROL["rollout.py ✅"]
        MET["metrics.py ⬜"]
        BIAS["bias.py ⬜"]
        ORA["oracle.py ⬜"]
        EV["evaluate ⬜"]
    end
    CSV[("metrics.csv<br/>one row per seed × ckpt")]
    subgraph analysis["analysis/ ⬜"]
        ST["stats.py"]
        HY["hypotheses.py (frozen)"]
        FIG["figures.py"]
    end

    SYS --> GEN --> DATA
    GEN --> CHK
    SYS --> INT
    models --> INT
    DATA -- train/val --> WIN
    CFG --> LOOP
    WIN --> LOSS --> LOOP
    INT --> LOSS
    LOOP --> RUNS
    RUNS --> EV
    DATA -- test --> EV
    INT --> ROL
    ROL --> MET --> EV
    BIAS --> EV
    SYS -- "true energy only" --> MET
    SYS -- "true energy only" --> BIAS
    ORA --> CSV
    EV --> CSV --> ST --> HY
    ST --> FIG
```

### 2.3 End-to-end flow of one configuration

```mermaid
sequenceDiagram
    participant C as config.yaml
    participant T as train/loop.py
    participant D as load_split
    participant S as make_stepper
    participant R as runs/{id}
    participant E as eval/evaluate
    participant A as analysis
    C->>T: validated config (complete=True)
    T->>D: train, val at cfg.dt
    D-->>T: states [N, T+1, d]
    T->>T: stats from TRAIN only → model(input_mean, input_scale)
    T->>T: filter_vmap init over 10 seed keys
    loop every update
        T->>S: x̂ = step K times from x_t + ε
        S-->>T: loss = mean_k ‖(x̂_k − x_k)/σ_state‖²
        T->>T: Adam update (all seeds at once)
    end
    T->>R: ckpt every ckpt_every updates + val_loss, b_val
    R->>E: each (seed, ckpt)
    E->>E: rollout 1,000 steps on test x0; one-step on test states
    E-->>A: metrics row (VPT, drift, MSE, b, s, …)
    A->>A: bootstrap over seeds → H1–H5 pass/fail
```

### 2.4 Shared contracts (already frozen in code)

| Contract | Signature | Notes |
|---|---|---|
| `System` | `true_rhs(x)`, `true_accel(q)`, `energy(x)`, `sample_x0(n, e_range, seed)`; `n`, `dim`, `name` | every system is separable with unit mass |
| `Model` | `init(key, system, cfg)`, `vector_field`, `acceleration`, `direct_step`, `n_params`; `name`, `kind`, `separable`, `trained_dt` | `kind = 'direct'` only for B1 |
| `step` | `step(field, params, x, dt, method)` | `'rk4' \| 'leapfrog' \| 'euler'` |
| `make_stepper` | `(model, params, dt, method) -> Stepper` | used by training and by evaluation |
| `rollout` | `(stepper, x0 [n_ic, d], n_steps) -> [n_ic, n_steps+1, d]` | NaN after a blow-up |
| `load_split` | `(system, split, dt=, n_steps=)` | the only way to subsample |
| metrics row | `contracts.METRIC_COLUMNS` | plus `b_bin{k}` columns |

Changing anything in `contracts.py` or `common.py` needs sign-off from the whole team.

---

## 3. Methodology

### 3.1 Systems and ground truth

All three systems have H = ½|p|² + V(q):
- S1: V = ½q².
- S2: V = 1 − cos q.
- S3: an 8-mass chain with fixed ends, bond potential V(r) = ½r² + (α/3)r³ + (β/4)r⁴.

The references come from DOP853 at rtol = atol = 1e-12, stored at Δt = 0.05. Any trajectory whose relative energy error exceeds 1e-8 is rejected; on the current data none were.

Lengths are set **in time**:
- train and val trajectories: 40 time units;
- test references: 400 time units.

This means every Δt ≤ 0.4 gets 100 training steps and 1,000 test steps.

### 3.2 Models: the controlled ladder

Each step up the ladder adds exactly one piece of structure. That is what makes the comparisons causal.

```
M1  ẋ = f_θ(q,p)                       nothing built in
 └► M2  q̇ = p, ṗ = g_θ(q,p)            + second-order structure   (M1→M2: H2a)
     └► M3  ẋ = J∇H_θ(q,p)             + energy conservation       (M2→M3: H2a)
M2-s q̇ = p, ṗ = g_θ(q)                 + separability → leapfrog OK
 └► M3-s H = ½p² + V_θ(q)              + conservative force        (M2-s→M3-s on S3: H2b)
     └► G3 H = Σ½pᵢ² + Σ V_θ(q_{i+1}−q_i)  + locality / weight sharing (S3)
B1  x_{t+1} = x_t + h_θ(x_t)           discrete-time black box (reference)
```

Every model uses a two-hidden-layer MLP with tanh activations, and parameter counts are matched within 10%. The budgets are 4,482 parameters on S1/S2 and 6,288 on S3 **[PROPOSED; already used in the M3 tests]**.

### 3.3 Training objective

```
L(θ) = (1/K) Σ_{k=1..K} ‖ (x̂_{t+k} − x_{t+k}) ⊘ σ_x ‖²
x̂_{t+k} = Φ_θ(x̂_{t+k−1}),   x̂_t = x_t + ε,   ε ~ N(0, (σ_noise · σ_x)²)
```

- σ_x is the per-dimension standard deviation of the training states. The loss is computed in standardised units so that q and p carry equal weight.
- Φ_θ is `make_stepper(model, θ, dt, integrator)`. Gradients flow through the whole K-step unroll.
- Noise is added to the starting state only, and is scaled per dimension.
- Rollout error is **never** part of the loss.

### 3.4 Evaluation metrics (true energy, physical units)

Write e_t(x) = ‖(x̂_t − x_t) ⊘ σ_x‖ / √d (the standardised RMSE) and E = `System.energy`.

| Metric | Definition |
|---|---|
| VPT | first step t with e_t > 0.25, multiplied by Δt (time units); median over ICs. If e_t never exceeds 0.25, VPT = horizon |
| Energy drift at t | \|E(x̂_t) − E(x_0)\| / max(\|E(x_0)\|, ε_E), ε_E = 0.01·median training energy; median over ICs |
| One-step MSE | mean over test states of ‖(Φ_θ(x) − Φ*(x)) ⊘ σ_x‖² / d |
| err@t, AUC | mean e_t at t = 10, 100, 500, 1000; trapezoid AUC of mean e_t over the horizon |
| Phase error | (S1/S2) \|θ̂ − θ\| wrapped, at the final step, using the angle atan2(p, q) on S1 and the angle of (q, p) on S2 |
| Blow-up | fraction of ICs that reach NaN |

### 3.5 The mechanism: energy bias b (H5)

Let x_i be test states. One step of the learned map changes the true energy by

```
δ_i = E(Φ_θ(x_i)) − E(Φ*(x_i)) = E(Φ_θ(x_i)) − E(x_i)
```

The second form holds because the exact flow Φ* conserves energy. **So b needs no reference integration at all** **[PROPOSED — key simplification]**:

```
b = mean_i δ_i        s = std_i δ_i
```

Why this predicts drift: over n steps along one trajectory the per-step errors add up, ΔE_n ≈ Σ δ_t. The systematic part grows like n·b. The random part grows like √n·s, provided successive errors are roughly independent. Once n > (s/b)², the bias dominates. At n = 1,000 that needs only |b| > 0.03·s.

Because b depends on energy, we compute it in **energy bins** (`b_bin{k}`) as well as overall. That gives a direct test that does not depend on ranks:

```
predicted drift_t ≈ t · |b(E_0)| / E_0
```

**[PROPOSED]** Report the slope of observed drift against this prediction alongside the Spearman correlations.

Two variants:
- `b`: computed on test states, used for H5 correlations.
- `b_val`: computed on validation states, used for **checkpoint selection**. Selection must never touch the test set.

### 3.6 Statistics and hypotheses

- Unit of replication: the **seed** (10 per configuration).
- CIs: percentile bootstrap over seeds, 10,000 resamples, fixed RNG seed.
- Paired comparisons (|b|-selected vs val-loss-selected checkpoints) are paired by seed.
- Correlations: Spearman ρ across all (configuration × seed × checkpoint) rows, per system. For ρ(|b|, drift) − ρ(MSE, drift), use a bootstrap of the difference.
- Every result is reported **per system**. Nothing is pooled across systems.

| ID | Comparison | Pass rule (README §9) |
|---|---|---|
| H1 | ρ(one-step MSE, long-run metric) | \|ρ\| < 0.5 per system |
| H2a | r = (e_M1 − e_M2)/(e_M1 − e_M3) | r > 0.5 |
| H2b | M2-s vs M3-s drift | no gap on S1/S2; CI-separated gap on S3 **[PROPOSED]** |
| H3 | K > 1 and noise vs K = 1 without noise | drift improves for every model; largest gain for M1 |
| H4 | B0 drift vs best learned model, across Δt | crossover = smallest Δt with B0 ≥ 10% of the learned model's drift **[PROPOSED]** |
| H5 | ρ(\|b\|, drift) vs ρ(MSE, drift); \|b\| selection | difference CI excludes 0; \|b\|-selected checkpoints drift less, paired **[PROPOSED]** |

These rules are encoded in `analysis/hypotheses.py` and **frozen (committed with a tag) before the main runs**.

---

## 4. Next tasks: implementation spec

The order follows the critical path. Every task ships with its tests before the next one starts, and `pytest -q` must pass before every PR.

### T1. Remaining models: B1, M1, M2, M2-s · *Dec 15*

**Files:** `models/b1.py`, `models/m1.py`, `models/m2.py`, and M2-s added to `models/separable.py`. Add a `VectorMLP` and a generalised parameter counter to `models/base.py`.

| Model | Network | Output | `kind` / `separable` |
|---|---|---|---|
| B1 | MLP d → d | `direct_step = x + σ_Δ ⊙ h(norm(x))`, where σ_Δ = std of training Δx at the trained Δt | direct / False; must set `trained_dt` |
| M1 | MLP d → d | `vector_field = σ_ẋ ⊙ f(norm(x))` | field / False |
| M2 | MLP d → n | `[p, σ_a ⊙ g(norm(x))]` | field / False |
| M2-s | MLP n → n | `acceleration = σ_a ⊙ g(norm(q))`; `vector_field = [p, acceleration]` | field / True |

- Parameter count for a vector MLP: `w² + (in + out + 2)·w + out`. Generalise `width_for_params(in_size, target, out_size=1)` so that the existing scalar models are unchanged.
- Output scales (σ_Δ, σ_ẋ, σ_a) are training statistics stored as fixed metadata, in the same way as `input_mean` and `input_scale`.
- **Tests:** shapes on S1 and S3 (scalar and batched input); `is_separable` correct for each model; leapfrog refused for M1 and M2; B1 refuses the wrong Δt; parameter counts within 10% of the budget; one-step smoke optimisation reduces loss.

### T2. Data windows and statistics · *Dec 15*

**File:** `train/data.py`

```python
def make_windows(states, K) -> tuple[x0 [M, d], targets [M, K, d]]
    # every start t in 0..T-K of every trajectory; states from load_split(..., dt=cfg.dt)
def train_stats(system, train_states, dt) -> dict
    # state_mean, state_std (per dim), q_mean/q_std, delta_std (Δx at dt),
    # xdot_std, accel_std (from true_rhs), energy_median
def save_stats(path, stats) / load_stats(path)
```

- Statistics come from the **train split only**. They are saved as `runs/{id}/stats.json` and reused by evaluation.
- **Tests:** window count = N·(T − K + 1); `targets[:, k-1]` equals `states[:, t+k]`; statistics are unchanged when val or test data changes.

### T3. Loss and trainer · *Dec 16*

**Files:** `train/losses.py`, `train/loop.py`, CLI `python -m whydrift.train.loop --config path.yaml`

```python
def kstep_loss(params, model, x0, targets, dt, method, sigma_noise, state_std, key) -> scalar
def train(cfg, out_dir="runs") -> Path   # runs/{run_id}/
```

- `run_id` = the system, model, K, σ, integrator, rollout integrator and Δt, plus a short hash of the full config.
- **Seeds in one call:** `keys = vmap(prng_key)(seeds)`. Create the parameters with `eqx.filter_vmap(model.init)` and build the Adam state with `filter_vmap` too. The update step is `eqx.filter_jit(eqx.filter_vmap(update))`. Each seed draws its own minibatches and noise from its own key.
- Optimiser: `optax.adam(lr)`. Batches are sampled with replacement from the windows. `updates` sets the number of steps.
- **Checkpoints:** every `ckpt_every` updates, save `ckpt_{step:06d}.eqx` with `eqx.tree_serialise_leaves` holding all seeds stacked. Log `val_loss`, the **one-step** standardised MSE on val windows (comparable across K), and `b_val`. Write `train_log.csv`.
- Save `config.yaml` (validated with `complete=True`), `stats.json`, and the package versions.
- **Tests:** a fixed-seed run on `--small` data reproduces bit-for-bit; vmapped seeds equal sequential runs to within 1e-12; loss falls on S1 with M3 at K = 1; K = 5 runs; the trainer refuses configs that still contain nulls.

### T4. Metrics · *Dec 15–16, in parallel*

**File:** `eval/metrics.py`. These are pure functions of arrays, so they can be built now against the oracle and fake models in `tests/fakes.py`.

```python
def state_error(pred, ref, state_std) -> e [n_ic, T+1]
def vpt(e, dt, thresh=0.25) -> float                 # time units
def energy_drift(system, pred, eps_E) -> [n_ic, T+1]
def one_step_mse(stepper, x, x_next_true, state_std) -> float
def err_at(e, steps) / err_auc(e) / phase_error(...) / blowup_rate(pred)
```

- The test reference at a run's Δt is `load_split(sys, "test", dt=cfg.dt, n_steps=1000)`.
- **Tests:** the oracle at Δt = 0.05 with RK4 gives VPT = horizon and drift < 1e-6 on S1; a NaN trajectory counts as a blow-up and has VPT ≤ the blow-up step; a fake model with a known constant energy offset gives a known drift.

### T5. Energy bias · *Dec 16* (after the team agrees §3.5)

**File:** `eval/bias.py`

```python
def energy_bias(system, stepper, x, bins=None) -> dict(b, s, b_abs, b_bin{k}...)
    # δ = system.energy(stepper(x)) − system.energy(x)
```

- `x` = all test states (every stored sample at the run's Δt, not only the initial conditions), or a fixed subsample of 10,000 with a fixed seed.
- **Bins [PROPOSED]:** 5 equal-width bins over [0.1, 1.6].
- **Tests:** the true flow (oracle, RK4 at small Δt) gives |b| < 1e-10; Euler on S1 gives δ = ½Δt²·|x|² exactly, which makes it an analytic test of the code; leapfrog on S1 gives b ≈ 0 and s > 0.

### T6. `evaluate()` · *Dec 17*

**File:** `eval/evaluate.py`; CLI `python -m whydrift.eval.evaluate runs/{id}`

```python
def evaluate(run_dir, split="test") -> list[dict]   # one row per (seed, ckpt), METRIC_COLUMNS
```

- Load the stats and every checkpoint, then build the steppers with `make_stepper(model, θ, dt, cfg.rollout_integrator)`. Roll out 1,000 steps from the 100 test initial conditions, then compute T4 and T5.
- Write `runs/{id}/metrics.csv`, appending only.
- **Tests:** columns equal `METRIC_COLUMNS` plus the bins; rerunning gives identical rows; drift is computed with `system.energy` (check this with a fake model whose learned energy is wrong).

### T7. B0 oracle sweep · *Dec 15, can start now*

**File:** `eval/oracle.py`

- For each system in {s1, s2}, each method in {euler, rk4, leapfrog} and each Δt in `DT_SWEEP`: roll out `oracle_stepper` from the test initial conditions for 1,000 steps. Write rows with `model = "B0"` and the same metrics as T6, with b and s from T5.
- Output: `runs/B0/metrics.csv`. This is the integrator floor for H4.
- **Tests:** S1 rows match the closed-form energy growth for Euler; leapfrog drift stays bounded.

### T8. Analysis · *hypotheses.py by Dec 17, the rest Dec 19–21*

- `analysis/stats.py`: `bootstrap_ci(values, stat, n=10_000, seed=0)`, `paired_bootstrap`, `spearman_with_ci`.
- `analysis/hypotheses.py`: one function per hypothesis. Each reads `metrics.csv` and returns `{verdict: PASS|FAIL|INCONCLUSIVE, estimate, ci, n}`. **Commit and tag `rules-frozen` before the main runs.**
- `analysis/figures.py`: drift vs time per model; ρ comparison bars; Δt crossover curve; predicted vs observed drift (from b).
- **Tests:** synthetic tables with known answers give each verdict.

### T9. Run grid · *Dec 17*

- Write `scripts/make_grid.py` to generate `train/configs/*.yaml` from one grid definition, and print the run count per hypothesis. This settles how the ≈660 runs break down.
- The grid is defined once the open decisions in §5 are made.

### T10. S3 and G3 · *optional, decide by Dec 15*

There are 8 days to the deadline. **[PROPOSED]** Treat S3 as a stretch goal, unless we commit today to α-FPUT with a fixed α, a fixed energy range below the escape barrier 1/(6α²), and 500/100/100 trajectories. Without S3, H2b loses its positive case. If S3 is cut, say so explicitly in the report.

---

## 5. Decisions needed before the pilot (by Dec 15)

| Decision | Proposed default | Why |
|---|---|---|
| Definition of b | §3.5: δ = E(Φ_θ x) − E(x) on test states; `b_val` for selection | exact (Φ* conserves E), cheap, no reference integration |
| Training precision | float64 | the models are tiny on CPU; it removes a float32 rounding confound from b |
| K grid | {1, 5, 10, 20} | as proposed |
| Noise σ_noise | 0.01 (in units of state standard deviation) **[estimate; check in the pilot]** | small compared with one-step change |
| lr / batch | 1e-3 / 256 **[estimate]** | Adam default; tune in the pilot only |
| updates, ckpt_every | set from pilot timings; ≥ 20 checkpoints per run | H5 needs many checkpoints |
| Δt sweep | retrain at each Δt | matches the matched-integrator rule; B1 requires it anyway |
| H1 long-run metric | test both VPT and drift_final; H1 passes only if both pass | avoids picking a metric after seeing results |
| Long-horizon unit | 1,000 **steps** within a Δt; **time** units when comparing across Δt (H4) | at Δt = 0.05, 1,000 steps cover only 50 time units |
| Graph models | G3 only | there is no plan for a G1 or G2 |

---

## 6. Proposed timeline to Dec 22

| Date | Tasks | Developer |
|---|---|---|
| Dec 15 | T1 models, T2 windows, T4 metrics, T7 B0 sweep, §5 decisions, S3 go/no-go | |
| Dec 16 | T3 trainer, T5 bias, S3 data if go | |
| Dec 17 | **pilot** (time runs, check b is stable), T6 evaluate, T8 hypotheses frozen, T9 grid | |
| Dec 18–20 | main runs, evaluation, statistics, G3/S3 if go, figures | |
| Dec 20–22 | final report | |

The dates are estimates. Replace them with real pilot timings.

---

## 7. Guardrails (unchanged, repeated so they are not missed)

- Never change a pass rule after main-run results exist. Record any change in the README.
- Never measure drift or b with a learned energy.
- Never train or select checkpoints on test data. Use val for `val_loss` and `b_val`.
- Never use rollout error as a training loss.
- The training and rollout integrators match, except in the single RK4 → leapfrog cell.
- Mark every number that comes from an estimate rather than a run.
