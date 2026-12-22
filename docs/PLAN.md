# whydrift: plan to the final report (due 22 Dec 2026)

**Written 20 Dec 2026, 02:30 PKT.** Owner of the remaining work: Sami (Saad's lane is taken over).
Read with: [DECISIONS.md](../DECISIONS.md) (locked rules; overrides the README where they differ) and [README.md](../README.md) (spec, guardrails).

---

## 0. Where we are

Branch `rana/foundations`, local commits on top of Rana's `43eacf8` (not pushed yet):

| Commit | What |
|---|---|
| Lock decisions | `DECISIONS.md`; README §6–9, §15 updated. Proposal's hypotheses/pass rules, relative b, β-FPUT; Rana's engineering kept |
| T1 models | B1 `ResidualMLP`, M1 `NeuralODE`, M2 `AccelerationODE`, M2s `SeparableAccelerationODE`; `build_model(name, stats, dt)`; budgets 4,482 / 6,288 within 1.5% |
| T2+T3 trainer | `train/data.py`, `train/losses.py`, `train/loop.py`, `eval/bias.py`; S3 β-FPUT split plan in `physics/generate.py` |

**Tests: 327 pass** (`.venv\Scripts\python -m pytest -q`, ~72 s on this laptop).

| # | Task | Status |
|---|---|---|
| T1 | Models B1, M1, M2, M2s (+ Rana's M3, M3s) | ✅ |
| T2 | Windows, training statistics | ✅ |
| T3 | K-step loss, vmapped trainer, checkpoints, `val_loss`, `b_val` | ✅ |
| T5 | Energy bias b (relative + absolute, bins) | ✅ `eval/bias.py` (used by trainer); hook into T6 |
| D | Generate S1/S2/S3 data | ✅ all splits audited OK, 0 rejections (S1 2 s, S2 3 s, S3 21 s) |
| P | Timing pilot | ✅ lr 1e-3, batch 256, 20k updates (DECISIONS §3); `runs/pilot/` |
| T4 | Metrics | ✅ `eval/metrics.py` |
| T6 | `evaluate()` → `metrics.csv` | ✅ `eval/evaluate.py` |
| T7 | B0 oracle Δt sweep | ✅ `eval/oracle.py` → `runs/B0/metrics.csv` |
| T10 | G3 edge-potential GNN (S3) | ✅ `models/g3.py`, width 32, 1,153 params |
| T9 | Run grid | ✅ `scripts/make_grid.py` (73 configs), `scripts/run_grid.py` (resumable mid-run; evaluates each run when trained) |
| T8 | Statistics + frozen hypotheses + figures | ✅ rules in `analysis/hypotheses.py`, tagged `rules-frozen`; ⬜ figures (need matplotlib) |
| R | Main runs, evaluation, verdicts | 🟨 62/73 done on CPU; CPU run stopped 20 Dec 12:40; remaining 11 (K = 5 on S2 M3 and S3, all K = 20) to run on a GPU. See [status 20 Dec](status/2026-12-20.md) |
| W | Final report | ⬜ step 10 |

### Trainer facts you need

- `python -m whydrift.train.loop --config cfg.yaml [--data data --out runs --overwrite]`
- Run dir `runs/{system}_{model}_K{K}_n{σ}_{integ}-{rollout}_dt{dt}_{hash}/` holds `config.yaml`, `stats.json`, `versions.json`, `train_log.csv` (step, seed, train_loss, val_loss, b_val, b_val_abs, seconds), `ckpt_{step:06d}.eqx` (all seeds stacked).
- `load_checkpoint(run_dir, step) -> (model, stacked_params)`; `seed_params(params, i)`; `checkpoint_steps(run_dir)`; `load_run(run_dir) -> (cfg, stats, model, system)`.
- `val_loss` = one-step standardised MSE on 4,096 fixed val windows (comparable across K). `b_val` = relative energy bias on 10,000 fixed val states **under the rollout integrator** = the only bias used for checkpoint selection.
- B1 configs use `integrator: none`, `rollout_integrator: none`.
- `target_params` may be null when `width` is an integer; use `width: auto` + `target_params` 4482 (S1/S2) or 6288 (S3) for real runs.
- `system_for(name)` gives the locked system (S3 = `FPUTChain(alpha=0, beta=1)`).

---

## 1. Generate the data (≈ 10–30 min, mostly S3)

```
.venv\Scripts\python -m whydrift.physics.generate --system s1
.venv\Scripts\python -m whydrift.physics.generate --system s2
.venv\Scripts\python -m whydrift.physics.generate --system s3
```
Then audit with `whydrift/physics/checks.py` (`audit(name, "data")`): energy error < 1e-8, disjoint splits, zero or few rejections. Record rejection counts from `data/*_meta.json` for the report. `data/` is gitignored.

## 2. Timing pilot (≈ 30 min)

Goal: fix `updates`, `ckpt_every`, and confirm lr 1e-3 / batch 256 work (DECISIONS §3: tune only here, then freeze).

- Configs on **S2**: M1, M3, B1 at K=1; M3 at K=20; M3s leapfrog. Plus **S3** M1 and M3s. `width: auto`, 10 seeds, `updates: 20000`, `ckpt_every: 1000` (= 20 checkpoints).
- Record wall time per run (last `seconds` in `train_log.csv`). Check `val_loss` has flattened by the end; if not, raise `updates` (keep `ckpt_every = updates / 20`).
- Check `b_val` is stable across seeds at the last checkpoint (no seed orders of magnitude off). That is the pilot's H5 sanity check.
- Write the chosen numbers into DECISIONS.md §3 (they are settings, not pass rules) and estimate total grid time = Σ per-config time. If it does not fit by Dec 21 morning, cut **optional** blocks only (DECISIONS §6), never core.

## 3. T4 metrics — `whydrift/eval/metrics.py`

Pure functions of arrays; test against the oracle and `tests/fakes.py`. Definitions are fixed by DECISIONS §4 / spec:

```python
state_error(pred, ref, state_std) -> e [n_ic, T+1]      # ||(x̂-x)/σ_x|| / sqrt(d)
vpt(e, dt, thresh=0.25) -> per-IC first t with e>0.25 (time units), = horizon if never; report median over ICs
energy_drift(system, pred, eps_E) -> [n_ic, T+1]        # |E(x̂_t)-E(x_0)| / max(|E(x_0)|, eps_E), eps_E = 0.01*energy_median
drift_trend(drift, dt) -> slope of log10(median drift) vs t over steps 500..1000, with per-IC values for CIs
one_step_mse(stepper, x, x_next_true, state_std)        # already in train/losses.py; reuse
err_at(e, [10,100,500,1000]), err_auc(e), phase_error(...) (S1/S2), blowup_rate(pred)
```
- Always `System.energy`; NaN (blown-up) trajectories count as blow-ups, VPT ≤ blow-up step, drift = NaN→ treated as +inf for medians.
- S3: also VPT relative to the RK4 oracle at the same Δt (`vpt_rel`).
- Tests: oracle RK4 at Δt=0.05 on S1 → VPT = horizon, drift < 1e-6; NaN trajectory → blow-up; fake model with a known constant energy offset → known drift.

## 4. T6 evaluate — `whydrift/eval/evaluate.py`

```python
evaluate(run_dir, split="test", rollout_integrator=None) -> list[dict]   # one row per (seed, ckpt)
```
- Load `config.yaml`, `stats.json`, every checkpoint. Stepper = `make_stepper(model, θ_seed, dt, rollout_integrator or cfg["rollout_integrator"])`.
- Reference: `load_split(sys, split, dt=dt, n_steps=1000)`; roll out 1,000 steps from all 100 test ICs (`eval/rollout.py`); one-step MSE on all test transitions (or fixed 10k subsample).
- Bias: `eval/bias.energy_bias` on test states with 5 equal-width bins over the system's training energy range (S1/S2 [0.1, 1.6], S3 [0.5, 4.0]).
- Columns = `contracts.METRIC_COLUMNS` with this mapping: `b` = **b_rel** (primary), `s` = s_rel, `b_abs` = absolute b, `b_val` = from `train_log.csv` at that step/seed. Append extra columns rather than editing contracts.py: `b_abs_s`, `drift_trend`, `vpt_rel`, `drift_max`, `b_bin{k}`, `b_rel_bin{k}`, `split`, `rollout_integrator_eval`.
- Write `runs/{id}/metrics_{split}[_{integ}].csv`. Rerun gives identical rows (test). Evaluate S2 runs also on `split="test_ood"`.
- **Mismatch cell (H4/H3 integrator cost):** `evaluate(M3s-rk4 run at Δt=0.1, rollout_integrator="leapfrog")`. No extra training.
- Use `jax.vmap` over seeds for speed; 20 ckpts × 10 seeds × 100 ICs × 1,000 steps is small.

## 5. T7 B0 oracle sweep — `whydrift/eval/oracle.py`

For S1, S2, S3 × {euler, rk4, leapfrog} × Δt ∈ {0.05, 0.1, 0.2, 0.4}: `oracle_stepper` rolled out 1,000 steps from test ICs; same metrics as T6 with `model="B0"`. Output `runs/B0/metrics.csv`. Tests: S1 Euler matches closed-form growth (1+Δt²)^n; leapfrog drift bounded. This is H4's integrator floor and Δt\*.

## 6. T10 G3 — `whydrift/models/g3.py` (S3 only, needed for H2b/H4)

- H_θ = Σᵢ ½pᵢ² + Σ_{bonds} V_θ(r_j), r_j = q_{j+1} − q_j with fixed ends q₀ = q₉ = 0 (9 bonds for 8 masses).
- V_θ: one shared scalar MLP 1 → 1 (two tanh hidden layers), input normalised with bond-length statistics (add `r_mean`, `r_std` to `train_stats` for S3, or compute in `build_model`).
- `acceleration(q) = -∇_q Σ V_θ(r_j)` via `jax.grad`; `vector_field = [p, acceleration]`; `separable=True` (leapfrog allowed); `name="G3"`.
- Much smaller than the MLP budget by design: pick width ~32–64 and **report** its count (DECISIONS §2).
- Register in `models/__init__.py` (`MODEL_CLASSES`, `_STATS_FIELDS`); tests like `tests/test_vector_models.py` (shapes, separability, leapfrog allowed, forces sum to zero for interior-only translation… optional, gradient through rollout, one-step loss decreases on S3).

## 7. T9 run grid — `scripts/make_grid.py`

Generate `whydrift/train/configs/grid/*.yaml` from DECISIONS §6, all with `width: auto`, `target_params` 4482/6288, `seeds: [0..9]`, `precision: float64`, optimizer from the pilot.

| Block | Configs |
|---|---|
| Base (Δt 0.1, K 1, σ 0, RK4): B1, M1, M2, M3 × S1/S2/S3 | 12 |
| Separable, leapfrog: M2s, M3s × 3 systems; G3 on S3 | 7 |
| K = 5: B1, M1, M2, M3 × 3 | 12 |
| σ = 0.01 at K = 1: same models | 12 |
| K = 20: M1, M3 × 3 | 6 |
| Δt ∈ {0.05, 0.2, 0.4} × M3s (leapfrog, rk4) × 3 | 18 |
| **Grid fixes (scope only, add to DECISIONS changelog):** M3s rk4 at Δt 0.1 × 3 (H4's RK4 arm at 0.1 + the mismatch cell); G3 leapfrog at Δt {0.05, 0.2, 0.4} (H4 names G3 on S3) | 3 + 3 |
| **Core total** | **73 configs × 10 seeds** |

Optional if time remains, in order: K ∈ {2, 10}; σ = 0.03; M2s in the Δt sweep.
Print the count per hypothesis. Add `scripts/run_grid.py` that trains every config not yet trained (skip dirs with `train_log.csv`), logs failures and continues, then evaluates.

## 8. T8 analysis — freeze before the main runs

- `analysis/stats.py`: `bootstrap_ci(values, stat, n=10_000, seed=0)` (percentile, over seeds), `paired_bootstrap(a, b)` (paired by seed), `spearman_with_ci`, `diff_of_spearman_ci` (paired bootstrap of ρ₁ − ρ₂).
- `analysis/hypotheses.py`: one function per hypothesis, reading the metrics CSVs, returning `{verdict: PASS|FAIL|INCONCLUSIVE, estimate, ci, n, notes}`. Encode **exactly** DECISIONS §5, including the pre-registered "VPT capped" rule (≥ half the ICs at the horizon in both arms → use final drift) and H5's within-checkpoint-index control.
- Tests with synthetic tables that produce each verdict.
- **Commit, then `git tag rules-frozen`, before step 9.** Never change a rule after that (README guardrail); if forced to, record it in DECISIONS changelog with the reason.
- `analysis/figures.py` (matplotlib, PDF + PNG into `report/figures/`):
  1. Energy drift vs time per model, per system (median over ICs, band over seeds) — base cell.
  2. VPT / drift bars for the M1 → M2 → M3 ladder with CIs and the gap-closure r (H2a).
  3. M2s vs M3s vs G3 drift on S1/S2/S3 (H2b).
  4. K and noise effects per model (H3).
  5. Δt sweep: drift vs Δt for B0 (each integrator) and learned M3s/G3 (leapfrog vs RK4), Δt\* marked (H4).
  6. |b_rel| vs final drift scatter, coloured by model, log-log, with ρ for |b| and for one-step MSE (H5); plus predicted drift t·|b| vs observed.
  7. S2 out-of-range: VPT and drift, in- vs out-of-distribution.
  8. Phase portrait examples (S2, high energy).

## 9. Main runs, evaluation, verdicts

`scripts/run_grid.py` → `evaluate` on every run (test; S2 also test_ood; mismatch cell) → `oracle.py` → `hypotheses.py` → `figures.py`. Write `results/summary.md` with the verdict table and key numbers. Mark every number that is an estimate rather than a run.

## 10. Final report — `report/main.tex` (NeurIPS style already set up)

5 pages, reuse the mid-report (`report/mid_report.pdf`) for intro, related work and methods; update methods to the JAX package and DECISIONS. Structure:
1. Introduction and the five hypotheses (state the pass rules briefly).
2. Related work (as mid-report).
3. Setup: systems (β-FPUT), data (DOP853 1e-12, 40/400 time units), models + parameter counts table, training (K-step loss, noise, 10 seeds), metrics (VPT, drift, b_rel), statistics (bootstrap, frozen rules, tag `rules-frozen`).
4. Results: one subsection per hypothesis, verdict first, figure, CI. Report negatives (H4 on S3 at Δt = 0.4 is expected to fail).
5. Discussion: what reduces drift, when, why; limits (single laptop CPU, small models, prototype→JAX numbers differ slightly from the mid-report).
6. Conclusion. LLM usage statement. Reproducibility: commands + tag.

## Timeline

| When | Work |
|---|---|
| Sun 20 Dec | Steps 1–2 (data, pilot) → steps 3–5 (metrics, evaluate, oracle) → step 6 (G3) → step 7 (grid) → step 8 (freeze rules) → launch step 9 overnight |
| Mon 21 Dec | Evaluate, verdicts, figures; start writing the report |
| Tue 22 Dec | Finish report, check every number against `results/`, submit; push branch |

## Working rules (repeat of the guardrails)

- Each step ships with tests; `pytest -q` passes before every commit.
- Drift and b use `System.energy` only. Checkpoint selection uses val (`val_loss`, `b_val`) only, never test.
- Rollout error is never a loss. Training and rollout integrators match except the single RK4 → leapfrog cell.
- Never change a pass rule after main-run results exist.
- Don't edit `contracts.py` / `common.py` without noting it in DECISIONS (they are shared).
- Push the branch (or a fork) once the user approves; the repo is Rana's.
