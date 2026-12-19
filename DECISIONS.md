# whydrift: Locked decisions and frozen pass rules

**Locked: 20 December 2026, before any main-run result exists.** Decided by Sami.

**Principle.** We take the **revised proposal (v2, 13 Nov)** wherever it makes the stronger research claim: the hypotheses, pass rules, b definition and S3 system. We take **Rana's README and code** wherever they make the stronger engineering choice: reference data, horizons, guardrails, contracts and the Δt-sweep mechanics. Where the two only differ in scope, we run the union.

This file overrides any conflicting **[PROPOSED]** or **[OPEN]** item in the README and in `spec.md`. Per the README guardrail, no rule below may change after main-run results exist. Any later change must be recorded under "Changelog" at the end of this file, with its reason.

---

## 1. Systems and data (Rana's engineering, proposal's S3)

| Item | Decision | Source |
|---|---|---|
| S1, S2 | as implemented in `physics/systems.py` | Rana |
| **S3** | **β-FPUT**: 8 unit masses, fixed ends, V(r) = ½r² + ¼r⁴, i.e. `FPUTChain(alpha=0.0, beta=1.0)` | Proposal |
| S3 energy range | E ∈ [0.5, 4.0] for train, val and test | baseline v0 data card |
| S3 sizes | 500 / 100 / 100 initial conditions, disjoint seeds | Proposal + data card |
| Reference solver | DOP853, rtol = atol = 1e-12; reject any trajectory with relative energy error > 1e-8 | Rana (stricter than proposal) |
| Storage | every 0.05 time units; `load_split` is the only way to subsample | Rana |
| Lengths | train and val: 40 time units; test: 400 time units | Rana (keeps the proposal's 10× test/train ratio, and gives 1,000 test steps at every Δt) |
| S2 out-of-range test | train E ∈ [0.1, 1.6], `test_ood` E ∈ [1.7, 1.95] | Proposal |

Reason for β over α: α-FPUT's cubic term lets high-energy trajectories escape over a barrier, adding blow-ups unrelated to learning. β has no such failure mode and matches the proposal, the mid-report and the prototype data.

## 2. Models (proposal + Rana's contracts)

- Models: B1, M1, M2, M3, M2-s, M3-s on S1/S2/S3; G3 on S3 only. No G1/G2.
- Two-hidden-layer tanh MLPs. Parameter counts matched within ±10% of **4,482 (S1/S2)** and **6,288 (S3)**, and reported. G3 is smaller by design; report its count.
- Every model implements `contracts.Model` unchanged. `contracts.py` and `common.py` are not edited.

## 3. Training (union of proposal and README)

| Item | Decision |
|---|---|
| Loss | K-step unrolled loss in standardised state units (spec §3.3); rollout error is never a loss |
| K | core {1, 5}; curve {2, 10, 20} (K = 20 at least for M1 and M3) |
| Noise σ | core {0, 0.01}; optional {0.03}; units of per-dimension training state std, starting state only |
| Integrator | training integrator = rollout integrator; one mismatch cell: M3-s trained with RK4, rolled out with leapfrog (evaluation only, no extra training) |
| Δt sweep | Δt ∈ {0.05, 0.1, 0.2, 0.4}; **retrain at each Δt** |
| Seeds | 10 per configuration, one vectorised call |
| Optimiser | Adam, fixed number of updates, no early stopping; lr 1e-3, batch 256 unless the pilot shows they fail (tuned in the pilot only, then fixed for all runs) |
| Checkpoints | **20**, evenly spaced (superset of the proposal's 10) |
| **Pilot result (20 Dec)** | **lr 1e-3, batch 256, 20,000 updates, checkpoint every 1,000**, all runs. S2 val loss flattens by ~10k updates; S3 M3-s still improves slowly to 20k (val 5.6e-6 → 2.9e-6); S3 M1 plateaus at ~1e-3 (identity step: 2.9e-2) at lr 1e-3 and 3e-4 alike, with train ≈ val, so a capacity limit, not the lr. b_val at the last checkpoint stays within ~2 decades across seeds (no outlier seed). Wall time per 10-seed run (laptop, 16 threads): B1 1.2 min, M1 4, M3 8, M3-s 4–6, K = 20 M3 ≈ 3 h (measured 534 s / 1,000 updates). Evaluation ≈ 1–2 min per run. Estimated grid ≈ 23 h training + ≈ 2.5 h evaluation (estimate). Concurrency measured on S2 M3, 3,000 updates: 1 / 3 / 5 processes and 6 single-threaded processes give 52 / 56 / 58 / 56 updates/s for the whole machine, so parallel shards gain ≤ 10% and the grid runs as one process, cheapest blocks first (K = 20 last). |
| Precision | float64 |
| Statistics | training-split only, saved per run |

## 4. Metrics

As README §8 and spec §3.4, with these fixed choices:

- **VPT:** first time standardised state RMSE > 0.25; median over ICs; capped at the horizon. On S3 also reported relative to the RK4 oracle.
- **Energy drift:** |E(x̂ₜ) − E(x₀)| / max(|E(x₀)|, ε), ε = 1% of median training energy, always with `System.energy`. Final drift at step 1,000; trend = slope of log10 drift over steps 500–1,000.
- **Horizon:** 1,000 steps within one Δt. Compare across Δt in time units (H4).
- **Energy bias (proposal's definition, primary):**
  `b_rel = mean_i [E(Φ_θ(x_i)) − E(x_i)] / E(x_i)`, with `s_rel` its standard deviation.
  The absolute versions `b`, `s` (README) are computed alongside. Since the exact flow conserves energy, E(Φ*(x)) = E(x), so neither needs a reference integration.
  `b` on test states feeds the H5 correlations. `b_val` on validation states is the only bias used to select checkpoints. Also computed in 5 equal-width energy bins over the training energy range.
- **"VPT capped" rule (pre-registered):** when at least half the ICs reach the horizon in **both** arms of a comparison, VPT cannot separate them. That comparison then uses final drift instead, and the report says so. This applies to H1, H3 and H5.

## 5. Hypotheses and frozen pass rules

Shared: 95% percentile bootstrap over seeds, 10,000 resamples, fixed RNG seed; every test per system, nothing pooled across systems; errors and drift on a log scale; each verdict is **PASS / FAIL / INCONCLUSIVE**, and negative results are reported.

| ID | Pass rule | Source |
|---|---|---|
| **H1** Accuracy ≠ stability | Within each model class, per system: Spearman ρ between one-step MSE and VPT (final drift where VPT is capped), over configuration × seed at the final checkpoint. PASS if the CI upper bound of \|ρ\| < 0.5 in at least 2 of 3 systems. | Proposal |
| **H2a** Acceleration structure | At the base cell (Δt = 0.1, K = 1, σ = 0, RK4): r = (e_M1 − e_M2)/(e_M1 − e_M3), computed for VPT and for log final drift. PASS if the CI of r lies above 0.5. INCONCLUSIVE if the CI of e_M1 − e_M3 includes 0. | Proposal = README |
| **H2b** Energy structure needs > 1 DOF | Leapfrog, separable models: PASS if M2-s and M3-s show no CI-separated difference in final drift on S1 and S2, **and** on S3 M2-s drifts more than M3-s with the paired (by seed) CI of the log-drift difference above 0. G3 reported alongside. | Proposal = README |
| **H3** Training objective | PASS if (a) the VPT gain from K = 1 to K = 5 is larger for M1 and for B1 than for M3 (CI of the gain difference above 0), and (b) σ = 0.01 at K = 1 recovers at least half of the K = 5 gain (point estimate ≥ 0.5, CI reported). Capped rule applies. Secondary (README): does drift improve for every model? | Proposal |
| **H4** Integration | With integrator-matched training: PASS if leapfrog keeps the energy error of the Hamiltonian separable models (M3-s; G3 on S3) **bounded** at every Δt ∈ {0.05, 0.1, 0.2, 0.4}, **and** RK4 drifts at Δt ≥ 0.2. *Bounded* = the CI of the drift trend over steps 500–1,000 includes or lies below 0. *Drifts* = that CI lies above 0. **Δt\*** (reported, not a pass rule) = smallest Δt at which B0 drift ≥ 10% of the best learned model's drift. | Proposal + README's crossover as Δt\* |
| **H5** Mechanism | (a) Paired bootstrap CI of ρ(\|b_rel\|, drift) − ρ(one-step MSE, drift) above 0, per system. To control for training progress, it is computed on final checkpoints across configurations and also within each checkpoint index; the main verdict uses final checkpoints. (b) Practical test: within each run and seed, pick the checkpoint with lowest \|b_val\| and the one with lowest `val_loss`. PASS if the paired-by-seed CI of their VPT difference lies above 0 (drift where VPT is capped). | Proposal; within-index control from the mid-report |

These rules are encoded in `analysis/hypotheses.py` and committed with the tag **`rules-frozen`** before the main runs.

## 6. Run grid (core)

Base cell: Δt = 0.1, K = 1, σ = 0, RK4 (leapfrog for separable models in H2b/H4).

| Block | Configurations |
|---|---|
| B1, M1, M2, M3 × S1/S2/S3 | 12 |
| M2-s, M3-s (leapfrog) × 3 systems; G3 on S3 | 7 |
| K = 5 for B1/M1/M2/M3 × 3 systems | 12 |
| σ = 0.01 at K = 1, same models | 12 |
| K = 20 for M1, M3 × 3 systems | 6 |
| Δt ∈ {0.05, 0.2, 0.4} × M3-s (leapfrog, RK4) × 3 systems | 18 |
| M3-s RK4 at Δt = 0.1 × 3 systems (H4's RK4 arm at 0.1; also the mismatch cell) | 3 |
| G3 leapfrog at Δt ∈ {0.05, 0.2, 0.4} on S3 (H4 names G3) | 3 |
| **Core total** | **73 configurations × 10 seeds = 730 runs** |

Evaluation only, no training: B0 oracle Δt sweep, the RK4 → leapfrog cell, the S2 `test_ood` evaluation, and all of H1 and H5.
Optional, in this order if time allows: K ∈ {2, 10}; σ = 0.03; M2-s and G3 in the Δt sweep.

## 7. Guardrails

README "Guardrails" and spec §7 apply unchanged.

## 8. Reporting notes

- Mid-report numbers came from the NumPy prototype. Final numbers come from the JAX package and its data, so they may differ slightly; the report says so.
- If S3 or G3 is not finished in time, the report states which hypotheses lose their S3 case (H2b's positive case), rather than dropping them silently.

---

## Changelog against README §9 and spec

| Item | Was | Now | Reason |
|---|---|---|---|
| H1 | \|ρ\| < 0.5 per system, pooled across models | within model class, CI upper bound, ≥ 2 of 3 systems | pooling across classes confounds the correlation; matches proposal |
| H3 | drift better for every model | VPT, larger gain for M1/B1 than M3, noise ≥ ½ of K = 5 gain | more specific and falsifiable; matches proposal; README's version kept as secondary |
| H4 | crossover definition only | proposal's two falsifiable claims; crossover kept as Δt\* | a rule that always yields a number cannot fail |
| H5 (b) | \|b\|-chosen checkpoints drift less | longer VPT (drift where capped) | matches proposal and mid-report |
| b | absolute | relative primary, absolute alongside | matches drift metric (relative) and the mid-report |
| S3 | form open, spec leaned α | β-FPUT, β = 1 | see §1 |
| K, σ, checkpoints | {1, 5, 10, 20}; 0.01; ≥ 20 | union with proposal; 20 checkpoints | scope only |
| VPT cap | not handled | pre-registered capped rule | S1 VPT already hits the cap |
| Rule encoding (20 Dec, before main runs) | wording only | `analysis/hypotheses.py` docstring E1–E10 fixes the mechanical choices the wording leaves open (seed statistic, independent vs paired resampling, capped-rule scope, H1 class aggregation, H2b "CI-separated" = arm CIs do not overlap, H3(b) models, H4 trend statistic) | so the rules can run; none changes a threshold or a direction |
| Run grid (20 Dec, scope only) | 67 configurations | 73: + M3-s RK4 at Δt 0.1 × 3; + G3 leapfrog Δt sweep on S3 | H4 needs an RK4 arm at Δt = 0.1 and names G3; no pass rule changed |
