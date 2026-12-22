# whydrift results: H1–H5 verdicts and key numbers

**20 Dec 2026, 23:30 PKT.** All 73 core configurations (× 10 seeds = 730 models) are trained and scored, and the
frozen rules have been applied. This file feeds the final report (PLAN step 10).

- Rules: `whydrift/analysis/hypotheses.py`, unchanged since the tag `rules-frozen` (`303a735`). `git diff rules-frozen -- whydrift/analysis/hypotheses.py whydrift/analysis/stats.py` is empty.
- Full machine-readable verdicts: [`verdicts.json`](verdicts.json) (91 entries). Figures: `report/figures/fig1`–`fig8` (PDF + PNG).
- Every number below comes from the frozen statistics: an arm = mean over 10 seeds of per-seed medians over 100 test
  ICs, with a 95% percentile bootstrap over seeds (10,000 resamples, fixed seed). Drift = relative energy error at step 1,000,
  as log10. VPT is in time units (horizon 100 at Δt = 0.1). Nothing here is an estimate unless it says so.

## Verdicts

| Hypothesis | S1 | S2 | S3 | Overall |
|---|---|---|---|---|
| **H1** one-step accuracy does not predict stability | FAIL | FAIL | FAIL (M3 alone passes) | **FAIL** |
| **H2a** M2 closes > ½ of the M1 → M3 gap | FAIL | FAIL | FAIL (passes on VPT, fails on drift) | **FAIL** |
| **H2b** overlapping oscillator intervals and higher force-model drift on S3 | PASS | PASS | PASS | **PASS** |
| **H3** K = 5 helps black boxes more; noise recovers ≥ ½ | FAIL | FAIL | FAIL | **FAIL** |
| **H4** leapfrog bounded at every Δt, RK4 drifts at Δt ≥ 0.2 | FAIL | FAIL | FAIL (RK4 arm passes everywhere) | **FAIL** |
| **H5a** \|b\| predicts drift better than one-step MSE | PASS | PASS | PASS | **PASS** |
| **H5b** \|b_val\| checkpoint choice gives longer VPT | FAIL | FAIL | FAIL | **FAIL** |

**The main result, in one line:** the per-step energy bias b, measured from one step with no rollout, ranks long-run
drift better than one-step error on all three systems (H5a). That supports the mechanism. Using |b| to *choose
checkpoints* does not help (H5b). Of the other hypotheses only H2b passes.

## Per hypothesis

### H1. The weak-association rule failed overall.
Spearman ρ(one-step MSE, VPT) within each class over configurations × seeds, final checkpoint. S1 uses final drift
because VPT is capped there. |ρ| CI upper bounds are 0.76–0.97 on S1/S2 for every class. On S3: M3 passes (ρ = 0.15
[−0.17, 0.39]); B1 narrowly fails (−0.10, upper 0.58); M1, M2, M3-s and G3 fail (|ρ| up to 0.95). M2-s is not evaluable
(1 configuration). A failed upper-bound test can also reflect uncertainty. S3 B1 has a CI spanning zero. The gap between
accuracy and stability shows up *across* classes, which is exactly what H5a measures (fig. 6, bottom row: ρ(MSE, drift)
pooled = 0.53 / 0.61 / 0.73).

### H2a: acceleration structure (FAIL). Fig. 2.
r = (e_M1 − e_M2)/(e_M1 − e_M3), base cell (RK4, Δt 0.1, K 1, σ 0):

| System | r on VPT | r on log10 drift |
|---|---|---|
| S1 | INCONCLUSIVE (all capped at 100) | 0.29 [0.07, 0.51] |
| S2 | 0.43 [−0.84, 0.89] | 0.13 [−0.13, 0.35] |
| S3 | **1.02 [0.90, 1.15]** | 0.38 [0.26, 0.49] |

On the chain, learning the acceleration (M2) gives *all* of the HNN's gain in prediction time (VPT 1.7 → 26.0 vs M3
25.4), but only 13–38% of its drift reduction on any system. Gruver et al.'s claim holds for trajectory accuracy on S3
and not for energy.

### H2b: position-only force versus learned potential (PASS). Fig. 3.
Leapfrog, Δt 0.1. log10 drift M2-s vs M3-s: S1 −3.16 [−3.34, −3.00] vs −3.28 [−3.44, −3.06] (CIs overlap), S2
−2.80 [−3.06, −2.55] vs −2.84 [−3.11, −2.62] (overlap). On S3, M2-s drifts more by **0.755 [0.685, 0.824] decades**
(paired by seed). G3 has the lowest learned drift in the S3 base table at −2.62 [−2.65, −2.59] with **1,153 parameters** vs 6,288 for the MLPs.

### H3: training objective (FAIL on every system). Fig. 4.
Mean VPT / log10 drift (K = 1 → K = 5 → σ = 0.01 at K = 1 → K = 20):

| | B1 | M1 | M2 | M3 |
|---|---|---|---|---|
| S1 | 100/−1.38 → 98.8/−1.21 → 47.0/−0.20 → — | 100/−1.04 → 100/−1.22 → 47.3/−0.20 → 100/−0.90 | 100/−1.66 → 100/−1.87 → 63.7/−0.70 → — | 100/−3.20 → 100/−3.22 → 49.8/−2.36 → 100/−3.16 |
| S2 | 78.0/−1.20 → 82.8/−1.33 → 46.2/−0.62 → — | 81.6/−1.28 → 85.2/−1.44 → 46.8/−0.60 → 91.3/−1.55 | 89.4/−1.47 → 89.9/−1.64 → 53.2/−0.71 → — | 100/−2.68 → 100/−2.98 → 77.8/−1.92 → 100/−2.88 |
| S3 | 1.7/−0.26 → 1.7/−0.08 → 1.7/−0.42 → — | 1.7/−0.08 → 1.7/−0.05 → 1.7/−0.24 → 6.7/−0.12 | 26.0/−0.82 → 29.6/−0.95 → 21.8/−0.81 → — | 25.4/−2.04 → 25.5/−2.09 → 19.9/−1.96 → 27.3/−1.92 |

- (a) The K = 5 gain is not reliably larger for M1 or B1 than for M3 on any system; every CI includes 0. The capped rule
  switched S1 and S2 to drift.
- (b) The K = 5 gain itself has a CI above 0 only for S2 M3 (drift) and S3 B1/M2 (VPT). There, noise "recovers" −2.6, −0.2
  and −1.2 of it: noise makes things worse, not better.
- **Finding to report:** input noise σ = 0.01 (in training-std units, start state only) **cuts VPT on S1/S2 for every
  model**, to 46–78 (from 78–100), and raises drift by 0.6–1.2 decades. On S3 it leaves B1/M1 unchanged and shortens M2/M3. K = 20 helps M1 on S2 (VPT 81.6 → 91.3) and S3 (1.7 → 6.7); none of
  these differences clears a frozen rule.

### H4: integration (FAIL; the RK4 arm passes). Fig. 5.
The RK4 arm passes on every system: M3-s RK4 drift trend CI is above 0 at Δt 0.2 and 0.4. The leapfrog "bounded" arm
fails on every system, because some trends are tiny but CI-separated above 0:
- S1 M3-s at Δt 0.05 / 0.1 / 0.2 (largest 4.5e-3 decades per time unit);
- S2 M3-s at 0.05;
- S3 M3-s at 0.4, and G3 at 0.05 / 0.2 / 0.4.

Mean log10 drift, M3-s leapfrog vs RK4 (fig. 5):
- Leapfrog drifts less only where RK4's own integrator error takes over: at Δt 0.4 on S1/S2 (by 1.30 and 0.66 decades) and
  at Δt ≥ 0.2 on S3 (by 0.93 and 1.03).
- At smaller Δt, RK4-trained models drift slightly *less* (by 0.04–0.43 decades).
- Where RK4 loses, learned RK4 drift equals the B0 RK4 oracle's (e.g. S1 Δt 0.4: −1.27 vs −1.27). The integrator, not the
  model, sets the drift there.
- No learned run blew up. The S3 leapfrog *oracle* blows up at Δt 0.4.
- Correction to the 20 Dec status note: it says leapfrog drifts "1–2 decades less than RK4 at Δt ≥ 0.2". That holds only
  for the cells above.
**Δt\*** (reported, not a pass rule): RK4 0.2 / 0.2 / 0.1, leapfrog 0.05 / 0.05 / 0.05 on S1 / S2 / S3. Above Δt\*,
integrator error is ≥ 10% of the best learned model's drift.

**Mismatch cell** (M3-s trained with RK4, rolled out with leapfrog, Δt 0.1; evaluation only):

| System | VPT, RK4/RK4 | VPT, RK4/leapfrog | VPT, leapfrog/leapfrog | log10 drift (same order) |
|---|---|---|---|---|
| S1 | 100 | 100 | 98.1 | −3.71 / −3.13 / −3.28 |
| S2 | 100 | 100 | 100 | −2.90 / −2.79 / −2.84 |
| S3 | **62.8** | 39.9 | 27.4 | −2.49 / −2.36 / −2.40 |

Swapping the integrator at rollout costs accuracy on S3. On the chain, RK4 training gives a much longer VPT than
leapfrog training at the same Δt.

### H5: mechanism (a PASS, b FAIL). Fig. 6.
(a) ρ(|b_rel|, drift) − ρ(MSE, drift), over every learned configuration × seed at the final checkpoint (paired seed
bootstrap):

| System | ρ(\|b\|, drift) | ρ(MSE, drift) | difference |
|---|---|---|---|
| S1 | 0.94 | 0.53 | **0.41 [0.35, 0.48]** |
| S2 | 0.92 | 0.61 | **0.32 [0.27, 0.36]** |
| S3 | 0.79 | 0.73 | **0.06 [0.04, 0.08]** |

- Within-checkpoint-index control (reported, not voted): the difference is positive at 20/20 checkpoint indices on S1 (0.25–0.47)
  and S2 (0.07–0.37), and at 14/20 on S3 (−0.05 to 0.11). It is not an artefact of training progress.
- In fig. 6 (top), most points lie near the line drift = 1,000·|b| on S1/S2. That is what linear accumulation n·b over
  n = 1,000 steps predicts. Many energy-model points (M3, M3-s) sit below it, as expected when per-step errors partly cancel.

(b) Picking each run's checkpoint by lowest |b_val| instead of lowest `val_loss` (the two picks differ in 88–90% of
cases):
- S1: −0.004 [−0.05, 0.04] in −log10 drift (capped rule fired). No difference.
- S2: −0.014 [−0.06, 0.04]. No difference.
- S3: **−2.7 [−3.2, −2.2] time units of VPT**. The |b|-chosen checkpoint is *worse*.

**Reading:** b explains drift, but on validation states it is a noisy selection signal. Minimising it alone
trades away trajectory accuracy.

## Other results for the report

- **S2 out of range** (fig. 7, E ∈ [1.7, 1.95], near the separatrix at E = 2): VPT collapses from 78–100 to **7–11** for
  every model. Log drift barely moves (M3 −2.68 → −2.67, M3-s −2.84 → −2.90). Energy conservation carries over out of
  range; trajectory accuracy does not. The RK4 oracle keeps VPT 100, so the loss is a learning error.
- **Base cell** (fig. 1), log10 final drift, ordered from best to worst:
  - S1: M3 −3.20; M2 −1.66; B1 −1.38; M1 −1.04.
  - S2: M3 −2.68; M2 −1.47; M1 −1.28; B1 −1.20.
  - S3: M3 −2.04; M2 −0.82; B1 −0.26; M1 −0.08.

  The B0 RK4 oracle at the same Δt sits below the best model by 1.7 (S1, −4.86), 2.4 (S2, −5.06) and only 0.6 decades
  (S3, −2.68). Learning error dominates at Δt 0.1 on S1/S2; on the chain, integrator error is already close, hence
  RK4 Δt\* = 0.1 there.
- **Parameter counts** (report table): B1/M1 4,482 (S1/S2) and 6,288 (S3); M2/M3 4,417 and 6,231–6,239; M2-s/M3-s
  4,486 and 6,291–6,327; G3 1,153. All MLPs are within 1.5% of the budget (DECISIONS §2).

## Provenance and reproducibility (for the methods section)

- **Hardware.** 62 configurations were trained and scored on Sami's laptop CPU (20 Dec, 04:30–12:40). The 11 slowest were
  trained on a Colab **NVIDIA L4** in float64 (20 Dec, 10:26–13:37 UTC, 3.2 h): S2 M3 K5, S3 B1/M1/M2/M3 K5, and
  M1/M3 K20 × 3 systems. They were scored on Rana's Mac CPU. GPU logs are in `runs/gpu_l4/`; each GPU run has a
  `device.json`. Same code commit for training (`26c5e32`), same pinned packages, float64 everywhere.
- **Data.** One reference dataset (`data/`, Git LFS, `data/SHA256SUMS` and `data/ARRAY_FINGERPRINTS` verified). Every
  run was scored against it. Colab trained on data regenerated from the same fixed seeds. It matches the committed data
  to round-off: train/val ≤ 6e-13; initial conditions and energies identical to ≤ 1e-13. (The chaotic S3 test reference,
  never used in training, matches to 8e-5.)
- **Cross-machine checks** (run 20 Dec, Mac vs Sami's laptop):
  - The B0 oracle sweep, recomputed here, matches his to ≤ 5e-11 relative, with the same blow-ups.
  - Re-scoring one of his runs (S1 M3 base) gives identical metrics (≤ 2e-15).
  - Training is reproducible on one machine, but **not bit-for-bit across CPU and GPU**. On the overlapping S2 M3 K5 run,
    CPU and L4 agree to 1e-14 at update 1,000. Round-off then grows about 10× per 1,000 updates, so by ~10k updates
    each seed is a different, statistically equivalent run: seed-median val loss is 1.2e-8 (CPU) vs 2.3e-8 (L4) at update
    13,000. That is within the seed-to-seed spread of 4e-9 to 9e-8. The report should say that the GPU-trained
    configurations equal the CPU ones in distribution, not to the bit. That run is the complete L4 one; Sami's partial CPU copy (13/20
    checkpoints) was replaced.
- **Rerun.** `python -m whydrift.analysis.hypotheses --runs runs --out results/verdicts.json` reproduces `verdicts.json`
  byte for byte (checked). `python -m whydrift.analysis.figures` re-plots from the cached rollout curves
  (`results/curves.npz`); add `--recompute` to roll out again.

## Exploratory: learning-rate sensitivity of the base cell (22 Dec, after the verdicts)

Why: the mid-report's prototype B1 drifted 5–6× less than the grid's B1 on S1/S2. The only material difference is the
optimiser schedule: the prototype decayed Adam's learning rate from 1e-3 to 1e-5 (cosine); the frozen grid keeps 1e-3
constant (DECISIONS §3). With a constant rate, val loss never settles (S1 B1 seeds span 100× at the final checkpoint).

What: the 12 base-cell configurations retrained with the cosine schedule, nothing else changed
(`scripts/lr_sensitivity_train.py`; "constant" mode reproduces the committed S1 B1 metrics exactly). Metrics in
`lr_sensitivity/runs/` (no checkpoints). Table and macros: `python -m whydrift.analysis.lr_sensitivity` →
`report/tables/t5_lr_sensitivity.tex`, `numbers_lr.tex`; report Discussion and appendix Table 7.

Findings (frozen H2a/H5 code applied to these 12 runs only; no verdict changes):
- S1/S2: drift falls 0.8–1.5 decades for every model, one-step MSE 14–95×; all S2 models reach the VPT cap. M3 stays
  best by ≥ 1.5 decades. H2a still fails; H5a still passes on the base cell; H5b still fails (|b| pick now slightly worse).
- S3: B1/M1 stay broken (VPT 1.7), so their failure is capacity, not the optimiser. M2 improves (drift −0.82 → −1.46,
  VPT 26 → 34) and H2a's drift r becomes 0.62 [0.60, 0.64] (would pass). On the S3 base cell |b| no longer ranks drift
  (ρ 0.25 vs 0.71 for MSE); among the trajectory-tracking M2/M3 it still does (0.42 vs −0.71).
- Reading: verdicts stand as pre-registered, but absolute errors are optimiser-limited and the S3 cases of H2a and H5a
  depend on training quality.
