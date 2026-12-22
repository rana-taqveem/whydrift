"""Exploratory extensions (branch `extensions`, not part of the frozen study).

Nothing here changes a frozen rule, verdict or core module. Every quantity is
computed from trained checkpoints and the true equations only.

- one_step.py   one-step decomposition of the error: energy part (b) and
                timing part (tau), plus the phase-space volume change per step.
- projection.py rollouts that are projected back onto the starting energy
                after every step ("does fixing the energy fix the trajectory?").
- run.py        command line: score run directories and write ext_*.csv.
"""
