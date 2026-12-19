"""Write the core run grid (DECISIONS.md section 6) as config files.

    python scripts/make_grid.py [--out whydrift/train/configs/grid]

73 configurations x 10 seeds. Optimiser settings come from the timing pilot
(DECISIONS.md section 3) and are the same for every run. Prints the count per
block and per hypothesis.
"""

import argparse
from collections import Counter
from pathlib import Path

import yaml

# ---- fixed by the pilot (DECISIONS.md section 3); same for every run ----
UPDATES = 20_000
CKPT_EVERY = UPDATES // 20  # 20 checkpoints
LR, BATCH = 1e-3, 256

SYSTEMS = ("s1", "s2", "s3")
TARGET = {"s1": 4482, "s2": 4482, "s3": 6288}
LADDER = ("B1", "M1", "M2", "M3")


def config(system, model, integ="rk4", dt=0.1, K=1, sigma=0.0, rollout=None):
    if model == "B1":
        integ = rollout = "none"
    return dict(
        system=system, model=model, width="auto", target_params=TARGET[system], activation="tanh",
        integrator=integ, rollout_integrator=rollout or integ, dt=dt, K=K, noise_sigma=sigma,
        optimizer=dict(name="adam", lr=LR, batch_size=BATCH), updates=UPDATES, ckpt_every=CKPT_EVERY,
        seeds=list(range(10)), precision="float64",
    )


def grid() -> list[tuple[str, dict]]:
    """(block, config) for every core configuration, in run order (cheapest blocks first)."""
    g = []
    for s in SYSTEMS:
        g += [("base", config(s, m)) for m in LADDER]
    for s in SYSTEMS:
        g += [("separable", config(s, m, "leapfrog")) for m in ("M2s", "M3s")]
    g.append(("separable", config("s3", "G3", "leapfrog")))
    for s in SYSTEMS:
        g.append(("m3s_rk4_dt0.1", config(s, "M3s", "rk4")))
    for s in SYSTEMS:
        g += [("noise", config(s, m, sigma=0.01)) for m in LADDER]
    for s in SYSTEMS:
        for dt in (0.05, 0.2, 0.4):
            g += [("dt_sweep", config(s, "M3s", integ, dt=dt)) for integ in ("leapfrog", "rk4")]
    for dt in (0.05, 0.2, 0.4):
        g.append(("g3_dt_sweep", config("s3", "G3", "leapfrog", dt=dt)))
    for s in SYSTEMS:
        g += [("K5", config(s, m, K=5)) for m in LADDER]
    for s in SYSTEMS:
        g += [("K20", config(s, m, K=20)) for m in ("M1", "M3")]
    return g


def name(cfg) -> str:
    return (f"{cfg['system']}_{cfg['model']}_K{cfg['K']}_n{cfg['noise_sigma']:g}_"
            f"{cfg['integrator']}_dt{cfg['dt']:g}")


HYPOTHESIS_BLOCKS = {
    "H1": ("base", "separable", "m3s_rk4_dt0.1", "noise", "dt_sweep", "g3_dt_sweep", "K5", "K20"),
    "H2a": ("base",),
    "H2b": ("separable",),
    "H3": ("base", "K5", "noise", "K20"),
    "H4": ("separable", "m3s_rk4_dt0.1", "dt_sweep", "g3_dt_sweep"),
    "H5": ("base", "separable", "m3s_rk4_dt0.1", "noise", "dt_sweep", "g3_dt_sweep", "K5", "K20"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="whydrift/train/configs/grid")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g = grid()
    names = [name(c) for _, c in g]
    assert len(set(names)) == len(names), "duplicate configuration"
    for i, (_, c) in enumerate(g):
        (out / f"{i:02d}_{name(c)}.yaml").write_bytes(yaml.safe_dump(c, sort_keys=False).encode())  # LF on every OS
    blocks = Counter(b for b, _ in g)
    for b, n in blocks.items():
        print(f"{b:<15} {n:3d}")
    print(f"{'total':<15} {len(g):3d} configurations x 10 seeds = {10 * len(g)} runs")
    for h, bs in HYPOTHESIS_BLOCKS.items():
        print(f"{h:<4} uses {sum(blocks[b] for b in bs):3d} configurations ({', '.join(bs)})")


if __name__ == "__main__":
    main()
