"""Train and evaluate every grid config that is not done yet. Resumable.

    python scripts/run_grid.py [--configs whydrift/train/configs/grid] [--runs runs] [--data data]
                               [--train-only | --eval-only] [--match PATTERN] [--shard i/n]

--shard i/n splits the grid across processes; measured gain on this laptop is <= 10% (DECISIONS §3).

- Train: skips a run whose train_log.csv already has the final step for every
  seed; continues a run cut off mid-way from its resume.eqx (bit-identical to an
  uninterrupted run); retrains from scratch only if there is no resume state.
- Evaluate each run as soon as it is trained: test split for every run; S2 runs also on test_ood; the M3s
  rk4 runs at dt 0.1 also rolled out with leapfrog (the single mismatch cell).
  Skips metrics files that exist.
- Then the B0 oracle sweep into runs/B0/metrics.csv if it is missing.
Failures are logged to runs/grid_failures.log and the loop continues.
"""

import argparse
import csv
import time
import traceback
from pathlib import Path

import whydrift  # noqa: F401  (float64)
from whydrift.eval.evaluate import evaluate
from whydrift.train.config import load_config
from whydrift.train.loop import can_resume, run_id, train


def finished(run_dir: Path, cfg: dict) -> bool:
    log = run_dir / "train_log.csv"
    if not log.exists():
        return False
    with log.open() as f:
        done = {int(r["seed"]) for r in csv.DictReader(f) if int(r["step"]) == cfg["updates"]}
    return done == set(cfg["seeds"])


def evaluations(cfg: dict) -> list[tuple[str, str | None]]:
    ev = [("test", None)]
    if cfg["system"] == "s2":
        ev.append(("test_ood", None))
    if cfg["model"] == "M3s" and cfg["integrator"] == "rk4" and abs(cfg["dt"] - 0.1) < 1e-12:
        ev.append(("test", "leapfrog"))
    return ev


def log_failure(runs: Path, what: str) -> None:
    with (runs / "grid_failures.log").open("a") as f:
        f.write(f"==== {time.strftime('%Y-%m-%d %H:%M:%S')} {what}\n{traceback.format_exc()}\n")
    print(f"FAILED {what} (see grid_failures.log)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--configs", default="whydrift/train/configs/grid")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--match", default="", help="only configs whose file name contains this")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes configs i, i+n, i+2n, ...")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in Path(args.configs).glob("*.yaml") if args.match in p.name)
    i_sh, n_sh = (int(v) for v in args.shard.split("/"))
    paths = paths[i_sh::n_sh]
    cfgs = [(p, load_config(p, complete=True)) for p in paths]
    print(f"{len(cfgs)} configs", flush=True)

    for i, (p, cfg) in enumerate(cfgs):
        rd = runs / run_id(cfg)
        tag = f"[{i + 1}/{len(cfgs)}] {p.name}"
        if not args.eval_only and not finished(rd, cfg):
            t0 = time.time()
            how = "resume" if can_resume(rd) else "train"
            print(f"{time.strftime('%H:%M:%S')} {tag}: {how}", flush=True)
            try:
                train(cfg, runs, args.data, overwrite=True, resume=True, verbose=False)
                print(f"{time.strftime('%H:%M:%S')}     trained in {time.time() - t0:.0f}s", flush=True)
            except Exception:
                log_failure(runs, f"train {p.name}")
                continue
        if args.train_only or not finished(rd, cfg):
            continue
        for split, integ in evaluations(cfg):
            out = rd / f"metrics_{split}{'_' + integ if integ else ''}.csv"
            if out.exists():
                continue
            t0 = time.time()
            try:
                evaluate(rd, split, integ, args.data)
                print(f"{time.strftime('%H:%M:%S')}     eval {split} {integ or ''} in {time.time() - t0:.0f}s",
                      flush=True)
            except Exception:
                log_failure(runs, f"eval {p.name} {split} {integ}")

    if not args.train_only:
        if not (runs / "B0" / "metrics.csv").exists() and not args.match and i_sh == 0:
            from whydrift.eval import oracle
            import sys
            sys.argv = ["oracle", "--data", args.data, "--out", str(runs / "B0")]
            try:
                oracle.main()
            except Exception:
                log_failure(runs, "oracle")


if __name__ == "__main__":
    main()
