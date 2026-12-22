"""EXPLORATORY (22 Dec 2026, after the verdicts; changes no frozen rule or verdict).
Retrain one grid config with the NumPy prototype's cosine LR decay (1e-3 -> 1e-5 over the run) instead of
the frozen constant 1e-3 (DECISIONS section 3), then evaluate it. Everything else is the frozen code and config.
Usage: python scripts/lr_sensitivity_train.py <grid yaml> <out dir> [cosine|constant]
Base cell used: whydrift/train/configs/grid/{00..11}_*.yaml. Metrics are kept in results/lr_sensitivity/runs/
(checkpoints not kept). "constant" reproduces the committed runs' metrics exactly (checked on s1 B1).
"""
import sys
import time

import optax
import yaml

import whydrift.train.loop as loop
from whydrift.eval.evaluate import evaluate

cfg_path, out_dir = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "cosine"
cfg = yaml.safe_load(open(cfg_path))

if mode == "cosine":
    _adam = optax.adam
    sched = optax.cosine_decay_schedule(cfg["optimizer"]["lr"], cfg["updates"], alpha=1e-2)
    loop.optax.adam = lambda lr: _adam(sched)

t0 = time.time()
run = loop.train(cfg, out_dir=out_dir, data_dir="data", overwrite=True, verbose=False)
print(f"trained {run.name} in {time.time() - t0:.0f}s", flush=True)
evaluate(run, split="test", data_dir="data")
if cfg["system"] == "s2":
    evaluate(run, split="test_ood", data_dir="data")
print(f"evaluated in {time.time() - t0:.0f}s", flush=True)
