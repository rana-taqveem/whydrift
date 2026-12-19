"""Trainer (T3). Owner: Saad's lane.

One config + its seed list fully defines a run. All seeds train together in one
vectorised call (filter_vmap); each seed draws its own minibatches and noise
from its own key, so a seed's result does not depend on which other seeds ran.

    python -m whydrift.train.loop --config whydrift/train/configs/x.yaml [--data data --out runs]

Writes runs/{run_id}/:
    config.yaml        validated config (complete=True)
    stats.json         training-split statistics (also used by evaluation)
    versions.json      package versions
    train_log.csv      step, seed, train_loss, val_loss, b_val, b_val_abs, seconds
    ckpt_{step:06d}.eqx all seeds' parameters, stacked on a leading seed axis

val_loss is the ONE-step standardised MSE on validation windows (comparable
across K). b_val is the relative energy bias on validation states under the
rollout integrator: the only bias used for checkpoint selection (DECISIONS.md).
"""

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

import whydrift  # noqa: F401  (float64)
from whydrift.common import prng_key
from whydrift.eval.bias import energy_bias_jax
from whydrift.integrators import make_stepper
from whydrift.models import build_model
from whydrift.physics.generate import load_split, system_for
from whydrift.train.config import load_config, validate
from whydrift.train.data import load_stats, make_windows, sample_windows, save_stats, train_stats
from whydrift.train.losses import kstep_loss, one_step_mse

N_VAL_WINDOWS = 4096
N_VAL_BIAS_STATES = 10_000
VAL_SUBSAMPLE_SEED = 0
MODEL_KEYS = ("width", "target_params", "activation", "precision")
LOG_FIELDS = ("step", "seed", "train_loss", "val_loss", "b_val", "b_val_abs", "seconds")


def run_id(cfg: dict) -> str:
    h = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    return (f"{cfg['system']}_{cfg['model']}_K{cfg['K']}_n{cfg['noise_sigma']:g}_"
            f"{cfg['integrator']}-{cfg['rollout_integrator']}_dt{cfg['dt']:g}_{h}")


def _seed_keys(seeds):
    """(init_keys, run_keys), each [S, 2]; derived from each seed alone."""
    keys = jnp.stack([prng_key(s) for s in seeds])
    split = jax.vmap(jax.random.split)(keys)
    return split[:, 0], split[:, 1]


def init_params(model, system, cfg, seeds):
    init_keys, _ = _seed_keys(seeds)
    model_cfg = {k: cfg[k] for k in MODEL_KEYS}
    return eqx.filter_vmap(lambda k: model.init(k, system, model_cfg))(init_keys)


def _versions():
    import scipy
    return dict(python=platform.python_version(), jax=jax.__version__, equinox=eqx.__version__,
                optax=optax.__version__, numpy=np.__version__, scipy=scipy.__version__)


def train(cfg: dict, out_dir="runs", data_dir="data", overwrite=False, verbose=True) -> Path:
    cfg = validate(dict(cfg), complete=True)
    system = system_for(cfg["system"])
    dt, K = cfg["dt"], cfg["K"]
    sigma = float(cfg["noise_sigma"])
    method, rollout_method = cfg["integrator"], cfg["rollout_integrator"]
    lr, batch = cfg["optimizer"]["lr"], cfg["optimizer"]["batch_size"]
    updates, ckpt_every = cfg["updates"], cfg["ckpt_every"]
    if not (isinstance(updates, int) and isinstance(ckpt_every, int) and 1 <= ckpt_every <= updates):
        raise ValueError("need integers 1 <= ckpt_every <= updates")

    out = Path(out_dir) / run_id(cfg)
    if (out / "train_log.csv").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a training log; pass overwrite=True to retrain")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("ckpt_*.eqx"):
        old.unlink()

    # ---- data and statistics (train split only) ----
    train_states = load_split(cfg["system"], "train", data_dir, dt=dt)["states"]
    val_states = load_split(cfg["system"], "val", data_dir, dt=dt)["states"]
    stats = train_stats(system, train_states, dt)
    save_stats(out / "stats.json", stats)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    (out / "versions.json").write_text(json.dumps(_versions(), indent=2))

    model = build_model(cfg["model"], stats, dt)
    state_std = jnp.asarray(stats["state_std"])
    states = jnp.asarray(train_states)

    rng = np.random.default_rng(VAL_SUBSAMPLE_SEED)
    vx0, vtg = make_windows(val_states, 1)
    pick = rng.choice(len(vx0), min(N_VAL_WINDOWS, len(vx0)), replace=False)
    vx0, vx1 = jnp.asarray(vx0[pick]), jnp.asarray(vtg[pick, 0])
    vflat = val_states.reshape(-1, val_states.shape[-1])
    vbias = jnp.asarray(vflat[rng.choice(len(vflat), min(N_VAL_BIAS_STATES, len(vflat)), replace=False)])

    # ---- parameters and optimiser, one copy per seed ----
    seeds = cfg["seeds"]
    _, run_keys = _seed_keys(seeds)
    params = init_params(model, system, cfg, seeds)
    p_dyn, p_static = eqx.partition(params, eqx.is_array)
    opt = optax.adam(lr)
    opt_state = eqx.filter_vmap(lambda p: opt.init(eqx.filter(p, eqx.is_array)))(params)

    def update_one(pd, s, key):
        p = eqx.combine(pd, p_static)
        key, k_batch, k_noise = jax.random.split(key, 3)
        x0, targets = sample_windows(states, K, k_batch, batch)
        loss, grads = eqx.filter_value_and_grad(kstep_loss)(
            p, model, x0, targets, dt, method, sigma, state_std, k_noise)
        upd, s = opt.update(grads, s, eqx.filter(p, eqx.is_array))
        p = eqx.apply_updates(p, upd)
        return eqx.filter(p, eqx.is_array), s, key, loss

    @eqx.filter_jit
    def run_chunk(pd, s, keys, n):
        def body(carry, _):
            pd, s, keys = carry
            pd, s, keys, loss = jax.vmap(update_one)(pd, s, keys)
            return (pd, s, keys), loss

        (pd, s, keys), losses = jax.lax.scan(body, (pd, s, keys), None, length=n)
        return pd, s, keys, losses  # losses [n, S]

    @eqx.filter_jit
    def validate_all(pd):
        def one(pd1):
            p = eqx.combine(pd1, p_static)
            vl = one_step_mse(make_stepper(model, p, dt, method), vx0, vx1, state_std)
            b, b_rel = energy_bias_jax(system, make_stepper(model, p, dt, rollout_method), vbias)
            return vl, b_rel, b

        return jax.vmap(one)(pd)

    # ---- training ----
    log_path = out / "train_log.csv"
    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        step, t0 = 0, time.perf_counter()
        keys = run_keys
        while step < updates:
            n = min(ckpt_every, updates - step)
            p_dyn, opt_state, keys, losses = run_chunk(p_dyn, opt_state, keys, n)
            step += n
            val_loss, b_val, b_abs = (np.asarray(a) for a in validate_all(p_dyn))
            train_loss = np.asarray(jnp.mean(losses, axis=0))
            secs = time.perf_counter() - t0
            eqx.tree_serialise_leaves(out / f"ckpt_{step:06d}.eqx", eqx.combine(p_dyn, p_static))
            for i, seed in enumerate(seeds):
                writer.writerow(dict(step=step, seed=seed, train_loss=float(train_loss[i]),
                                     val_loss=float(val_loss[i]), b_val=float(b_val[i]),
                                     b_val_abs=float(b_abs[i]), seconds=round(secs, 3)))
            f.flush()
            if verbose:
                print(f"[{out.name}] step {step}/{updates}  train {np.median(train_loss):.3e}  "
                      f"val {np.median(val_loss):.3e}  |b_val| {np.median(np.abs(b_val)):.2e}  {secs:.1f}s",
                      flush=True)
    return out


def load_run(run_dir):
    """(cfg, stats, model, system) for a trained run directory."""
    run_dir = Path(run_dir)
    cfg = validate(yaml.safe_load((run_dir / "config.yaml").read_text()), complete=True)
    stats = load_stats(run_dir / "stats.json")
    return cfg, stats, build_model(cfg["model"], stats, cfg["dt"]), system_for(cfg["system"])


def checkpoint_steps(run_dir) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in Path(run_dir).glob("ckpt_*.eqx"))


def load_checkpoint(run_dir, step: int):
    """Stacked parameters [S, ...] of every seed at one checkpoint, plus the model."""
    cfg, stats, model, system = load_run(run_dir)
    like = init_params(model, system, cfg, cfg["seeds"])
    params = eqx.tree_deserialise_leaves(Path(run_dir) / f"ckpt_{step:06d}.eqx", like)
    return model, params


def seed_params(params, i: int):
    """Parameters of the i-th seed (by position in cfg['seeds']) from a stacked pytree."""
    return jax.tree_util.tree_map(lambda a: a[i] if eqx.is_array(a) else a, params)


def main():
    ap = argparse.ArgumentParser(description="Train one or more whydrift configs.")
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for path in args.config:
        cfg = load_config(path, complete=True)
        print(train(cfg, args.out, args.data, overwrite=args.overwrite))


if __name__ == "__main__":
    main()
