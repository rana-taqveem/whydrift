"""T9: the grid generator matches DECISIONS section 6, and the runner is resumable."""

import importlib.util
import sys
from pathlib import Path

import yaml

from whydrift.physics.generate import generate
from whydrift.train.config import load_config
from whydrift.train.loop import run_id, train

SCRIPTS = Path(__file__).parent.parent / "scripts"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_grid_has_73_valid_unique_configs(tmp_path, monkeypatch):
    mg = _script("make_grid")
    monkeypatch.setattr(sys, "argv", ["make_grid", "--out", str(tmp_path)])
    mg.main()
    files = sorted(tmp_path.glob("*.yaml"))
    assert len(files) == 73
    cfgs = [load_config(f, complete=True) for f in files]
    assert len({run_id(c) for c in cfgs}) == 73
    assert all(c["updates"] == 20_000 and c["ckpt_every"] == 1_000 and c["seeds"] == list(range(10)) for c in cfgs)
    assert sum(c["K"] == 20 for c in cfgs) == 6 and sum(c["model"] == "G3" for c in cfgs) == 4


def test_runner_trains_evaluates_and_resumes(tmp_path, monkeypatch):
    data, conf, runs = tmp_path / "data", tmp_path / "conf", tmp_path / "runs"
    generate("s2", data, small=True)
    conf.mkdir()
    base = dict(system="s2", model="M3s", width=8, target_params=None, activation="tanh", integrator="rk4",
                rollout_integrator="rk4", dt=0.1, K=1, noise_sigma=0.0,
                optimizer=dict(name="adam", lr=1e-2, batch_size=32), updates=40, ckpt_every=20,
                seeds=[0, 1], precision="float64")
    (conf / "00.yaml").write_text(yaml.safe_dump(base))
    b1 = dict(base, model="B1", integrator="none", rollout_integrator="none")
    (conf / "01.yaml").write_text(yaml.safe_dump(b1))
    # B1 was interrupted after its first checkpoint
    train(load_config(conf / "01.yaml", complete=True), runs, data, verbose=False, max_chunks=1)

    rg = _script("run_grid")
    argv = ["run_grid", "--configs", str(conf), "--runs", str(runs), "--data", str(data), "--match", ".yaml"]
    monkeypatch.setattr(sys, "argv", argv)
    rg.main()
    m3s = runs / run_id(load_config(conf / "00.yaml", complete=True))
    b1d = runs / run_id(load_config(conf / "01.yaml", complete=True))
    # M3s rk4 at dt 0.1 on S2: test, test_ood and the leapfrog mismatch cell
    assert {p.name for p in m3s.glob("metrics_*.csv")} == {"metrics_test.csv", "metrics_test_ood.csv",
                                                           "metrics_test_leapfrog.csv"}
    assert {p.name for p in b1d.glob("metrics_*.csv")} == {"metrics_test.csv", "metrics_test_ood.csv"}
    assert not (b1d / "resume.eqx").exists()
    assert not (runs / "grid_failures.log").exists()

    stamp = {p: p.stat().st_mtime_ns for p in runs.rglob("*") if p.is_file()}
    rg.main()  # nothing left to do
    assert {p: p.stat().st_mtime_ns for p in runs.rglob("*") if p.is_file()} == stamp
