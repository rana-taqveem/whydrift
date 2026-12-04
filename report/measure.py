"""Numbers and curves for the mid-report. Standard library only (no numpy/JAX).

An independent check: reads data/*.npz directly and re-implements the three
integrator updates, so it does not import whydrift. Run from the repo root:
    python3 report/measure.py
Writes report/measured.json.
"""
import array, ast, json, math, struct, zipfile
from statistics import median

DATA, TOL = "data", 1e-8


def npy(split, key):
    with zipfile.ZipFile(f"{DATA}/{split}.npz") as z:
        raw = z.read(key + ".npy")
    assert raw[:6] == b"\x93NUMPY"
    n, off = (struct.unpack("<H", raw[8:10])[0], 10) if raw[6] == 1 else (struct.unpack("<I", raw[8:12])[0], 12)
    h = ast.literal_eval(raw[off:off + n].decode())
    assert h["descr"] == "<f8" and not h["fortran_order"], h
    a = array.array("d"); a.frombytes(raw[off + n:])
    return h["shape"], a


ENERGY = {"s1": lambda q, p: .5 * p * p + .5 * q * q, "s2": lambda q, p: .5 * p * p + 1 - math.cos(q)}
ACC = {"s1": lambda q: -q, "s2": lambda q: -math.sin(q)}


def audit(sys_, split):
    (N, T, d), x = npy(f"{sys_}_{split}", "states")
    _, t = npy(f"{sys_}_{split}", "t")
    E = ENERGY[sys_]; worst = exact = 0.; e0s = []
    for i in range(N):
        b = i * T * 2; q0, p0 = x[b], x[b + 1]; e0 = E(q0, p0); e0s.append(e0)
        for k in range(T):
            q, p = x[b + 2 * k], x[b + 2 * k + 1]
            worst = max(worst, abs(E(q, p) - e0) / e0)
            if sys_ == "s1":
                c, s = math.cos(t[k]), math.sin(t[k])
                exact = max(exact, abs(q - q0 * c - p0 * s), abs(p + q0 * s - p0 * c))
    x0 = {(x[i * T * 2], x[i * T * 2 + 1]) for i in range(N)}
    return dict(n=N, samples=T, t_end=t[-1], worst_rel_dE=worst, e_min=min(e0s), e_max=max(e0s),
                e_median=median(e0s), **({"exact_err": exact} if sys_ == "s1" else {})), x0


def euler(a, q, p, h): return q + h * p, p + h * a(q)
def leapfrog(a, q, p, h):
    ph = p + .5 * h * a(q); q = q + h * ph
    return q, ph + .5 * h * a(q)
def rk4(a, q, p, h):
    k1q, k1p = p, a(q)
    k2q, k2p = p + .5 * h * k1p, a(q + .5 * h * k1q)
    k3q, k3p = p + .5 * h * k2p, a(q + .5 * h * k2q)
    k4q, k4p = p + h * k3p, a(q + h * k3q)
    return q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q), p + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
METHODS = dict(euler=euler, rk4=rk4, leapfrog=leapfrog)


def oracle(sys_, x0, m, h, steps, eps):
    """median/max over ICs of drift at each step; blowups = non-finite rollouts."""
    f, a, E = METHODS[m], ACC[sys_], ENERGY[sys_]; curves = []
    for q, p in x0:
        e0 = E(q, p); c = [0.]
        for _ in range(steps):
            q, p = f(a, q, p, h)
            c.append(abs(E(q, p) - e0) / max(e0, eps))
        curves.append(c)
    return dict(median_final=median(c[-1] for c in curves), max_final=max(c[-1] for c in curves),
                max_ever=max(max(c) for c in curves),
                second_over_first_half=median(max(c[steps // 2:]) / max(c[:steps // 2]) for c in curves),
                median_max=median(max(c) for c in curves),
                nonfinite=sum(not math.isfinite(c[-1]) for c in curves)), [median(z) for z in zip(*curves)]


def main():
    out = dict(audit={}, order={}, oracle={}, curves={}, long_leapfrog={})
    for s in ("s1", "s2"):
        seen = []
        for sp in ("train", "val", "test") + (("test_ood",) if s == "s2" else ()):
            out["audit"][f"{s}_{sp}"], x0 = audit(s, sp); seen.append(x0)
        out["audit"][f"{s}_shared_x0"] = sum(map(len, seen)) - len(set().union(*seen))
    for m, f in METHODS.items():
        def err(h):
            q, p = 1., 0.
            for _ in range(round(1 / h)): q, p = f(ACC["s1"], q, p, h)
            return max(abs(q - math.cos(1)), abs(p + math.sin(1)))
        q, p = f(ACC["s1"], 1., 0., .1)
        out["order"][m] = dict(global_ratio=err(.1) / err(.05), q_after_one=q, q_err=abs(q - math.cos(.1)),
                               state_err=max(abs(q - math.cos(.1)), abs(p + math.sin(.1))))
    for s in ("s1", "s2"):
        shape, flat = npy(f"{s}_test", "x0"); x0 = list(zip(flat[0::2], flat[1::2]))
        eps = .01 * out["audit"][f"{s}_train"]["e_median"]
        for m in METHODS:
            for h in (.05, .1, .15, .2, .25, .3, .35, .4):
                r, c = oracle(s, x0, m, h, 1000, eps)
                out["oracle"][f"{s}|{m}|{h}"] = r
                if h in (.1, .4): out["curves"][f"{s}|{m}|{h}"] = c[::5]
        r, _ = oracle(s, x0[:10], "leapfrog", .1, 10000, eps)
        out["long_leapfrog"][s] = r
    json.dump(out, open("report/measured.json", "w"), indent=0)
    for k in ("audit", "order", "oracle", "long_leapfrog"):
        print("==", k)
        for a, b in out[k].items(): print(a, {i: (float(f"{j:.4g}") if isinstance(j, float) else j) for i, j in b.items()} if isinstance(b, dict) else b)


main()
