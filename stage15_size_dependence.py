"""Stage 15: dependence on the problem size.

(a) `systems`: for every test system of stages 2, 10 and 11, the dimension, the condition number, the smallest gap and the
    number of eigencomponents that carry more than 1e-3 of the input |b> and of the solution |x> (classical, exact).
(b) `point`: the ridge readout of stage 11 with reservoirs of N = 16, 32, 64, 128 nodes (the same series, protocol and
    regularisation, kappa <= 100; reservoir seed 2 is the one of stage 11, seeds 3 and 4 are new draws), learned by the
    sequential estimator without dephasing within a time budget of `mult` units; a unit is the stored median time of 10^4
    projective shots of the 16-node system of that series (T_unit of stage 11), the same absolute time at every N.
    Every run stores the infidelity, the difference from the exact ridge forecast and the forecast error.
Nothing of stages 2-14 is modified.  Run from the repository root:
    python stage15_size_dependence.py                              # self-check
    python stage15_size_dependence.py systems                      # results/stage15_systems.json
    python stage15_size_dependence.py point lorenz 64 3 coarse 1   # series, nodes, reservoir seed, resolution (coarse|fine), budget
    python stage15_size_dependence.py merge, table, manifest       # sh run_stage15_all.sh runs all of it
"""
import os, sys, glob, json, importlib.util, numpy as np
S11 = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location("s11", "stage11_time_series.py")); spec.loader.exec_module(S11)
S10, S9 = S11.S10, S11.S9
NODES, SEEDS, REPS = (16, 32, 64, 128), (2, 3, 4), 10
GRID = {"coarse": ((0.3, 1, 3, 10), SEEDS, REPS), "fine": ((10,), SEEDS, 5)}       # budgets, reservoir seeds and runs per resolution


def system(case, n, seed):
    """The ridge system of stage 11 for a reservoir of n nodes drawn with `seed` (n = 16, seed = 2: the system of stage 11)."""
    u, y, last = S11.SERIES[case](S11.WASH + S11.NTR + S11.NTE); rng = np.random.default_rng(seed)
    W = rng.normal(size=(n, n)); W *= S11.RHO / np.abs(np.linalg.eigvals(W)).max(); w_in = rng.uniform(-S11.S_IN, S11.S_IN, n); bias = rng.uniform(-0.5, 0.5, n)
    X = np.zeros((len(u), n)); x = np.zeros(n); u0 = u - u[:S11.WASH + S11.NTR].mean()
    for t in range(len(u)): x = np.tanh(W @ x + w_in * u0[t] + bias); X[t] = x
    return S11.ridge(X, y, last)


def spectrum(a, b):
    """Dimension, condition number, smallest gap, and the numbers of components above 1e-3 of |b> and of |x>."""
    lam, U = np.linalg.eigh(a); w = np.abs(U.conj().T @ b)**2; x = w / lam**2; x /= x.sum()
    return {"N": len(lam), "kappa": float(lam.max() / lam.min()), "min_gap": float(np.diff(lam).min()), "in_b": int((w > 1e-3).sum()), "in_x": int((x > 1e-3).sum()),
            "for_99_percent_of_x": int((np.sort(x)[::-1].cumsum() < 0.99).sum() + 1)}


def run_systems():
    out = {name: spectrum(a, b) for name, (a, b) in S9.S2.problems().items()}
    G = importlib.util.module_from_spec(s := importlib.util.spec_from_file_location("s10g", "stage10_power_grid.py")); s.loader.exec_module(G)   # stage 11 replaced `problem` in its copy
    for c in G.CASES: a, b, v, sc = G.problem(c); out[c] = spectrum(a, b)
    for c in S11.SERIES: p = S11.system(c); out[c] = spectrum(p["a"], p["b"] + 0j)
    for k, v in out.items(): print(k, {q: (float(f"{x:.3g}") if isinstance(x, float) else x) for q, x in v.items()}, flush=True)
    json.dump(out, open("results/stage15_systems.json", "w"), indent=1)


def point(case, n, seed, res, mult, reps=None):
    p = system(case, n, seed); a, b = p["a"], p["b"] + 0j; lams, U = np.linalg.eigh(a); w = np.abs(U.conj().T @ b)**2; C0 = float(np.sum(w / lams)); beta = U.T @ p["b"]
    W_of = lambda mu: p["scale"] * U @ (beta / (m_ := np.asarray(mu, float))[np.argmin(np.abs(m_[None, :] - lams[:, None]), axis=1)]); ref = W_of(lams); var = np.var(p["yt"])
    err = lambda mu, wh: (1 - S9.S2.fidelity(a, b, mu), abs(np.sum(wh / mu) - C0) / C0)
    S9.set_noise(np.inf); budget = mult * json.load(open(f"results/stage11_scale.{case}.x10.json"))["T_unit"]
    sid = S9.sig_id_for(lams, np.inf, S9.FLOOR6) if res == "coarse" else S9.sig_id_for(lams, 2000.0)
    r = S10._seq(lams, w, np.inf, budget, sid, err, reps or GRID[res][2]); assert max(r["T"]) <= budget * (1 + 1e-9)
    r["dev"] = [float(np.mean((p["Zt"] @ (W_of(mu) - ref))**2) / var) for mu in r["mu"]]; r["NMSE"] = [float(np.mean((p["Zt"] @ W_of(mu) + p["ym"] - p["yt"])**2) / var) for mu in r["mu"]]
    return {"series": case, "N": n, "seed": seed, "resolution": res, "sig_id": sid, "mult": mult, "budget": budget, "ridge NMSE": float(np.mean((p["Zt"] @ ref + p["ym"] - p["yt"])**2) / var),
            "reproduced": int(np.sum(np.array(r["dev"]) < 1e-3))} | spectrum(a, b) | S10._med(r)


def merge():
    files = sorted(glob.glob("results/stage15_part.*.json")); pts = [json.load(open(f)) for f in files]
    want = {(c, n, s, res, m) for res, (mults, seeds, _) in GRID.items() for c in S11.SERIES for n in NODES for s in seeds for m in mults}
    got = {(p["series"], p["N"], p["seed"], p["resolution"], p["mult"]) for p in pts}; assert got == want, sorted(want ^ got)
    assert all(len(p["runs"]["dev"]) == GRID[p["resolution"]][2] for p in pts)
    pts.sort(key=lambda p: (p["series"], p["resolution"], p["N"], p["seed"], p["mult"])); json.dump(pts, open("results/stage15_size.json", "w"), indent=1)
    for f in files: os.remove(f)
    print("stage 15:", len(pts), "points")


def table():
    d = json.load(open("results/stage15_size.json")); g = lambda x: f"{x:.2g}"
    print("| series | resolution | N | reservoir seed | components above 1e-3 of the solution | budget | 1-F | difference from the ridge forecast | forecast NMSE (ridge) | runs reproducing the forecast |\n|---|---|---|---|---|---|---|---|---|---|")
    for p in d: print(f"| {p['series']} | {p['resolution']} | {p['N']} | {p['seed']} | {p['in_x']} | {p['mult']:g} | {g(p['1-F'])} | {g(p['dev'])} | {g(p['NMSE'])} ({g(p['ridge NMSE'])}) | {p['reproduced']} of {len(p['runs']['dev'])} |")


def run_manifest():
    """SHA-256 of this script, of the stage scripts it runs and of its two result files, with modification times."""
    import hashlib, time
    ent = lambda p: {"sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "mtime": os.path.getmtime(p)}
    json.dump({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "code": {p: ent(p) for p in ("stage15_size_dependence.py", "stage11_time_series.py", "stage10_power_grid.py", "stage9_sequential_qpe.py")},
               "results": {p: ent(p) for p in ("results/stage15_size.json", "results/stage15_systems.json")}}, open("results/stage15_manifest.json", "w"), indent=1); print("stage-15 manifest written")


def demo():                                       # self-check: the 16-node system with seed 2 is that of stage 11; an exact spectrum has D = 0; a short run keeps its budget
    for c in S11.SERIES: p, q = system(c, 16, 2), S11.system(c); assert np.array_equal(p["a"], q["a"]) and np.array_equal(p["b"], q["b"])
    s = spectrum(q["a"], q["b"] + 0j); assert s["N"] == 16 and 90 < s["kappa"] <= 100 + 1e-9 and s["in_b"] <= s["in_x"]
    r = point("lorenz", 32, 3, "coarse", 0.02, reps=2); assert max(r["runs"]["T"]) <= r["budget"] and len(r["runs"]["dev"]) == 2 and r["N"] == 32 and 0 < r["ridge NMSE"] < 1
    print("stage 15 self-check passed")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: demo()
    elif a[0] == "systems": run_systems()
    elif a[0] == "point":
        p = point(a[1], int(a[2]), int(a[3]), a[4], float(a[5])); print({k: (float(f"{x:.3g}") if isinstance(x, float) else x) for k, x in p.items() if k != "runs"}, flush=True)
        json.dump(p, open(f"results/stage15_part.{a[1]}.{a[2]}.{a[3]}.{a[4]}.x{float(a[5]):g}.json", "w"))
    elif a[0] == "merge": merge()
    elif a[0] == "table": table()
    elif a[0] == "manifest": run_manifest()
