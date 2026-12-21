"""Recompute every model-derived file in data/ from the samples: the CNS surrogate's hyperparameters
(gp_params.json), the worst-case fields of Figs. 7-8 (cns_fields.npz), the requirement map and the slices of
Figs. 10-11 (requirement95_map.npz, requirement95_profiles.csv), and the test-case fields of Figs. 3, A2-A4
(test_fields.npz). About an hour on a laptop; figures.ipynb only reads the results.

    python refit.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mvlse import fit_surrogate
from mvlse.problems import get_problem

import config

DATA = Path(__file__).parent / "data"
Z95 = 1.645                                                   # one-sided 95%
CLASSES = [(pos, vel, kt) for pos in (3.0, 10.0, 30.0) for vel in (1.0, 3.0) for kt in (20, 40, 60)]
HEADINGS = np.unique(np.r_[2.0, np.arange(5.0, 180.01, 2.5), np.geomspace(2.0, 30.0, 30)])


def samples():
    """The campaign's samples, and the Monte Carlo standard error of each log10 P(LoS)."""
    rows = [json.loads(line) for line in (DATA / "cns_samples.jsonl").read_text().splitlines() if line.strip()]
    y = np.array([r["y"] for r in rows])
    p = 10.0 ** y
    return rows, y, np.sqrt(p * (1 - p) / config.N_ENCOUNTERS) / (p * np.log(10.0))


def fit_cns(params=None):
    """The CNS surrogate. With ``params`` (data/gp_params.json) one local search from them (seconds);
    without, the full multi-start maximum-likelihood fit of the paper (minutes)."""
    rows, y, se = samples()
    w = config.SPACE.encode([r["point"] for r in rows])
    if params is None:
        return fit_surrogate(config.LSE["method"], config.SPACE, w, y, se, correlation=config.LSE["correlation"],
                             rng=np.random.default_rng(7), n_starts=12)
    return fit_surrogate(config.LSE["method"], config.SPACE, w, y, se, correlation=config.LSE["correlation"],
                         n_starts=0, warm_start=np.asarray(params))


def predict(model, p, r_km, dpsi, pos, vel, kt):
    """mu and s at every combination of the arguments' values, shaped by their broadcast."""
    a = np.broadcast_arrays(*map(np.asarray, (p, r_km, dpsi, pos, vel, kt)))
    pts = [{"p_reception": x[0], "max_range_m": x[1] * 1e3, "dpsi": x[2], "pos_ci95": x[3], "vel_ci95": x[4],
            "speed": x[5] * config.KT} for x in zip(*(v.ravel() for v in a))]
    mu, s = model.predict(config.SPACE.encode(pts))
    return np.ravel(mu).reshape(a[0].shape), np.ravel(s).reshape(a[0].shape)


def worst(model, p, r_km, headings):
    """Over every class and heading at each (p, r): max mu, s where mu is max, max U = mu + 1.645 s, and the
    (pos, vel, kt, heading) where U is max."""
    sc = [(pos, vel, kt, h) for pos, vel, kt in CLASSES for h in headings]
    p, r_km = np.ravel(p), np.ravel(r_km)
    MU, S, U, at = np.full(p.shape, -np.inf), np.zeros(p.shape), np.full(p.shape, -np.inf), np.zeros(p.shape, int)
    for k, (pos, vel, kt, h) in enumerate(sc):               # one scenario at a time: the grid fits in memory
        mu, s = predict(model, p, r_km, h, pos, vel, kt)
        up, u = mu > MU, mu + Z95 * s
        MU, S = np.where(up, mu, MU), np.where(up, s, S)
        uu = u > U
        U, at = np.where(uu, u, U), np.where(uu, k, at)
    return MU, S, U, [sc[k] for k in at]


def cns_files(model):
    # Figs. 7-8: the worst case on the (reception, range) grid.
    P = np.linspace(0.10, 1.0, 61)
    R = np.unique(np.r_[np.linspace(0.3, 15.0, 61), np.geomspace(0.3, 3.0, 25)])
    PP, RR = np.meshgrid(P, R, indexing="ij")
    mu, s, _, _ = worst(model, PP, RR, HEADINGS)
    np.savez(DATA / "cns_fields.npz", P=P, R=R, MU=mu.reshape(PP.shape), S=s.reshape(PP.shape))
    # Fig. 10: the requirement map, 36 headings with the shallow end dense.
    P, R = np.linspace(0.6, 1.0, 81), np.geomspace(0.5, 15.0, 81)
    H = np.unique(np.r_[np.geomspace(2.0, 30.0, 20), np.linspace(30.0, 180.0, 16)])
    PP, RR = np.meshgrid(P, R, indexing="ij")
    mu, _, u, _ = worst(model, PP, RR, H)
    np.savez(DATA / "requirement95_map.npz", P=P, R=R, U=u.reshape(PP.shape), MU=mu.reshape(PP.shape))
    # Fig. 11: the two slices through the requirement (reception 0.8, range 1.25 km).
    rows = []
    for along, x in (("reception", np.linspace(0.6, 1.0, 81)), ("range", np.geomspace(0.5, 15.0, 81))):
        p, r = (x, np.full_like(x, 1.25)) if along == "reception" else (np.full_like(x, 0.8), x)
        mu, _, u, at = worst(model, p, r, HEADINGS)
        rows += [{"along": along, "x": xi, "max_mu": m, "U": ui, "pos": a[0], "vel": a[1], "kt": a[2], "heading": a[3]}
                 for xi, m, ui, a in zip(x, mu, u, at)]
    pd.DataFrame(rows).to_csv(DATA / "requirement95_profiles.csv", index=False)


def test_fields():
    """Figs. 3 and A2: one category (1, 1, 0) as the samples arrive; Figs. A3-A4: the final fit in four categories.
    Every fit from the seed-1 samples of data/test_cases.json, rng seed 0."""
    samples = json.loads((DATA / "test_cases.json").read_text())["samples"]
    snaps = {"himmelblau36_graded": [50, 100, 250, 350, 500], "goldstein36_graded": [50, 75, 100, 150, 250]}
    out = {}
    for name, ns in snaps.items():
        sp = get_problem(name).space
        g1, g2 = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 120))
        plane = np.column_stack([g1.ravel(), g2.ravel(), np.full(g1.size, 0.5)] + [np.full(g1.size, c) for c in (1, 1, 0)])
        h1, h2 = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
        for m, d in samples[name].items():
            w, y = np.asarray(d["w"]), np.asarray(d["y"])
            fit = lambda n: fit_surrogate(m, sp, w[:n], y[:n], rng=np.random.default_rng(0))
            for n in ns:
                out[f"{name}|{m}|mu{n}"], out[f"{name}|{m}|sd{n}"] = fit(n).predict(plane)
            model = fit(ns[-1])
            for c in [(0, 0, 0), (1, 1, 0), (2, 2, 1), (3, 1, 2)]:
                four = np.column_stack([h1.ravel(), h2.ravel(), np.full(h1.size, 0.5)] + [np.full(h1.size, k) for k in c])
                out[f"{name}|{m}|final{c}"] = model.predict(four)[0].reshape(100, 100)
    np.savez_compressed(DATA / "test_fields.npz", **out)


if __name__ == "__main__":
    model = fit_cns()
    (DATA / "gp_params.json").write_text(json.dumps({"params": model.gp.params.tolist(),
                                                     "log_likelihood": model.gp.log_likelihood}, indent=1))
    cns_files(model)
    test_fields()
