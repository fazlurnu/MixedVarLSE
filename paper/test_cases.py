"""The analytical test-cases: every (problem, method, seed) as the CNS campaign runs (no early stopping), with
F1 and max straddle per round. Writes data/test_cases.json; hours on a laptop.

    python test_cases.py
"""

import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from mvlse import run_lse, score_level_set
from mvlse.benchmark import test_grid
from mvlse.problems import get_problem

import config

T = config.TEST_CASES


def one_run(name, method, seed):
    prob = get_problem(name)
    grid = test_grid(prob)
    truth = prob.truth(grid)
    res = run_lse(prob.space, prob, threshold=prob.threshold, method=method, seed=seed,
                  max_evaluations=T["problems"][name], n_init_per_category=T["n_init_per_category"],
                  flip_tolerance=config.LSE["flip_tolerance"], stop_when_confident=False,
                  monitor=grid, keep_snapshots=True, verbose=False)
    curves = {"n": [r.n_evaluations for r in res.rounds], "max_straddle": [r.max_straddle for r in res.rounds],
              "f1": [score_level_set(mu, truth, prob.threshold).f1 for mu, _ in res.snapshots]}
    return name, method, seed, curves, np.asarray(res.w).tolist(), np.asarray(res.y).tolist()


if __name__ == "__main__":
    jobs = [(p, m, s) for p in T["problems"] for m in T["methods"] for s in T["seeds"]]
    out = {"runs": {p: {m: {} for m in T["methods"]} for p in T["problems"]},
           "samples": {p: {} for p in T["problems"]}}
    for name, method, seed, curves, w, y in Parallel(n_jobs=config.N_JOBS)(delayed(one_run)(*j) for j in jobs):
        out["runs"][name][method][str(seed)] = {k: [float(v) for v in c] for k, c in curves.items()}
        if seed == 1:                                  # the samples behind the boundary figures
            out["samples"][name][method] = {"w": w, "y": y}
    (Path(__file__).parent / "data/test_cases.json").write_text(json.dumps(out))
