"""The paper's experiment parameters, in one place. Every script reads them from here.

Units: SI throughout (m, m/s, s, deg). Knots appear only to name the speed class.
"""

import os
from dataclasses import replace

# One BLAS/OpenMP thread per process: the campaign's parallelism is its N_JOBS workers. Set
# before numpy loads; the workers inherit it. VECLIB is macOS, OPENBLAS/MKL are Linux numpy.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

from mvlse import Continuous, DesignSpace, Ordinal

KT = 0.514444  # kt -> m/s

# ----------------------------------------------------------------- the CDR system
RESOLVER = "MVP"
RECOVERY = "ProbabilisticFTR"
RESOLUTION_MARGIN = 1.05   # MVP aims at margin x RPZ (CDaRR's asas_marh)

# ------------------------------------------------------------ fixed parameters
FIXED = {
    "rpz": 150.0,           # protected-zone radius [m]
    "dcpa": 0.0,            # projected miss distance [m]: worst geometry every encounter
    "aim": "flown",         # dcpa holds for the flown track, not the straight-line projection
    "tlos": 400.0,          # spawn time to LoS [s]: head-on pairs start beyond the 15 km range
    "t_lookahead": 300.0,   # [s]
    "t_max": 900.0,         # episode cap [s]
    "resolution_margin": RESOLUTION_MARGIN,
}

# ---------------------------------------------------------------- Monte Carlo
N_ENCOUNTERS = 100_000     # per sample
TAU = -3.0                 # log10 of the P(LoS) = 1e-3 threshold
SEED = 7
# Worker processes per sample; set per machine with TRC_N_JOBS. Results do not depend on it.
N_JOBS = int(os.environ.get("TRC_N_JOBS", "6"))

# --------------------------------------------------------------- the estimator
LSE = {
    "method": "hs_dim",
    "correlation": "squar_exp",
    "batch_size": 1,
    "seed": SEED,
    # Fixed budget, no early stopping: every run uses all its samples.
    "flip_tolerance": -1.0,
    "stop_when_confident": False,
    "keep_snapshots": False,
    "verbose": True,
}

# ------------------------------------------------------------- aircraft classes
SPEED_CLASSES = {"20kt": 20 * KT, "40kt": 40 * KT, "60kt": 60 * KT}   # [m/s]

# CDaRR's turn limits, for every class.
MAX_TURN_RATE = 15.0    # [deg/s]
MAX_TURN_ACCEL = 10.0   # [deg/s^2]


def airframe(speed: float):
    """The class airframe (multirotor at 20 kt, fixed-wing above), with CDaRR's turn limits."""
    from blueskycdarr.aircraft import FIXEDWING, MULTIROTOR   # the simulator, only when simulating

    base = MULTIROTOR if speed < 15.0 else FIXEDWING
    return replace(base, max_turn_rate=MAX_TURN_RATE, max_turn_accel=MAX_TURN_ACCEL)


# ----------------------------------------------------------------- the design space
SPACE = DesignSpace({
    "p_reception": Continuous(0.10, 1.00),                    # reception probability [-]
    "max_range_m": Continuous(300.0, 15000.0, log=True),     # surveillance range [m]
    "pos_ci95":    Ordinal([3.0, 10.0, 30.0, 92.6]),          # ADS-L position accuracy, 95% [m]
    "vel_ci95":    Ordinal([1.0, 3.0, 10.0]),                 # ADS-L velocity accuracy, 95% [m/s]
    "dpsi":        Continuous(2.0, 180.0, log=True),          # relative heading [deg]
    "speed":       Ordinal(list(SPEED_CLASSES.values())),     # speed class [m/s]
})

CAMPAIGN = {
    "max_evaluations": 500,
    "n_init_per_category": 1,           # 36 categories -> 36 initial samples
    "n_candidates_per_category": 4096,
    "with_se": True,                    # the Monte Carlo standard error as GP noise
}

# ---------------------------------------------------------- analytical test-cases
TEST_CASES = {
    "problems": {"goldstein36_graded": 250, "himmelblau36_graded": 500},   # name: samples
    "methods": ["category_wise", "dc", "gower", "hs_dim"],
    "seeds": list(range(1, 11)),        # 10 repetitions, as Pelamatti et al. (2020)
    "n_init_per_category": 1,
}
