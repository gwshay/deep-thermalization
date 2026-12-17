"""Convergence to Haar moments at h = pi/9: Delta^(k) against depth and bath size, and against N_A.

    uv run python scripts/convergence.py [--quick]
"""

import numpy as np

from common import QUICK, dump
from dtherm import distance_vs_bath, distance_vs_depth

h = np.pi / 9

# N_A = 4, k = 1, ..., 4: against depth at N_B = 18 (state vector), and
# against N_B at t = N_A (dual channel).
NA, NB_depth, t_max, NB_max = (3, 8, 6, 30) if QUICK else (4, 18, 10, 100)
ks = [1, 2, 3, 4]
dump(
    {"params": dict(NA=NA, h=h, ks=ks, t_max=t_max, NB_depth=NB_depth, NB_max=NB_max),
     "distance_vs_depth": distance_vs_depth(NA, NB_depth, h, ks, t_max),
     "distance_vs_bath": {k: distance_vs_bath(NA, h, k, NB_max) for k in ks}},
    "convergence_NA4.npz",
)

# Delta^(2) against depth for N_A = 4, ..., 7 at N_B = 18.
NAs, NB, t_max = ([3, 4], 8, 6) if QUICK else ([4, 5, 6, 7], 18, 8)
dump(
    {"params": dict(h=h, k=2, t_max=t_max, NAs=NAs, NB=NB),
     "distance_vs_depth": {n: distance_vs_depth(n, NB, h, [2], t_max)[2] for n in NAs}},
    "subsystem_sizes.npz",
)
