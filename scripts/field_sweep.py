"""Delta^(k) against depth and bath size for nine longitudinal fields 0 <= h <= pi/4, at N_A = 3.

    uv run python scripts/field_sweep.py [--quick]
"""

import numpy as np

from common import QUICK, dump
from dtherm import distance_vs_bath, distance_vs_depth

NA, NB_depth, t_max = (3, 8, 5) if QUICK else (3, 18, 7)
ks = [1, 2, 3, 4]
NBs = np.arange(1, 19)
hs = np.array([i * np.pi / 32 for i in range(9)])
labels = ["0", r"\pi/32", r"\pi/16", r"3\pi/32", r"\pi/8", r"5\pi/32", r"3\pi/16", r"7\pi/32", r"\pi/4"]

depth, bath = [], []
for h, label in zip(hs, labels):
    by_depth = distance_vs_depth(NA, NB_depth, h, ks, t_max)
    depth.append([by_depth[k] for k in ks])
    bath.append([distance_vs_bath(NA, h, k, NBs[-1]) for k in ks])
    print(f"h = {label} done", flush=True)

dump(
    {"params": dict(NA=NA, ks=ks, t_max=t_max, NB_depth=NB_depth, NBs=NBs, hs=hs, h_labels=labels),
     "distance_vs_depth": np.array(depth), "distance_vs_bath": np.array(bath)},
    "field_sweep_NA3.npz",
)
