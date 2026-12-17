"""Decay rates alpha_k(h) at N_A = t = 3: spectral prediction for k = 2 and fits for k = 2, 3, 4.

The fits use ln Delta^(k) over N_B in [2000, 3000]. Several hours in full.

    uv run python scripts/decay_rates.py [--quick]
"""

import time

import numpy as np

from common import QUICK, dump
from dtherm import fitted_rate, spectral_rate

NA = 3
hs = np.linspace(0, np.pi, 9 if QUICK else 129)
NB_fit = dict(NB_min=200, NB_max=400, stride=20) if QUICK else dict(NB_min=2000, NB_max=3000, stride=100)

start = time.time()
alpha_spectral = np.array([spectral_rate(NA, h, k=2) for h in hs])
alpha_fitted = {}
for k in (2, 3, 4):
    alpha_fitted[k] = np.array([fitted_rate(NA, h, k, **NB_fit) for h in hs])
    print(f"k = {k} done ({time.time() - start:.0f}s)", flush=True)

dump(
    {"params": dict(NA=NA, t=NA, NB_fit_min=NB_fit["NB_min"], NB_fit_max=NB_fit["NB_max"], NB_fit_stride=NB_fit["stride"]),
     "hs": hs, "alpha_spectral": alpha_spectral, "alpha_fitted": alpha_fitted},
    "decay_rates_NA3.npz",
)
