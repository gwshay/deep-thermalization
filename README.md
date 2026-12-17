# Deep thermalization in the dual-unitary kicked Ising model

Measurements can [obstruct randomness](https://github.com/gwshay/monitored-circuit-localization) in quantum many-body systems, but they can also create it. Measuring a large part of a chaotic many-body state leaves the rest in an ensemble of pure states, the *projected ensemble*. Under certain conditions, its moments converge exactly to the Haar moments for all $k$, a phenomenon called *deep thermalization*. Conventional thermalization only requires the first moment, the reduced density matrix, to be maximally mixed.

We study the projected ensemble of the kicked Ising model at the self-dual point $J = b = \pi/4$, evolved from $|+\rangle^{\otimes N}$, where Ho and Choi proved exact convergence to a state $k$-design for every $k$ once the depth $t \ge N_A$ and the bath $N_B \to \infty$. We measure convergence with the trace distance $\Delta^{(k)}$ between the $k$-th moment of the ensemble and the Haar moment.

This is based on my MSc thesis, *Making and Breaking Randomness in Quantum Many-Body Systems* (Freie Universität Berlin, 2026).

## Results

**Extending existing numerics.** We extend the numerical results of Ho and Choi to subsystem size $N_A = 4$ for moments up to $k = 4$, and to $N_A = 7$ for the second moment. The distance drops sharply at $t = N_A$, and the remaining finite-bath error decreases exponentially with $N_B$.

![Convergence at N_A = 4](figures/convergence_NA4.png)

**Ordinary versus deep thermalization.** At the Clifford points $h \in \mathbb{Z}\pi/4$ of the longitudinal field, the first moment is exactly maximally mixed once $N_B \ge N_A$, but the higher moments never converge to their Haar values.

**Convergence rate and the spectral gap.** Ho and Choi suggest that the spectral gap of the transfer matrix governs the rate at which the projected ensemble approaches a state design, and leave the connection open ([Supplementary Section VIII](https://arxiv.org/pdf/2109.07491#page=16)). We investigate this relationship numerically as a function of the longitudinal field strength. The fitted decay exponents for $k = 2, 3, 4$ are nearly identical and closely follow the spectral prediction from the second-moment channel. The rate vanishes at the Clifford points and is largest near, but not exactly at, odd multiples of $\pi/8$.

![Decay rate against longitudinal field](figures/decay_rates.png)

## Notebook

[Deep thermalization in the projected ensemble](notebooks/projected_ensemble.ipynb)

## Code and data

We compute $\Delta^{(k)}$ exactly in two ways: by [direct state-vector evolution](src/dtherm/projected.py), and in the space-time dual picture, where the bath size enters as the number of dual time steps, so the cost is linear in $N_B$. The [tests](tests/test_projected.py) check that the two agree, compare against exact results, and confirm that the code reproduces the saved data.

The notebook reproduces the figures from the [saved data](data). To rerun the simulations, use the [scripts](scripts). The `--quick` option runs a smaller example and writes separate files prefixed with `quick_`. Full runs overwrite the corresponding files in `data/`; `decay_rates.py` takes several hours.

```sh
uv sync
uv run pytest
uv run python scripts/field_sweep.py --quick
uv run jupyter lab
```

## References

- W. W. Ho and S. Choi, Exact emergent quantum state designs from quantum chaotic dynamics, [Phys. Rev. Lett. 128, 060601 (2022)](https://doi.org/10.1103/PhysRevLett.128.060601), [arXiv:2109.07491](https://arxiv.org/abs/2109.07491)
- P. W. Claeys and A. Lamacraft, Emergent quantum state designs and biunitarity in dual-unitary circuit dynamics, [Quantum 6, 738 (2022)](https://doi.org/10.22331/q-2022-06-15-738), [arXiv:2202.12306](https://arxiv.org/abs/2202.12306)
- J. S. Cotler, D. K. Mark, H.-Y. Huang, F. Hernández, J. Choi, A. L. Shaw, M. Endres and S. Choi, Emergent quantum state designs from individual many-body wave functions, [PRX Quantum 4, 010311 (2023)](https://doi.org/10.1103/PRXQuantum.4.010311), [arXiv:2103.03536](https://arxiv.org/abs/2103.03536)
- J. Choi, A. L. Shaw, I. S. Madjarov, X. Xie, R. Finkelstein, J. P. Covey, J. S. Cotler, D. K. Mark, H.-Y. Huang, A. Kale, H. Pichler, F. G. S. L. Brandão, S. Choi and M. Endres, Preparing random states and benchmarking with many-body quantum chaos, [Nature 613, 468 (2023)](https://doi.org/10.1038/s41586-022-05442-1), [arXiv:2103.03535](https://arxiv.org/abs/2103.03535)

Thanks to Suhail A. Rather for suggesting the comparison between the spectral gap and the convergence rate.

Gemma W. Shay

## Credits

Code and documentation written with assistance from Claude Opus 5.5.
