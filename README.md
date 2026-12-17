# Deep thermalization in the dual-unitary kicked Ising model

How quickly does the projected ensemble of the dual-unitary kicked Ising model converge to a state $k$-design?

Consider a pure state on two subsystems $A$ and $B$. Measuring the bath $B$ in the computational basis gives an ensemble of pure states on $A$, the *projected ensemble*. The convergence of all its moments to the Haar moments is called *deep thermalization*.

We extend the numerical results of Ho and Choi to $N_A = 4$ qubits for $k \leq 4$ and to $N_A = 7$ for $k = 2$. We then investigate how the convergence rate depends on the longitudinal field strength $h$.

This [notebook](notebooks/projected_ensemble.ipynb) is based on my MSc thesis, *Making and Breaking Randomness in Quantum Many-Body Systems* (Freie Universität Berlin, 2026).

## Convergence to the Haar moments

For the initial state $|+\rangle^{\otimes N}$ and $h \notin \mathbb{Z}\pi/8$, [Ho and Choi](https://arxiv.org/pdf/2109.07491#page=3) proved that the projected ensemble forms an exact state $k$-design for every fixed $k$ at depths $t \geq N_A$ in the limit $N_B \to \infty$.

For $N_A = 4$ and $h = \pi/9$, the trace distance $\Delta^{(k)}$ from the $k$-th Haar moment drops sharply at $t = N_A$. At this depth, $\Delta^{(1)}$ vanishes for $N_B \geq N_A$. For $k = 2, 3, 4$, the residual distance decays exponentially with bath size at large $N_B$.

![Trace distance against depth at fixed bath size and against bath size at fixed depth](figures/convergence_NA4.png)

## Dependence on the longitudinal field

For $N_A = t = 3$, the fitted decay exponents for $k = 2, 3, 4$ are nearly identical and closely follow the spectral prediction from the second-moment channel restricted to the symmetric subspace. The rate vanishes at the Clifford points $h \in \mathbb{Z}\pi/4$ and is largest near the odd multiples of $\pi/8$.

![Fitted decay exponents and the spectral prediction as a function of the longitudinal field](figures/decay_rates.png)

## Code and data

We compute $\Delta^{(k)}$ by [direct state-vector evolution](src/dtherm/projected.py) and, at $t = N_A$, by evolving the dual chain. Each bath qubit contributes one dual time step, so the cost of the second method is linear in $N_B$. The [tests](tests/test_projected.py) compare the two methods and check the numerics against exact results.

The [notebook](notebooks/projected_ensemble.ipynb) reproduces all five figures from the [saved data](data).

```sh
uv sync
uv run pytest
uv run python scripts/field_sweep.py --quick
uv run jupyter lab
```

To rerun the simulations, use the [scripts](scripts). The `--quick` option runs a smaller example and saves separate files prefixed with `quick_`. Full runs overwrite the corresponding files in `data/`. A full run of `decay_rates.py` takes several hours.

## References

- W. W. Ho and S. Choi, Exact emergent quantum state designs from quantum chaotic dynamics, [Phys. Rev. Lett. 128, 060601 (2022)](https://doi.org/10.1103/PhysRevLett.128.060601), [arXiv:2109.07491](https://arxiv.org/abs/2109.07491)
- P. W. Claeys and A. Lamacraft, Emergent quantum state designs and biunitarity in dual-unitary circuit dynamics, [Quantum 6, 738 (2022)](https://doi.org/10.22331/q-2022-06-15-738), [arXiv:2202.12306](https://arxiv.org/abs/2202.12306)
- J. S. Cotler, D. K. Mark, H.-Y. Huang, F. Hernández, J. Choi, A. L. Shaw, M. Endres and S. Choi, Emergent quantum state designs from individual many-body wave functions, [PRX Quantum 4, 010311 (2023)](https://doi.org/10.1103/PRXQuantum.4.010311), [arXiv:2103.03536](https://arxiv.org/abs/2103.03536)
- J. Choi, A. L. Shaw, I. S. Madjarov, X. Xie, R. Finkelstein, J. P. Covey, J. S. Cotler, D. K. Mark, H.-Y. Huang, A. Kale, H. Pichler, F. G. S. L. Brandão, S. Choi and M. Endres, Preparing random states and benchmarking with many-body quantum chaos, [Nature 613, 468 (2023)](https://doi.org/10.1038/s41586-022-05442-1), [arXiv:2103.03535](https://arxiv.org/abs/2103.03535)

Gemma W. Shay

## Credits

Code and documentation written with assistance from Claude Opus 5.5.
