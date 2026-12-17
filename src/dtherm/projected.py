"""Distance of the projected ensemble from the Haar ensemble, and its decay rate.

Two exact evaluations:

- `distance_vs_depth`: evolve |+>^N directly, measure the last N_B qubits, and
  enumerate all 2^{N_B} outcomes. Cost grows as 2^{N_A + N_B}.
- `distance_vs_bath`: at depth t = N_A, use the space-time dual picture. The
  k-th moment is the N_B-th power of a one-layer channel on the t-qubit dual
  chain applied to (|+><+|)^{tensor k}, so the cost is linear in N_B. At
  t = N_A the map back to A is unitary and leaves Delta^(k) unchanged.
"""

import numpy as np
import scipy.sparse.linalg as spla

from .kim import dual_unitary, evolve
from .moments import ensemble_distance, haar_distance, sym_basis, sym_coefficients, sym_power


def distance_vs_depth(NA, NB, h, ks, t_max):
    """Delta^(k) at depths t = 0, ..., t_max for a bath of N_B qubits."""
    out = {k: [] for k in ks}
    for psi in evolve(NA + NB, h, t_max):
        block = psi.reshape(2**NA, 2**NB)  # A is the first N_A qubits
        probs = np.sum(np.abs(block) ** 2, axis=0)
        keep = probs > 1e-14
        states = block[:, keep] / np.sqrt(probs[keep])
        for k in ks:
            out[k].append(ensemble_distance(probs[keep], states, k))
    return {k: np.array(v) for k, v in out.items()}


def flip_permutation(d, k):
    """Permutation of the symmetric basis induced by X on the last dual qubit, X^{tensor k}."""
    idx = sym_basis(d, k)[0]
    lookup = {tuple(row): i for i, row in enumerate(idx)}
    return np.array([lookup[tuple(sorted(np.bitwise_xor(row, 1)))] for row in idx])


class DualChannel:
    """One-layer k-th moment channel X -> (1/2) sum_z U(z)^{tensor k} X U(z)^{dagger tensor k} on Sym^k.

    U(1) equals X on the last dual qubit times U(0), up to a global phase, so
    the z = 1 term is a permutation of the z = 0 term in the symmetric basis.
    """

    def __init__(self, t, h, k):
        self.A = sym_power(dual_unitary(t, h, 0), k)
        self.perm = flip_permutation(2**t, k)
        self.D = self.A.shape[0]
        plus = np.full((2**t, 1), 2 ** (-t / 2), dtype=complex)
        c0 = sym_coefficients(plus, k)[:, 0]
        self.rho0 = np.outer(c0, c0.conj())

    def __call__(self, X):
        Y = self.A @ X @ self.A.conj().T
        return 0.5 * (Y + Y[np.ix_(self.perm, self.perm)])


def distance_vs_bath(NA, h, k, NB_max):
    """Delta^(k) at depth t = N_A for N_B = 1, ..., NB_max, via the dual channel."""
    channel = DualChannel(NA, h, k)
    rho, out = channel.rho0, []
    for _ in range(NB_max):
        rho = channel(rho)
        out.append(haar_distance(rho))
    return np.array(out)


def spectral_rate(NA, h, k=2, n_eigs=6):
    """alpha^spec = -ln |lambda_2| of the one-layer channel, or 0 if the fixed point is not unique."""
    channel = DualChannel(NA, h, k)
    D = channel.D
    op = spla.LinearOperator((D * D, D * D), matvec=lambda v: channel(v.reshape(D, D)).reshape(-1), dtype=complex)
    mags = np.sort(np.abs(spla.eigs(op, k=n_eigs, which="LM", return_eigenvectors=False, tol=1e-10)))[::-1]
    n_fixed = int(np.sum(mags > 1 - 1e-6))
    return -np.log(mags[n_fixed]) if n_fixed == 1 else 0.0


def fitted_rate(NA, h, k, NB_min=2000, NB_max=3000, stride=100):
    """alpha_k from a linear fit of ln Delta^(k) against N_B over [NB_min, NB_max].

    The channel is applied to rho - I/D, which removes the fixed point exactly
    and keeps the small deviation free of cancellation error.
    """
    channel = DualChannel(NA, h, k)
    eye = np.eye(channel.D)
    X = channel.rho0 - eye / channel.D
    NB_fit, log_delta = [], []
    for NB in range(1, NB_max + 1):
        X = channel(X)
        X = 0.5 * (X + X.conj().T)
        X -= np.trace(X) * eye / channel.D
        if NB >= NB_min and (NB - NB_min) % stride == 0:
            delta = 0.5 * np.sum(np.abs(np.linalg.eigvalsh(X)))
            if delta > 0 and np.isfinite(delta):
                NB_fit.append(NB)
                log_delta.append(np.log(delta))
    if len(NB_fit) < 5:
        return np.nan
    return max(0.0, -np.polyfit(NB_fit, log_delta, 1)[0])
