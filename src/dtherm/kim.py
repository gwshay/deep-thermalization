"""The kicked Ising model at the self-dual point, in the time and space directions.

One Floquet step is

    U_F = exp(-i b sum_j Y_j) exp(-i H_I),
    H_I = J sum_j Z_j Z_{j+1} + h sum_j Z_j + b_1 (Z_1 + Z_N),

with J = b = b_1 = pi/4 (Ho and Choi). Qubit 0 is the most significant bit of
the basis index.
"""

from functools import reduce

import numpy as np

J = B = BOUNDARY = np.pi / 4


def spins(N):
    """spins(N)[x, j] = +1 or -1, the Z eigenvalue of qubit j in basis state x."""
    x = np.arange(2**N)[:, None]
    return 1.0 - 2.0 * ((x >> np.arange(N - 1, -1, -1)) & 1)


def ising_phases(N, h, last=0.0):
    """Diagonal of exp(-i H_I) on N qubits; `last` adds an extra field on the last qubit."""
    s = spins(N)
    fields = np.full(N, h, dtype=float)
    fields[0] += BOUNDARY
    fields[-1] += BOUNDARY + last
    return np.exp(-1j * (J * np.sum(s[:, :-1] * s[:, 1:], axis=1) + s @ fields))


def kick(psi, N):
    """Apply exp(-i b Y) to every qubit of the state vector psi."""
    ry = np.array([[np.cos(B), -np.sin(B)], [np.sin(B), np.cos(B)]])
    for j in range(N):
        psi = np.einsum("ab,ibk->iak", ry, psi.reshape(2**j, 2, 2 ** (N - 1 - j))).reshape(-1)
    return psi


def evolve(N, h, t_max):
    """Yield U_F^t |+>^N for t = 0, ..., t_max."""
    phases = ising_phases(N, h)
    psi = np.full(2**N, 2 ** (-N / 2), dtype=complex)
    yield psi
    for _ in range(t_max):
        psi = kick(psi * phases, N)
        yield psi


def dual_unitary(t, h, z):
    """Dual-chain unitary U(z) on t qubits for bath outcome z in {0, 1}.

    In the space direction, the circuit is again a kicked Ising model, now on a
    chain of t qubits. A bath outcome z = 1 adds a field pi/2 on the last dual
    qubit (Ho and Choi, Fig. 2).
    """
    ry = np.array([[np.cos(B), -np.sin(B)], [np.sin(B), np.cos(B)]])
    kicks = reduce(np.kron, [ry] * t)
    return kicks * ising_phases(t, h, last=z * np.pi / 2)[None, :]
