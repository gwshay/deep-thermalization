"""k-th moments of state ensembles, restricted to the symmetric subspace.

The k-th moment of any ensemble of pure states lives on the symmetric subspace
Sym^k(C^d), whose orthonormal basis is labeled by multisets of k basis states.
There the Haar moment is the identity divided by the dimension, so

    Delta^(k) = (1/2) || rho^(k) - I / dim Sym^k ||_1 .
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from math import factorial

import numpy as np


@lru_cache(maxsize=32)
def sym_basis(d, k):
    """Multisets of k indices in range(d), and the square roots of their multiplicities."""
    multisets = np.array(list(combinations_with_replacement(range(d), k)), dtype=np.int64)
    mult = [factorial(k) // np.prod([factorial(c) for c in Counter(m).values()]) for m in multisets]
    return multisets, np.sqrt(np.array(mult, dtype=float))


def sym_coefficients(states, k):
    """Coefficients of |psi>^{tensor k} in the symmetric basis; states has shape (d, M)."""
    idx, root_mult = sym_basis(states.shape[0], k)
    return root_mult[:, None] * np.prod(states[idx, :], axis=1)


def haar_distance(rho):
    """Trace distance between a moment operator on Sym^k and the Haar moment."""
    D = rho.shape[0]
    return 0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho - np.eye(D) / D)))


def ensemble_distance(probs, states, k, chunk=4096):
    """Delta^(k) for the ensemble {probs[m], states[:, m]}."""
    D = sym_basis(states.shape[0], k)[0].shape[0]
    rho = np.zeros((D, D), dtype=complex)
    for s in range(0, states.shape[1], chunk):
        C = sym_coefficients(states[:, s : s + chunk], k)
        rho += (C * probs[s : s + chunk]) @ C.conj().T
    return haar_distance(rho)


def sym_power(U, k):
    """The action of U^{tensor k} on Sym^k, as a matrix in the symmetric basis."""
    d = U.shape[0]
    idx, root_mult = sym_basis(d, k)
    strides = d ** np.arange(k - 1, -1, -1)
    flat = idx @ strides
    out = np.zeros((len(idx), len(idx)), dtype=complex)
    for col, m in enumerate(idx):
        v = np.zeros(d**k, dtype=complex)
        for p in set(permutations(m)):
            v[np.dot(p, strides)] = 1.0 / root_mult[col]
        w = v.reshape([d] * k)
        for axis in range(k):
            w = np.moveaxis(np.tensordot(U, w, axes=([1], [axis])), 0, axis)
        out[:, col] = root_mult * w.reshape(-1)[flat]
    return out
