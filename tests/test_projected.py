"""Checks of the simulations against exact results and against the saved data."""

from pathlib import Path

import numpy as np
import pytest

from dtherm import distance_vs_bath, distance_vs_depth, fitted_rate, spectral_rate
from dtherm.io import load, save
from dtherm.kim import dual_unitary
from dtherm.moments import ensemble_distance, sym_power
from dtherm.projected import DualChannel

DATA = Path(__file__).resolve().parent.parent / "data"


def test_dual_unitaries_are_unitary_and_related_by_a_flip():
    """U(1) = X_last U(0) up to a global phase, which the channel uses."""
    for t in (1, 2, 3):
        U0, U1 = dual_unitary(t, 0.4, 0), dual_unitary(t, 0.4, 1)
        for U in (U0, U1):
            assert np.allclose(U.conj().T @ U, np.eye(2**t))
        X_last = np.kron(np.eye(2 ** (t - 1)), [[0, 1], [1, 0]])
        V = X_last @ U0
        phase = (U1.conj().T @ V)[0, 0]
        assert abs(abs(phase) - 1) < 1e-12 and np.allclose(U1 * phase, V)


def test_channel_matches_explicit_kraus_operators():
    channel = DualChannel(2, 0.4, 3)
    B = sym_power(dual_unitary(2, 0.4, 1), 3)
    rho = channel.rho0
    assert np.allclose(channel(rho), 0.5 * (channel.A @ rho @ channel.A.conj().T + B @ rho @ B.conj().T))


def test_haar_samples_approach_zero_distance():
    """Many independent Haar states give a small Delta^(2); a single state gives a large one."""
    rng = np.random.default_rng(0)
    states = rng.standard_normal((4, 20000)) + 1j * rng.standard_normal((4, 20000))
    states /= np.linalg.norm(states, axis=0)
    probs = np.full(states.shape[1], 1 / states.shape[1])
    assert ensemble_distance(probs, states, 2) < 0.02
    assert ensemble_distance(np.ones(1), states[:, :1], 2) > 0.8


def test_direct_and_dual_evaluations_agree():
    """At t = N_A, the direct state vector and the dual channel give the same Delta^(k)."""
    NA, NB, h = 3, 8, np.pi / 9
    direct = distance_vs_depth(NA, NB, h, ks=(1, 2, 3), t_max=NA)
    for k in (1, 2, 3):
        assert direct[k][NA] == pytest.approx(distance_vs_bath(NA, h, k, NB)[-1], abs=1e-12)


def test_first_moment_is_maximally_mixed_once_bath_exceeds_subsystem():
    """Ordinary thermalization: Delta^(1) = 0 for N_B >= N_A at t = N_A, at every field."""
    for h in (0.0, np.pi / 32, np.pi / 8, np.pi / 4):
        assert np.all(distance_vs_bath(3, h, 1, 8)[2:] < 1e-12)


def test_clifford_points_have_no_gap_and_generic_fields_do():
    assert spectral_rate(3, 0.0) == 0.0 and spectral_rate(3, np.pi / 4) == 0.0
    assert spectral_rate(3, np.pi / 9) > 0.1


def test_reflection_symmetry_of_the_rate():
    """h -> pi - h complex-conjugates the dual unitaries up to a phase."""
    for h in (0.2, 0.7):
        assert spectral_rate(3, h) == pytest.approx(spectral_rate(3, np.pi - h), abs=1e-9)


def test_package_reproduces_saved_data():
    d = load(DATA / "convergence_NA4.npz")
    p = d["params"]
    for k in (1, 2):
        assert np.allclose(distance_vs_bath(p["NA"], p["h"], k, p["NB_max"]), d["distance_vs_bath"][k], atol=1e-12)
    r = load(DATA / "decay_rates_NA3.npz")
    for i in (4, 16, 45):  # h = pi/32, pi/8, and near the maximum
        h = r["hs"][i]
        assert spectral_rate(3, h) == pytest.approx(r["alpha_spectral"][i], abs=1e-8)
    i = 16
    assert fitted_rate(3, r["hs"][i], 2, NB_min=200, NB_max=600, stride=50) == pytest.approx(
        r["alpha_fitted"][2][i], abs=2e-3
    )


def test_npz_round_trip(tmp_path):
    data = {"params": {"NA": 3, "h_labels": ["0", r"\pi/8"]}, "rates": {2: np.arange(3.0), 0.5: np.ones(2)}}
    save(tmp_path / "x.npz", data)
    back = load(tmp_path / "x.npz")
    assert back["params"]["NA"] == 3 and list(back["params"]["h_labels"]) == ["0", r"\pi/8"]
    assert np.array_equal(back["rates"][2], np.arange(3.0)) and np.array_equal(back["rates"][0.5], np.ones(2))
