"""Hawkes simulation, estimation and model-selection tests."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab.hawkes.process import (HawkesParams, compare_models, estimate_hawkes,
                                  intensity_series, poisson_fit, simulate_hawkes)


def test_hawkes_params_derived_quantities():
    p = HawkesParams(mu=0.8, alpha=0.5, beta=2.0)
    assert p.branching == pytest.approx(0.25)
    assert p.half_life == pytest.approx(np.log(2) / 2.0)


def test_simulate_is_reproducible():
    a = simulate_hawkes(0.8, 0.5, 2.0, T=300.0, seed=4)
    b = simulate_hawkes(0.8, 0.5, 2.0, T=300.0, seed=4)
    assert np.allclose(a, b)


def test_simulate_events_sorted_and_in_range():
    events = simulate_hawkes(1.0, 0.6, 2.5, T=400.0, seed=6)
    assert len(events) > 0
    assert np.all(np.diff(events) >= 0)
    assert events[0] > 0
    assert events[-1] < 400.0


def test_simulation_rate_is_reasonable():
    T, mu, alpha, beta = 2_000.0, 0.8, 0.5, 2.0
    events = simulate_hawkes(mu, alpha, beta, T=T, seed=9)
    expected = mu / (1.0 - alpha / beta) * T
    assert 0.6 * expected < len(events) < 1.6 * expected


def test_stationarity_enforced():
    with pytest.raises(ValueError):
        simulate_hawkes(1.0, 2.0, 2.0, T=100.0, seed=1)


def test_estimate_recovers_branching_ballpark():
    events = simulate_hawkes(0.8, 0.5, 2.0, T=3_000.0, seed=21)
    est = estimate_hawkes(events, 3_000.0)
    assert 0.0 <= est["branching_ratio"] < 1.0
    assert 0.05 < est["mu"] < 3.0
    assert est["beta"] > 0
    assert np.isfinite(est["log_likelihood"])


def test_poisson_fit_matches_rate():
    events = np.arange(0.5, 100.0, 1.0)
    fit = poisson_fit(events, 100.0)
    assert fit["mu"] == pytest.approx(len(events) / 100.0)
    assert np.isfinite(fit["aic"])


def test_compare_models_structure():
    events = simulate_hawkes(0.8, 0.5, 2.0, T=800.0, seed=3)
    comp = compare_models(events, 800.0)
    assert "hawkes" in comp and "poisson" in comp
    assert np.isfinite(comp["delta_aic"])
    assert comp["hawkes"]["n_events"] == comp["poisson"]["n_events"]


def test_hawkes_beats_poisson_on_clustered_path():
    events = simulate_hawkes(0.8, 0.9, 2.0, T=2_000.0, seed=5)
    comp = compare_models(events, 2_000.0)
    assert comp["delta_aic"] > 0


def test_intensity_series_jumps_up_after_events():
    events = np.array([10.0, 10.05, 10.1])
    grid, intensity = intensity_series(events, 0.5, 0.9, 0.7, 20.0, grid_size=400)
    assert len(grid) == len(intensity) == 400
    before = intensity[grid < 9.0].mean()
    after = intensity[(grid > 10.0) & (grid < 10.5)].mean()
    assert after > before
    assert np.all(intensity > 0)


def test_estimate_requires_events():
    with pytest.raises(ValueError):
        estimate_hawkes(np.array([]), 100.0)
    with pytest.raises(ValueError):
        poisson_fit(np.array([]), 100.0)
