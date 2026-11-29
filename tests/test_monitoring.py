import numpy as np
import pandas as pd

from mp024.monitoring import mae_by_group, promotion_decision, psi


def test_psi_is_zero_for_identical_data():
    x = pd.Series(np.random.default_rng(0).normal(size=1000))
    assert psi(x, x) < 1e-9


def test_psi_grows_when_the_distribution_moves():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 1, 2000))
    small = psi(base, pd.Series(rng.normal(0.2, 1, 2000)))
    big = psi(base, pd.Series(rng.normal(3, 1, 2000)))
    assert small < 0.25 < big


def test_psi_survives_values_outside_the_training_range():
    train = pd.Series(np.linspace(4, 10, 500))
    later = pd.Series(np.linspace(7, 13, 300))     # like hours_worked: later goes beyond train's maximum
    assert np.isfinite(psi(train, later)) and psi(train, later) > 0.25


def test_promotion_needs_fifteen_percent_improvement():
    assert promotion_decision(10.0, 8.5, 0.15)[0] == "promote"      # exactly 15% better
    assert promotion_decision(10.0, 8.6, 0.15)[0] == "keep"         # only 14% better
    assert promotion_decision(10.0, 11.0, 0.15)[0] == "keep"        # worse


def test_mae_by_group_splits_errors_per_section():
    frame = pd.DataFrame({"section": ["A", "A", "B"], "y": [10.0, 20.0, 30.0]})
    result = mae_by_group(frame, np.array([11.0, 18.0, 40.0]), "section", "y")
    assert result == {"A": 1.5, "B": 10.0}
