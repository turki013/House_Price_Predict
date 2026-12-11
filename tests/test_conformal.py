"""Conformal prediction-interval helpers."""
import numpy as np
import pytest

from modeling import conformal_quantile, interval_coverage


def test_conformal_quantile_finite_sample_rank():
    residuals = np.arange(1, 101) / 100.0  # 0.01 .. 1.00, n=100
    # ceil((100+1)*0.90) = 91st smallest = 0.91
    assert conformal_quantile(residuals, 0.90) == pytest.approx(0.91)
    assert conformal_quantile(residuals, 0.50) == pytest.approx(0.51)


def test_conformal_quantile_rejects_empty():
    with pytest.raises(ValueError):
        conformal_quantile([], 0.90)


def test_interval_coverage_counts_inside():
    true = np.array([100.0, 100.0, 100.0, 100.0])
    pred = np.array([100.0, 110.0, 130.0, 80.0])
    cov = interval_coverage(true, pred, q_log=np.log(1.15))
    assert cov["n"] == 4
    assert cov["coverage"] == pytest.approx(0.5)  # 100 and 110 inside +-15% log band
    assert cov["width_ratio_upper_over_lower"] == pytest.approx(1.15 ** 2)
