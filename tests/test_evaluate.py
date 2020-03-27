import numpy as np

from src.evaluate import mse, mae, mape, naive_forecast


def test_mse_zero_when_perfect():
    y = np.array([1.0, 2.0, 3.0])
    assert mse(y, y) == 0.0


def test_mae_basic():
    y = np.array([1.0, 2.0, 3.0])
    yhat = np.array([2.0, 2.0, 2.0])
    assert mae(y, yhat) == (1 + 0 + 1) / 3.0


def test_mape_handles_near_zero():
    y = np.array([0.0, 0.0, 0.0])
    yhat = np.array([1.0, 1.0, 1.0])
    # with all zeros masked out, return nan -- not inf
    assert np.isnan(mape(y, yhat))


def test_naive_forecast_shifts_one():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    naive = naive_forecast(y)
    assert len(naive) == len(y)
    # first val is repeated, then shifted
    assert naive[1] == 10.0
    assert naive[2] == 20.0


def test_naive_forecast_single_point():
    y = np.array([5.0])
    naive = naive_forecast(y)
    assert len(naive) == 1
    assert naive[0] == 5.0


def test_mape_with_normal_values():
    y = np.array([100.0, 200.0])
    yhat = np.array([110.0, 180.0])
    # 10% then 10%
    assert abs(mape(y, yhat) - 10.0) < 1e-6
