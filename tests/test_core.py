import numpy as np

from cs_df_pool.decision.df_pool import economic_loss, pool_quantiles, rolling_cqr


def test_simplex_pool_preserves_quantile_order():
    components = np.array([
        [[0.0, 1.0, 2.0], [1.0, 2.0, 4.0]],
        [[2.0, 3.0, 5.0], [1.0, 4.0, 6.0]],
    ])
    pooled = pool_quantiles(components, np.array([0.25, 0.75]))
    assert np.all(pooled[:, 0] <= pooled[:, 1])
    assert np.all(pooled[:, 1] <= pooled[:, 2])


def test_price_weighted_asymmetric_loss_direction():
    actual = np.array([10.0, 10.0])
    forecast = np.array([8.0, 12.0])
    price = np.array([5.0, -5.0])
    loss = economic_loss(actual, forecast, price, under_penalty=2.0, over_penalty=1.0)
    np.testing.assert_allclose(loss, np.array([20.0, 10.0]))


def test_rolling_cqr_keeps_the_median_unchanged():
    raw = np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])
    actual = np.array([3.0, 2.5])
    calibrated, _ = rolling_cqr(raw, actual, np.array([0.5, 1.0]), window=2)
    np.testing.assert_allclose(calibrated[:, 1], raw[:, 1])
