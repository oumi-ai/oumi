import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.metrics import f1_score as sklearn_f1_score

from oumi.core.evaluation.metrics import bacc_score, bootstrap, f1_score

Y_TRUE = [1] * 10 + [0] * 50
Y_PRED = [1] * 7 + [0] * 3 + [1] * 4 + [0] * 46  # TP=7 FN=3 FP=4 TN=46


@pytest.mark.parametrize("average", ["binary", "macro"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_f1_score_value_is_the_sample_f1(average, seed):
    np.random.seed(seed)
    metric = f1_score(Y_TRUE, Y_PRED, average=average, n_iter=200)
    assert metric.value == pytest.approx(
        sklearn_f1_score(Y_TRUE, Y_PRED, average=average)
    )
    assert metric.ci is not None and metric.ci > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bacc_score_value_is_the_sample_bacc(seed):
    np.random.seed(seed)
    metric = bacc_score(Y_TRUE, Y_PRED, n_iter=200)
    assert metric.value == pytest.approx(balanced_accuracy_score(Y_TRUE, Y_PRED))
    assert metric.ci is not None and metric.ci > 0


def test_populate_ci_does_not_change_the_value():
    with_ci = f1_score(Y_TRUE, Y_PRED, populate_ci=True, n_iter=200)
    without_ci = f1_score(Y_TRUE, Y_PRED, populate_ci=False)
    assert with_ci.value == pytest.approx(without_ci.value)


def test_bootstrap_rejects_empty_inputs():
    with pytest.raises(ValueError, match="must not be empty"):
        bootstrap([], [], sklearn_f1_score, n_iter=10)


def test_bootstrap_small_sample_prop_does_not_zero_n_samples():
    y_true = [1, 0, 1, 0, 1]
    y_pred = [1, 0, 0, 0, 1]

    midpoint, half_width = bootstrap(
        y_true,
        y_pred,
        sklearn_f1_score,
        n_iter=20,
        sample_prop=0.05,
    )
    assert 0.0 <= midpoint <= 1.0
    assert half_width >= 0.0


def test_f1_score_with_small_sample_prop_and_ci():
    y_true = [1, 0, 1, 0, 1]
    y_pred = [1, 0, 0, 0, 1]
    np.random.seed(0)
    metric = f1_score(y_true, y_pred, populate_ci=True, n_iter=20, sample_prop=0.05)
    assert metric.value == pytest.approx(sklearn_f1_score(y_true, y_pred))
    assert metric.ci is not None and metric.ci >= 0


def _negative_mae(y_true, y_pred):
    return -mean_absolute_error(y_true, y_pred)


@pytest.mark.parametrize(
    ("metric_fn", "expected"),
    [(mean_absolute_error, 2.0), (_negative_mae, -2.0)],
)
def test_bootstrap_supports_metrics_outside_unit_interval(metric_fn, expected):
    # Every resample has the same error, so the interval is a single point.
    midpoint, half_width = bootstrap([0, 0], [2, 2], metric_fn, n_iter=5)
    assert midpoint == pytest.approx(expected)
    assert half_width == pytest.approx(0.0)
