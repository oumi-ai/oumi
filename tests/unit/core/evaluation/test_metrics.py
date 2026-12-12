import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import f1_score as sklearn_f1_score

from oumi.core.evaluation.metrics import bacc_score, f1_score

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
