import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import f1_score as sklearn_f1_score
from sklearn.utils import resample

from oumi.core.evaluation.metrics import bacc_score, bootstrap, f1_score

Y_TRUE = [1] * 10 + [0] * 50
Y_PRED = [1] * 7 + [0] * 3 + [1] * 4 + [0] * 46  # TP=7 FN=3 FP=4 TN=46


def _loop_bootstrap_ci(
    y_true, y_pred, metric_fn, alpha=0.95, n_iter=1000, sample_prop=1.0
):
    """Per-iteration reference: the bootstrap loop with sklearn resampling."""
    data = list(zip(y_true, y_pred))
    n_size = max(1, int(len(data) * sample_prop))
    scores = []
    for _ in range(n_iter):
        samples = resample(data, n_samples=n_size)
        if not samples:
            continue
        scores.append(
            metric_fn(
                y_true=[sample[0] for sample in samples],
                y_pred=[sample[1] for sample in samples],
            )
        )
    lower = ((1.0 - alpha) / 2.0) * 100
    upper = (alpha + ((1.0 - alpha) / 2.0)) * 100
    lower_bound = max(0.0, float(np.percentile(scores, lower)))
    upper_bound = min(1.0, float(np.percentile(scores, upper)))
    midpoint = (upper_bound + lower_bound) / 2.0
    return midpoint, upper_bound - midpoint


@pytest.mark.parametrize(
    "metric_fn", [sklearn_f1_score, balanced_accuracy_score], ids=["f1", "bacc"]
)
@pytest.mark.parametrize(
    ("n_iter", "sample_prop"),
    [(1, 1.0), (25, 1.0), (17, 0.5), (11, 0.05)],
)
def test_bootstrap_matches_sklearn_resample_loop_when_seeded(
    metric_fn, n_iter, sample_prop
):
    """The vectorized binary path draws the same resamples as sklearn resample."""
    np.random.seed(0)
    expected = _loop_bootstrap_ci(
        Y_TRUE, Y_PRED, metric_fn, n_iter=n_iter, sample_prop=sample_prop
    )
    np.random.seed(0)
    actual = bootstrap(
        Y_TRUE, Y_PRED, metric_fn, n_iter=n_iter, sample_prop=sample_prop
    )
    assert actual == expected


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([0, 0, 0, 0], [0, 0, 0, 0]),  # all true labels are 0
        ([1, 1, 1, 1], [1, 0, 1, 0]),
        ([1, 0, 1, 0], [1, 1, 1, 1]),
        ([True, False, True], [True, True, False]),
    ],
    ids=["all-zero", "all-one", "pred-all-one", "bools"],
)
def test_bootstrap_binary_path_matches_loop_on_degenerate_samples(y_true, y_pred):
    for metric_fn in (sklearn_f1_score, balanced_accuracy_score):
        np.random.seed(1)
        expected = _loop_bootstrap_ci(y_true, y_pred, metric_fn, n_iter=40)
        np.random.seed(1)
        actual = bootstrap(y_true, y_pred, metric_fn, n_iter=40)
        assert actual == expected


def test_bootstrap_falls_back_to_loop_for_other_metrics_and_labels(monkeypatch):
    calls = []

    def metric_fn(y_true, y_pred):
        calls.append((list(y_true), list(y_pred)))
        return 0.5

    np.random.seed(0)
    bootstrap([1, 0, 1], [1, 1, 0], metric_fn, n_iter=3)
    assert len(calls) == 3

    # Binary built-ins with labels other than {0, 1} also stay on the sklearn path.
    y_true = [1, 2, 1, 2]
    y_pred = [1, 1, 2, 2]
    np.random.seed(0)
    expected = _loop_bootstrap_ci(y_true, y_pred, balanced_accuracy_score, n_iter=20)
    np.random.seed(0)
    actual = bootstrap(y_true, y_pred, balanced_accuracy_score, n_iter=20)
    assert actual == expected


@pytest.mark.parametrize("seed", [0, 1])
def test_f1_score_ci_is_unchanged_with_vectorized_binary_path(seed):
    np.random.seed(seed)
    expected_ci = _loop_bootstrap_ci(
        Y_TRUE,
        Y_PRED,
        lambda y_true, y_pred: float(sklearn_f1_score(y_true=y_true, y_pred=y_pred)),
        n_iter=200,
    )[1]
    np.random.seed(seed)
    metric = f1_score(Y_TRUE, Y_PRED, average="binary", n_iter=200)
    assert metric.ci == expected_ci


@pytest.mark.parametrize("seed", [0, 1])
def test_bacc_score_ci_is_unchanged_with_vectorized_path(seed):
    np.random.seed(seed)
    expected_ci = _loop_bootstrap_ci(
        Y_TRUE, Y_PRED, balanced_accuracy_score, n_iter=200
    )[1]
    np.random.seed(seed)
    metric = bacc_score(Y_TRUE, Y_PRED, n_iter=200)
    assert metric.ci == expected_ci


@pytest.mark.parametrize(
    "metric_fn", [sklearn_f1_score, balanced_accuracy_score], ids=["f1", "bacc"]
)
def test_bootstrap_binary_metrics_do_not_resample_per_iteration(monkeypatch, metric_fn):
    """Binary F1 / balanced accuracy are computed without a resample loop (#2860)."""
    from oumi.core.evaluation import metrics as metrics_module

    resample_calls = []
    original_resample = metrics_module.resample

    def counting_resample(*args, **kwargs):
        resample_calls.append(1)
        return original_resample(*args, **kwargs)

    monkeypatch.setattr(metrics_module, "resample", counting_resample)
    np.random.seed(0)
    bootstrap(Y_TRUE, Y_PRED, metric_fn, n_iter=50)
    assert resample_calls == []


def test_f1_score_default_binary_ci_does_not_resample_per_iteration(monkeypatch):
    from oumi.core.evaluation import metrics as metrics_module

    resample_calls = []
    original_resample = metrics_module.resample

    def counting_resample(*args, **kwargs):
        resample_calls.append(1)
        return original_resample(*args, **kwargs)

    monkeypatch.setattr(metrics_module, "resample", counting_resample)
    np.random.seed(0)
    f1_score(Y_TRUE, Y_PRED, n_iter=50)
    assert resample_calls == []

    # Non-default binary settings still use the generic loop.
    np.random.seed(0)
    f1_score(Y_TRUE, Y_PRED, pos_label=0, n_iter=20)
    assert len(resample_calls) == 20


@pytest.mark.parametrize(
    "metric_fn", [sklearn_f1_score, balanced_accuracy_score], ids=["f1", "bacc"]
)
def test_bootstrap_vectorized_path_is_chunk_size_independent(monkeypatch, metric_fn):
    """Chunking only bounds memory; it must not change the drawn resamples."""
    from oumi.core.evaluation import metrics as metrics_module

    np.random.seed(2)
    expected = bootstrap(Y_TRUE, Y_PRED, metric_fn, n_iter=23)
    # Rows of 1 entry with n_size=60 -> one resample per chunk.
    monkeypatch.setattr(metrics_module, "_BOOTSTRAP_CHUNK_ENTRIES", 60)
    np.random.seed(2)
    actual = bootstrap(Y_TRUE, Y_PRED, metric_fn, n_iter=23)
    assert actual == expected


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
