# Copyright 2025 - Oumi
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Callable

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import f1_score as sklearn_f1_score
from sklearn.utils import resample

# Number of resampled indices drawn per vectorized chunk (4-8 MiB of indices,
# depending on the platform's default integer width). Chunking only bounds
# memory: the draws come from the same RNG stream, in the same order, and match
# one sklearn resample per iteration when seeded.
_BOOTSTRAP_CHUNK_ENTRIES = 1 << 20


class Metric:
    """Base class for all metrics."""

    name: str | None = ""
    """The name of the metric."""

    value: float | None = None
    """The value of the metric."""

    ci: float | None = None
    """The confidence interval of the metric."""

    def __init__(
        self,
        name: str | None = "",
        value: float | None = None,
        ci: float | None = None,
    ) -> None:
        """Initialize a Metric instance."""
        self.name = name
        self.value = value
        self.ci = ci

    def __str__(self):
        """Return a string representation of the Metric instance."""
        return f"Metric(name={self.name}, value={self.value}, ci={self.ci})"


def _binary_bootstrap_scores(
    y_true: list[int],
    y_pred: list[int],
    metric_fn: Callable[..., float],
    n_iter: int,
    n_size: int,
) -> np.ndarray | None:
    """Compute binary F1 / balanced accuracy bootstrap scores in vectorized chunks.

    Handles built-in binary metrics only: ``sklearn.metrics.f1_score`` with its
    default settings, or ``sklearn.metrics.balanced_accuracy_score``, on samples
    whose labels are all 0 or 1 (bools count as 0 and 1). Returns None for any
    other metric or label set, so ``bootstrap()`` falls back to calling
    ``metric_fn`` on each resample.

    Resampled indices are drawn from the global NumPy RNG exactly like
    ``sklearn.utils.resample``, so a seeded run yields the same interval as the loop.
    """
    if metric_fn is sklearn_f1_score:
        kind = "f1"
    elif metric_fn is balanced_accuracy_score:
        kind = "balanced_accuracy"
    else:
        return None

    true_values = np.asarray(y_true)
    pred_values = np.asarray(y_pred)
    if true_values.dtype.kind not in "biuf" or pred_values.dtype.kind not in "biuf":
        return None
    if not (
        np.all((true_values == 0) | (true_values == 1))
        and np.all((pred_values == 0) | (pred_values == 1))
    ):
        return None
    # Outcome per paired sample: 0 = TN, 1 = FP, 2 = FN, 3 = TP.
    outcome = ((true_values == 1).astype(np.int8) << 1) | (pred_values == 1).astype(
        np.int8
    )

    n_samples = len(y_true)
    rows_per_chunk = max(1, _BOOTSTRAP_CHUNK_ENTRIES // max(1, n_size))
    scores = np.empty(n_iter, dtype=np.float64)
    start = 0
    while start < n_iter:
        count = min(rows_per_chunk, n_iter - start)
        indices = np.random.randint(0, n_samples, size=(count, n_size))
        # Offset each resample's four outcome buckets so one bincount counts all rows.
        offsets = (np.arange(count, dtype=np.int64) * 4)[:, None]
        counts = np.bincount((outcome[indices] + offsets).ravel(), minlength=count * 4)
        counts = counts.reshape(count, 4).astype(np.float64)
        true_negative, false_positive, false_negative, true_positive = counts.T
        if kind == "f1":
            # Same arithmetic as sklearn's binary F1: 2 * TP / (2 * TP + FN + FP).
            denominator = 2.0 * true_positive + false_negative + false_positive
            block = np.zeros(count, dtype=np.float64)
            np.divide(
                2.0 * true_positive, denominator, out=block, where=denominator > 0
            )
        else:
            # Balanced accuracy: mean recall over the classes present in the resample.
            true_zero = true_negative + false_positive
            true_ones = true_positive + false_negative
            recall_zero = np.zeros(count, dtype=np.float64)
            recall_one = np.zeros(count, dtype=np.float64)
            np.divide(true_negative, true_zero, out=recall_zero, where=true_zero > 0)
            np.divide(true_positive, true_ones, out=recall_one, where=true_ones > 0)
            present = (true_zero > 0).astype(np.float64) + (true_ones > 0).astype(
                np.float64
            )
            block = (recall_zero + recall_one) / present
        scores[start : start + count] = block
        start += count
    return scores


def bootstrap(
    y_true: list[int],
    y_pred: list[int],
    metric_fn: Callable[..., float],
    alpha: float = 0.95,
    n_iter: int = 1000,
    sample_prop=1.0,
) -> tuple[float, float]:
    """Perform bootstrap resampling to calculate confidence intervals for a metric.

    When ``metric_fn`` is ``sklearn.metrics.f1_score`` or
    ``sklearn.metrics.balanced_accuracy_score`` and the labels are all 0 or 1,
    the resamples are scored in vectorized NumPy chunks (using the same seeded
    RNG draws as ``sklearn.utils.resample``); any other metric is called once
    per resample.

    Args:
        y_true (list): True labels.
        y_pred (list): Predicted labels.
        metric_fn (callable): A function that computes a performance metric. The
            required signature for this function is:
            `metric_fn(y_true: list[int], y_pred: list[int]) -> float`.
        alpha (float): Confidence level (default is 0.95 for 95% confidence interval).
        n_iter (int): Number of bootstrap iterations (default is 1000).
        sample_prop (float): Proportion of the data to sample in each iteration
            (default 1.0, meaning same size as original).

    Returns:
        tuple: Midpoint and half-width of the confidence interval.
    """
    # Ensure that our inputs are correct.
    if not y_true or not y_pred:
        raise ValueError("`y_true` and `y_pred` must not be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("`y_true` and `y_pred` must have the same length.")
    if not (0 < alpha < 1):
        raise ValueError("`alpha` must be between 0 and 1.")
    if n_iter <= 0:
        raise ValueError("`n_iter` must be a positive integer.")
    if not (0 < sample_prop <= 1):
        raise ValueError("`sample_prop` must be between 0 and 1.")

    # Combine the true values and predictions into paired data points.
    data = list(zip(y_true, y_pred))

    # Determine the sample size for each bootstrap iteration. Truncation can yield
    # 0 for small len(data) * sample_prop; sklearn resample requires n_samples >= 1.
    n_size = max(1, int(len(data) * sample_prop))

    # Run bootstrap. Binary F1 and balanced accuracy are computed in vectorized
    # NumPy chunks; every other metric is called once per resample as before.
    scores = _binary_bootstrap_scores(y_true, y_pred, metric_fn, n_iter, n_size)
    if scores is None:
        scores = []  # Metric scores calculated during the bootstrap iterations.
        for _ in range(n_iter):
            samples = resample(data, n_samples=n_size)
            if not samples:  # samples should never be None.
                continue
            labels = [sample[0] for sample in samples]
            predictions = [sample[1] for sample in samples]
            score = metric_fn(y_true=labels, y_pred=predictions)
            scores.append(score)

    # Calculate the confidence interval.
    lower_percentile = ((1.0 - alpha) / 2.0) * 100
    upper_percentile = (alpha + ((1.0 - alpha) / 2.0)) * 100

    lower_bound = max(0.0, float(np.percentile(scores, lower_percentile)))
    upper_bound = min(1.0, float(np.percentile(scores, upper_percentile)))
    midpoint = (upper_bound + lower_bound) / 2.0

    return midpoint, upper_bound - midpoint


def f1_score(
    y_true: list[int],
    y_pred: list[int],
    average: str = "binary",
    pos_label: int = 1,
    populate_ci: bool = True,
    alpha: float = 0.95,
    n_iter: int = 1000,
    sample_prop=1.0,
) -> Metric:
    """Calculate the F1 score and its confidence interval."""
    # Ensure that our inputs are correct.
    if not y_true or not y_pred:
        raise ValueError("`y_true` and `y_pred` must not be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("`y_true` and `y_pred` must have the same length.")
    if average not in ["micro", "macro", "samples", "weighted", "binary"]:
        raise ValueError("Invalid value for `average`.")
    if not (0 < alpha < 1):
        raise ValueError("`alpha` must be between 0 and 1.")
    if n_iter <= 0:
        raise ValueError("`n_iter` must be a positive integer.")
    if not (0 < sample_prop <= 1):
        raise ValueError("`sample_prop` must be between 0 and 1.")

    def f1_fn(y_true: list[int], y_pred: list[int]) -> float:
        return float(
            sklearn_f1_score(
                y_true=y_true,
                y_pred=y_pred,
                pos_label=pos_label,
                average=average,
            )
        )

    # The reported value is the F1 score of the full sample. The bootstrap is
    # only used for the width of the confidence interval: the midpoint of the
    # percentile interval is a random, biased quantity, not an estimate of F1.
    f1 = f1_fn(y_true=y_true, y_pred=y_pred)
    ci = None
    if populate_ci:
        # Default binary F1 matches sklearn's own defaults, so the vectorized
        # bootstrap path can compute it directly instead of through f1_fn.
        metric_fn = (
            sklearn_f1_score if average == "binary" and pos_label == 1 else f1_fn
        )
        _, ci = bootstrap(
            y_true=y_true,
            y_pred=y_pred,
            metric_fn=metric_fn,
            alpha=alpha,
            n_iter=n_iter,
            sample_prop=sample_prop,
        )

    return Metric(name="F1 Score", value=f1, ci=ci)


def bacc_score(
    y_true: list[int],
    y_pred: list[int],
    populate_ci: bool = True,
    alpha: float = 0.95,
    n_iter: int = 1000,
    sample_prop=1.0,
) -> Metric:
    """Calculate the balanced accuracy score."""
    # Ensure that our inputs are correct.
    if not y_true or not y_pred:
        raise ValueError("`y_true` and `y_pred` must not be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("`y_true` and `y_pred` must have the same length.")
    if not (0 < alpha < 1):
        raise ValueError("`alpha` must be between 0 and 1.")
    if n_iter <= 0:
        raise ValueError("`n_iter` must be a positive integer.")
    if not (0 < sample_prop <= 1):
        raise ValueError("`sample_prop` must be between 0 and 1.")

    # Point estimate on the full sample; the bootstrap only sets the CI width.
    bacc = float(balanced_accuracy_score(y_true=y_true, y_pred=y_pred))
    ci = None
    if populate_ci:
        _, ci = bootstrap(
            y_true=y_true,
            y_pred=y_pred,
            metric_fn=balanced_accuracy_score,
            alpha=alpha,
            n_iter=n_iter,
            sample_prop=sample_prop,
        )

    return Metric(name="Balanced Accuracy", value=bacc, ci=ci)
