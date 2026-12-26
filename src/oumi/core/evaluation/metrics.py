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
import ctypes
import hashlib
import hmac
import json
import os
import re
import threading
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import f1_score as sklearn_f1_score
from sklearn.utils import resample

_NYTRO_METRICS_ENV_VAR = "OUMI_NYTRO_METRICS_DIR"
_NYTRO_MANIFEST_NAME = "bootstrap_metrics.native-manifest.json"
_NYTRO_PYVIR_NAME = "bootstrap_metrics.pyvir"
_NYTRO_PYRCERT_NAME = "bootstrap_metrics.pyrcert"
_NYTRO_SYMBOL_NAME = "bootstrap_metrics_binary_f1_bacc_bootstrap_rt"
_NYTRO_RNG_SYMBOL_NAME = "bootstrap_metrics_binary_f1_bacc_bootstrap_rng_rt"
_NYTRO_MAX_LEN = 100_000
_NYTRO_MAX_N_ITER = 10_000
_NYTRO_MAX_N_SAMPLES = 10_000
_NYTRO_MAX_IDX_LEN = 10_000_000

_NYTRO_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NYTRO_CACHE_LOCK = threading.Lock()
_NYTRO_CACHE: dict[
    str, tuple[ctypes.CDLL, Callable[..., int], Callable[..., int] | None]
] = {}


def _sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_nytro_file(path: Path, base_dir: Path, label: str) -> Path:
    """Verify that a Nytro artifact is a regular non-symlink file inside base_dir."""
    if path.is_symlink():
        raise RuntimeError(f"Symlink not allowed for Nytro {label} file: {path}")
    resolved = path.resolve()
    if not resolved.is_relative_to(base_dir):
        raise RuntimeError(f"Nytro {label} file escapes metrics directory: {path}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing Nytro {label} file: {path}")
    return resolved


def _verify_file_sha256(
    path: Path, base_dir: Path, expected_sha256: object, label: str
) -> Path:
    """Verify that a file is safely inside base_dir and matches its SHA-256 digest."""
    if not isinstance(expected_sha256, str) or not _NYTRO_SHA256_RE.fullmatch(
        expected_sha256
    ):
        raise RuntimeError(
            f"Invalid SHA-256 digest for Nytro {label} file {path}: {expected_sha256!r}"
        )
    resolved = _validate_nytro_file(path, base_dir, label)
    actual = _sha256_file(resolved)
    if not hmac.compare_digest(actual.lower(), expected_sha256.lower()):
        raise RuntimeError(
            f"SHA-256 mismatch for Nytro {label} file {path}: "
            f"expected {expected_sha256}, got {actual}"
        )
    return resolved


def _get_nytro_bootstrap_fns() -> (
    tuple[Callable[..., int], Callable[..., int] | None] | None
):
    """Load and verify the optional Nytro bootstrap kernels if configured."""
    metrics_dir_raw = os.environ.get(_NYTRO_METRICS_ENV_VAR, "").strip()
    if not metrics_dir_raw:
        return None

    metrics_dir = Path(metrics_dir_raw).resolve()
    cache_key = str(metrics_dir)
    with _NYTRO_CACHE_LOCK:
        cached = _NYTRO_CACHE.get(cache_key)
        if cached is not None:
            return cached[1], cached[2]

        manifest_path = _validate_nytro_file(
            metrics_dir / _NYTRO_MANIFEST_NAME, metrics_dir, "manifest"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != "nytro.native_lib.v1"
            or manifest.get("module") != "bootstrap_metrics"
        ):
            raise RuntimeError(f"Invalid Nytro manifest: {manifest_path}")

        shared_lib = manifest.get("shared_lib")
        if (
            not isinstance(shared_lib, str)
            or not shared_lib
            or Path(shared_lib).name != shared_lib
            or "/" in shared_lib
            or "\\" in shared_lib
        ):
            raise RuntimeError(f"Invalid Nytro shared_lib filename: {shared_lib!r}")

        _verify_file_sha256(
            metrics_dir / _NYTRO_PYVIR_NAME,
            metrics_dir,
            manifest.get("pyvir_sha256"),
            "pyvir",
        )
        _verify_file_sha256(
            metrics_dir / _NYTRO_PYRCERT_NAME,
            metrics_dir,
            manifest.get("pyrcert_sha256"),
            "pyrcert",
        )
        lib_path = _verify_file_sha256(
            metrics_dir / shared_lib,
            metrics_dir,
            manifest.get("shared_lib_sha256"),
            "shared_lib",
        )

        lib = ctypes.CDLL(str(lib_path))
        fn = getattr(lib, _NYTRO_SYMBOL_NAME)
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
        ]
        fn.restype = ctypes.c_int

        rng_fn = getattr(lib, _NYTRO_RNG_SYMBOL_NAME, None)
        if rng_fn is not None:
            rng_fn.argtypes = [
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
            ]
            rng_fn.restype = ctypes.c_int

        _NYTRO_CACHE[cache_key] = (lib, fn, rng_fn)
        return fn, rng_fn


def _as_binary_i64(values: list[int]) -> np.ndarray | None:
    """Convert a 1D integer/bool sequence containing only {0, 1} to contiguous int64."""
    arr = np.asarray(values)
    if arr.ndim != 1 or not (
        np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_
    ):
        return None
    arr_i64 = np.ascontiguousarray(arr, dtype=np.int64)
    if not np.all((arr_i64 == 0) | (arr_i64 == 1)):
        return None
    return arr_i64


def _ci_from_scores(scores: np.ndarray | list[float], alpha: float) -> tuple[float, float]:
    """Compute percentile confidence interval midpoint and half-width."""
    lower_percentile = ((1.0 - alpha) / 2.0) * 100
    upper_percentile = (alpha + ((1.0 - alpha) / 2.0)) * 100

    lower_bound = max(0.0, float(np.percentile(scores, lower_percentile)))
    upper_bound = min(1.0, float(np.percentile(scores, upper_percentile)))
    midpoint = (upper_bound + lower_bound) / 2.0

    return midpoint, upper_bound - midpoint


def _try_nytro_bootstrap(
    y_true: list[int],
    y_pred: list[int],
    alpha: float,
    n_iter: int,
    sample_prop: float,
    metric: str,
) -> tuple[float, float] | None:
    """Run the verified Nytro bootstrap kernel for eligible binary {0, 1} inputs."""
    fns = _get_nytro_bootstrap_fns()
    if fns is None:
        return None
    fn, rng_fn = fns

    n_data = len(y_true)
    n_size = int(n_data * sample_prop)
    if (
        n_data < 1
        or n_data > _NYTRO_MAX_LEN
        or n_iter < 1
        or n_iter > _NYTRO_MAX_N_ITER
        or n_size < 1
        or n_size > _NYTRO_MAX_N_SAMPLES
        or (rng_fn is None and n_iter * n_size > _NYTRO_MAX_IDX_LEN)
    ):
        return None

    yt = _as_binary_i64(y_true)
    yp = _as_binary_i64(y_pred)
    if yt is None or yp is None:
        return None

    # sklearn.metrics.balanced_accuracy_score omits absent classes; defer when
    # single-class resamples are possible with non-negligible probability.
    if metric == "bacc":
        n_pos = int(np.sum(yt))
        min_c = min(n_pos, n_data - n_pos)
        if min_c == 0 or (1.0 - min_c / n_data) ** n_size > 1e-6:
            return None

    out_f1 = np.empty(n_iter, dtype=np.float64)
    out_bacc = np.empty(n_iter, dtype=np.float64)
    ret = ctypes.c_int64(0)

    if rng_fn is not None:
        out_prec = np.empty(n_iter, dtype=np.float64)
        out_rec = np.empty(n_iter, dtype=np.float64)
        out_mcc = np.empty(n_iter, dtype=np.float64)
        seed = int(np.random.randint(1, 2_147_483_647))
        status = rng_fn(
            yt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_data,
            yp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_data,
            out_f1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_iter,
            out_bacc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_iter,
            out_prec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_iter,
            out_rec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_iter,
            out_mcc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_iter,
            n_iter,
            n_size,
            seed,
            ctypes.byref(ret),
        )
        if status != 0 or ret.value != n_iter:
            return None
        score_map = {
            "f1": out_f1,
            "bacc": out_bacc,
            "precision": out_prec,
            "recall": out_rec,
            "mcc": out_mcc,
        }
        scores = score_map.get(metric)
        if scores is None:
            return None
        return _ci_from_scores(scores, alpha)

    idx = np.ascontiguousarray(
        np.random.randint(0, n_data, size=n_iter * n_size), dtype=np.int64
    )
    status = fn(
        yt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n_data,
        yp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n_data,
        idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        idx.size,
        out_f1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_iter,
        out_bacc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_iter,
        n_iter,
        n_size,
        ctypes.byref(ret),
    )
    if status != 0 or ret.value != n_iter:
        return None

    scores = out_f1 if metric == "f1" else out_bacc
    return _ci_from_scores(scores, alpha)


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


def bootstrap(
    y_true: list[int],
    y_pred: list[int],
    metric_fn: Callable[..., float],
    alpha: float = 0.95,
    n_iter: int = 1000,
    sample_prop=1.0,
) -> tuple[float, float]:
    """Perform bootstrap resampling to calculate confidence intervals for a metric.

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

    if metric_fn is balanced_accuracy_score:
        nytro_result = _try_nytro_bootstrap(
            y_true=y_true,
            y_pred=y_pred,
            alpha=alpha,
            n_iter=n_iter,
            sample_prop=sample_prop,
            metric="bacc",
        )
        if nytro_result is not None:
            return nytro_result
    elif metric_fn is sklearn_f1_score:
        nytro_result = _try_nytro_bootstrap(
            y_true=y_true,
            y_pred=y_pred,
            alpha=alpha,
            n_iter=n_iter,
            sample_prop=sample_prop,
            metric="f1",
        )
        if nytro_result is not None:
            return nytro_result

    # Combine the true values and predictions into paired data points.
    data = list(zip(y_true, y_pred))

    # Determine the sample size for each bootstrap iteration.
    n_size = int(len(data) * sample_prop)

    # Run bootstrap.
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
    return _ci_from_scores(scores, alpha)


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
        nytro_result = None
        if average == "binary" and pos_label == 1:
            nytro_result = _try_nytro_bootstrap(
                y_true=y_true,
                y_pred=y_pred,
                alpha=alpha,
                n_iter=n_iter,
                sample_prop=sample_prop,
                metric="f1",
            )
        if nytro_result is not None:
            _, ci = nytro_result
        else:
            _, ci = bootstrap(
                y_true=y_true,
                y_pred=y_pred,
                metric_fn=f1_fn,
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
