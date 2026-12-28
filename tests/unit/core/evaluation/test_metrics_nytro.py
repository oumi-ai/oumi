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

import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import f1_score as sklearn_f1_score

from oumi.core.evaluation import metrics
from oumi.core.evaluation.metrics import (
    _as_binary_i64,
    _ci_from_scores,
    _get_nytro_bootstrap_fns,
    _try_nytro_bootstrap,
    _verify_file_sha256,
    bootstrap,
    f1_score,
)


def test_ci_from_scores_clamps_to_unit_interval():
    mid, half_width = _ci_from_scores([-0.5, 0.5, 1.5], alpha=0.95)
    assert mid == pytest.approx(0.5)
    assert half_width == pytest.approx(0.5)


def test_as_binary_i64_accepts_binary_and_rejects_invalid():
    arr = _as_binary_i64([0, 1, 0, 1])
    assert arr is not None
    assert arr.dtype == np.int64
    assert arr.flags.c_contiguous

    bool_arr = _as_binary_i64([True, False, True])  # type: ignore[list-item]
    assert bool_arr is not None
    assert bool_arr.tolist() == [1, 0, 1]

    assert _as_binary_i64([0, 1, 2]) is None
    assert _as_binary_i64([0.0, 1.0]) is None  # type: ignore[list-item]
    assert _as_binary_i64([[0, 1]]) is None  # type: ignore[list-item]


def test_verify_file_sha256_valid_and_invalid(tmp_path):
    artifact = tmp_path / "artifact.bin"
    payload = b"nytro-test-bytes"
    artifact.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    assert _verify_file_sha256(artifact, tmp_path.resolve(), digest, "test") == (
        artifact.resolve()
    )

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _verify_file_sha256(artifact, tmp_path.resolve(), "0" * 64, "test")

    with pytest.raises(RuntimeError, match="Invalid SHA-256 digest"):
        _verify_file_sha256(artifact, tmp_path.resolve(), "not-a-digest", "test")

    with pytest.raises(FileNotFoundError):
        _verify_file_sha256(
            tmp_path / "missing.bin", tmp_path.resolve(), digest, "test"
        )


def test_get_nytro_bootstrap_fns_unset_returns_none(monkeypatch):
    monkeypatch.delenv(metrics._NYTRO_METRICS_ENV_VAR, raising=False)
    assert _get_nytro_bootstrap_fns() is None

    monkeypatch.setenv(metrics._NYTRO_METRICS_ENV_VAR, "   ")
    assert _get_nytro_bootstrap_fns() is None


def test_get_nytro_bootstrap_fns_rejects_bad_manifest_and_shared_lib(
    tmp_path, monkeypatch
):
    manifest_path = tmp_path / metrics._NYTRO_MANIFEST_NAME
    manifest_path.write_text(json.dumps({"schema": "wrong"}), encoding="utf-8")
    monkeypatch.setenv(metrics._NYTRO_METRICS_ENV_VAR, str(tmp_path))

    with pytest.raises(RuntimeError, match="Invalid Nytro manifest"):
        _get_nytro_bootstrap_fns()

    manifest_path.write_text(
        json.dumps(
            {
                "schema": "nytro.native_lib.v1",
                "module": "bootstrap_metrics",
                "shared_lib": "../escape.so",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Invalid Nytro shared_lib filename"):
        _get_nytro_bootstrap_fns()


def test_try_nytro_bootstrap_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv(metrics._NYTRO_METRICS_ENV_VAR, raising=False)
    assert (
        _try_nytro_bootstrap(
            y_true=[0, 1, 0, 1],
            y_pred=[0, 1, 1, 1],
            alpha=0.95,
            n_iter=10,
            sample_prop=1.0,
            metric="f1",
        )
        is None
    )


def test_try_nytro_bootstrap_guards_bacc_single_class_resamples():
    def _should_not_be_called(*args):
        raise AssertionError("kernel should not be invoked for single-class risk")

    with patch.object(
        metrics,
        "_get_nytro_bootstrap_fns",
        return_value=(_should_not_be_called, None),
    ):
        # Tiny dataset where P(single-class resample) >> 1e-6
        assert (
            _try_nytro_bootstrap(
                y_true=[1, 0, 0, 0],
                y_pred=[1, 0, 0, 0],
                alpha=0.95,
                n_iter=10,
                sample_prop=1.0,
                metric="bacc",
            )
            is None
        )
        # All-zero labels
        assert (
            _try_nytro_bootstrap(
                y_true=[0, 0, 0, 0],
                y_pred=[0, 0, 0, 0],
                alpha=0.95,
                n_iter=10,
                sample_prop=1.0,
                metric="bacc",
            )
            is None
        )


def test_try_nytro_bootstrap_handles_kernel_status_and_output():
    y_true = [0, 1] * 20
    y_pred = [0, 1] * 20

    def _fail_status(*args):
        return 1

    with patch.object(
        metrics, "_get_nytro_bootstrap_fns", return_value=(_fail_status, None)
    ):
        assert (
            _try_nytro_bootstrap(
                y_true=y_true,
                y_pred=y_pred,
                alpha=0.95,
                n_iter=5,
                sample_prop=1.0,
                metric="f1",
            )
            is None
        )

    def _ok_kernel(
        yt_ptr,
        yt_len,
        yp_ptr,
        yp_len,
        idx_ptr,
        idx_len,
        out_f1_ptr,
        out_f1_len,
        out_bacc_ptr,
        out_bacc_len,
        n_iter,
        n_size,
        ret_ptr,
    ):
        for i in range(n_iter):
            out_f1_ptr[i] = 0.8
            out_bacc_ptr[i] = 0.6
        ret_ptr._obj.value = n_iter
        return 0

    with patch.object(
        metrics, "_get_nytro_bootstrap_fns", return_value=(_ok_kernel, None)
    ):
        mid, half = _try_nytro_bootstrap(
            y_true=y_true,
            y_pred=y_pred,
            alpha=0.95,
            n_iter=5,
            sample_prop=1.0,
            metric="f1",
        ) or (-1.0, -1.0)
        assert mid == pytest.approx(0.8)
        assert half == pytest.approx(0.0)


def test_bootstrap_and_f1_score_fallback_when_env_unset(monkeypatch):
    monkeypatch.delenv(metrics._NYTRO_METRICS_ENV_VAR, raising=False)
    y_true = [1] * 10 + [0] * 10
    y_pred = [1] * 8 + [0] * 2 + [1] * 3 + [0] * 7

    np.random.seed(42)
    mid, half = bootstrap(
        y_true=y_true,
        y_pred=y_pred,
        metric_fn=balanced_accuracy_score,
        n_iter=50,
    )
    assert 0.0 <= mid <= 1.0
    assert half >= 0.0

    np.random.seed(42)
    f1_metric = f1_score(y_true, y_pred, average="binary", populate_ci=True, n_iter=50)
    assert f1_metric.value == pytest.approx(sklearn_f1_score(y_true, y_pred))
    assert f1_metric.ci is not None and f1_metric.ci >= 0.0
