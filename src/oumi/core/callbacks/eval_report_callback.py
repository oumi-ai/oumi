# Copyright 2026 - Oumi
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

"""A callback that reports evaluation metrics and can stop training early."""

from collections.abc import Callable

import transformers

from oumi.core.callbacks.base_trainer_callback import BaseTrainerCallback
from oumi.core.configs import TrainingParams


class EvalReportCallback(BaseTrainerCallback):
    """Trainer callback that stops training if a function says so after an evaluation.

    Evaluations after the last training step are not reported.
    """

    def __init__(self, report_fn: Callable[[dict[str, float], int], bool]):
        """Initializes the EvalReportCallback.

        Args:
            report_fn: Function that takes the evaluation metrics and the training step,
                and returns whether to stop training.
        """
        self._report_fn = report_fn

    def on_evaluate(
        self,
        args: transformers.TrainingArguments | TrainingParams,
        state: transformers.TrainerState | None = None,
        control: transformers.TrainerControl | None = None,
        **kwargs,
    ):
        """Event called after an evaluation phase."""
        if state is None or control is None or control.should_training_stop:
            return
        control.should_training_stop = self._report_fn(
            kwargs["metrics"], state.global_step
        )
