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

import pytest
import torch
import transformers

from oumi.core.callbacks.eval_report_callback import EvalReportCallback


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, x, labels=None):
        logits = self.linear(x)
        return {"loss": ((logits - labels) ** 2).mean(), "logits": logits}


@pytest.mark.parametrize(
    "stop_at,expected_reports,expected_steps",
    [(4, [2, 4], 4), (None, [2, 4], 6)],
    ids=["stopped", "completed"],
)
def test_callback_with_trainer(stop_at, expected_reports, expected_steps, tmp_path):
    reports = []

    def report_fn(metrics, step):
        assert "eval_loss" in metrics
        reports.append(step)
        return step == stop_at

    dataset = [{"x": torch.ones(1), "labels": torch.ones(1)}] * 4
    trainer = transformers.Trainer(
        model=_TinyModel(),
        args=transformers.TrainingArguments(
            output_dir=str(tmp_path),
            max_steps=6,
            eval_strategy="steps",
            eval_steps=2,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
        ),
        train_dataset=dataset,  # type: ignore
        eval_dataset=dataset,  # type: ignore
        callbacks=[EvalReportCallback(report_fn)],
    )
    trainer.train()
    # Tuning evaluates once more after training, which must not be reported.
    trainer.evaluate()

    assert trainer.state.global_step == expected_steps
    assert reports == expected_reports
