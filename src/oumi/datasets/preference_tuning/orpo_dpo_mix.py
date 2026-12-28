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

from typing_extensions import override

from oumi.core.datasets import BaseDpoDataset
from oumi.core.registry import register_dataset


@register_dataset("mlabonne/orpo-dpo-mix-40k")
class OrpoDpoMix40kDataset(BaseDpoDataset):
    """Preprocess the ORPO dataset for DPO.

    A dataset designed for ORPO (Offline Reinforcement Learning for Preference
    Optimization) or DPO (Direct Preference Optimization) training.

    This dataset is a combination of high-quality DPO datasets, including:
    - Capybara-Preferences
    - distilabel-intel-orca-dpo-pairs
    - ultrafeedback-binarized-preferences-cleaned
    - distilabel-math-preference-dpo
    - toxic-dpo-v0.2
    - prm_dpo_pairs_cleaned
    - truthy-dpo-v0.1

    Rule-based filtering was applied to remove 'gptisms' in the chosen answers.

    Data Fields:
        - source: string
        - chosen: list of dictionaries with 'content' and 'role' fields, holding the
          whole conversation (including the prompt)
        - rejected: same as chosen; only the last message differs
        - prompt: string, the first user message
        - question: string

    See Also:
        For more information on how to use this dataset, refer to:
        - Blog post: https://huggingface.co/blog/mlabonne/orpo-llama-3
        - Huggingface hub: https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k
    """

    default_dataset = "mlabonne/orpo-dpo-mix-40k"

    @override
    def transform_preference(self, samples: dict) -> dict:
        """Split the conversations into a shared prompt and the final responses."""
        chosen = list(samples["chosen"])
        rejected = list(samples["rejected"])
        return {
            "prompt": chosen[:-1],
            "chosen": chosen[-1:],
            "rejected": rejected[-1:],
        }
