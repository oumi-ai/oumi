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

"""Analyzer implementations and result models.

This module contains concrete analyzer implementations that inherit from
the base analyzer classes and return typed result models. Each analyzer
file contains both the analyzer class and its result model for better cohesion.
"""

from oumi.analyze.analyzers.ifd import IfdAnalyzer, IfdAnalyzerConfig, IfdMetrics
from oumi.analyze.analyzers.length import (
    LengthAnalyzer,
    LengthAnalyzerConfig,
    LengthMetrics,
    Tokenizer,
)
from oumi.analyze.analyzers.near_duplicates import (
    NearDuplicateAnalyzer,
    NearDuplicateMetrics,
)
from oumi.analyze.analyzers.quality import DataQualityAnalyzer, DataQualityMetrics
from oumi.analyze.analyzers.turn_stats import TurnStatsAnalyzer, TurnStatsMetrics

__all__ = [
    "IfdAnalyzer",
    "IfdAnalyzerConfig",
    "IfdMetrics",
    "LengthAnalyzer",
    "LengthAnalyzerConfig",
    "LengthMetrics",
    "NearDuplicateAnalyzer",
    "NearDuplicateMetrics",
    "Tokenizer",
    "TurnStatsAnalyzer",
    "TurnStatsMetrics",
    "DataQualityAnalyzer",
    "DataQualityMetrics",
]
