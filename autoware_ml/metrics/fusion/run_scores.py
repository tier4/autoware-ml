# Copyright 2026 TIER IV, Inc.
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

"""Metric values of one evaluation run, as the fusion comparisons read them.

A fusion metric is not computed inside one run. It compares the results of several: a fused
model against its single-sensor models, or one model under several input conditions. Each run
enters as a mapping from metric log name to value, the names
:meth:`~autoware_ml.metrics.report.MetricReport.to_log_dict` renders and the experiment tracker
stores, for example ``test/det3d/region_road/mAP_0m_50m``. A name already carries its slice (the
filter, the range window, the class), so comparing name by name is comparing slice by slice.
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

# Metric log name to value of one evaluation run.
RunScores = Mapping[str, float]


class NotCompared(BaseModel):
    """
    A metric a comparison left out, with the reason.

    Attributes:
      name: Log name of the metric.
      reason: Why it was not compared, naming the run that lacks a usable value.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    name: str
    reason: str


def select_names(scores: RunScores, patterns: Sequence[str]) -> tuple[str, ...]:
    """
    The metric names of a run that match at least one pattern, in the order of the run.

    Args:
      scores: The run whose names are selected.
      patterns: Shell-style patterns, matched case-sensitively against the whole name, for
        example ``test/det3d/mAP*``.

    Returns:
      tuple[str, ...]: The selected names.
    """
    return tuple(
        name for name in scores if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
    )


def comparison_gap(name: str, runs: Mapping[str, RunScores]) -> str | None:
    """
    Why a metric cannot be compared across runs.

    A comparison needs a finite value from every run: a run that does not report the metric
    would silently change which run is the best one, and a NaN (a slice without ground truth)
    compares as neither larger nor smaller.

    Args:
      name: Log name of the metric.
      runs: Display name of every run to its scores.

    Returns:
      str | None: The reason naming the first run without a usable value, None when every
      run has one.
    """
    for run_name, scores in runs.items():
        if name not in scores:
            return f"not reported by {run_name}"
    for run_name, scores in runs.items():
        if not math.isfinite(scores[name]):
            return f"not finite in {run_name}"
    return None
