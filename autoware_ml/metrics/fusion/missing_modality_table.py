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

"""Missing-modality table of a fused model.

One set of weights is evaluated with both sensors, with the LiDAR alone and with the cameras
alone. The input of the absent sensor is masked at test time and nothing is retrained. The
score with the LiDAR alone shows what the cameras contribute, the score with the cameras alone
whether the model survives a LiDAR outage.

A model that never saw a missing sensor in training usually collapses without its LiDAR, one
trained with modality dropout keeps a usable score. The two are not comparable, so the table
records which of them it describes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict

from autoware_ml.metrics.fusion.run_scores import (
    NotCompared,
    RunScores,
    comparison_gap,
    select_names,
)

# Display names of the three sensor states every table holds.
_BOTH = "both sensors"
_LIDAR_ONLY = "LiDAR only"
_CAMERA_ONLY = "cameras only"
# Number of fixed sensor states the mean averages: both sensors, LiDAR only, cameras only.
_NUM_SENSOR_STATES = 3


class SensorStateScore(BaseModel):
    """
    One metric with part of the sensor input missing, against the score with both sensors.

    Attributes:
      state: Name of the sensor state, for example ``LiDAR only``.
      score: Value of the metric in this state.
      drop: ``score - both``, a plain difference: negative when the missing input costs
        score on a metric where higher is better, positive when it raises an error metric.
      retained: ``score / both``, the share of the score with both sensors that is kept on a
        metric where higher is better; above 1 on an error metric means the error grew. NaN
        when the score with both sensors is zero.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    state: str
    score: float
    drop: float
    retained: float


class MissingModalityRow(BaseModel):
    """
    One metric over the sensor states.

    Attributes:
      name: Log name of the metric, which names its slice.
      both: Value with both sensors.
      lidar_only: The metric with the camera input missing.
      camera_only: The metric with the LiDAR input missing.
      variants: The metric in every further state, part of a sensor missing, in the order
        given.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    name: str
    both: float
    lidar_only: SensorStateScore
    camera_only: SensorStateScore
    variants: tuple[SensorStateScore, ...]

    @property
    def camera_contribution(self) -> float:
        """
        The score with both sensors minus the one with LiDAR alone, a plain difference.

        It is what the cameras add on a metric where higher is better; on an error metric a
        negative value means the cameras lower the error.
        """
        return self.both - self.lidar_only.score

    @property
    def lidar_contribution(self) -> float:
        """
        The score with both sensors minus the one with cameras alone, a plain difference.

        It is what the LiDAR adds on a metric where higher is better; on an error metric a
        negative value means the LiDAR lowers the error.
        """
        return self.both - self.camera_only.score

    @property
    def sensor_state_mean(self) -> float:
        """Mean of the score with both sensors, with LiDAR alone and with cameras alone."""
        return (self.both + self.lidar_only.score + self.camera_only.score) / _NUM_SENSOR_STATES


class MissingModalityTable(BaseModel):
    """
    The missing-modality table of one set of weights.

    Attributes:
      rows: One row per compared metric, in the order the run with both sensors reports them.
      variant_states: Names of the further sensor states of every row, in the order given.
      trained_with_modality_dropout: Whether the weights saw missing sensors in training.
      not_compared: The selected metrics left out, each with its reason.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    rows: tuple[MissingModalityRow, ...]
    variant_states: tuple[str, ...]
    trained_with_modality_dropout: bool
    not_compared: tuple[NotCompared, ...]

    def to_markdown(self) -> str:
        """
        Render the table in Markdown, one row per metric and one column per sensor state.

        Returns:
          str: A line stating the training, then the table, then the metrics left out with
          their reasons, if any. Every missing-sensor column holds the score and, in
          brackets, the share of the score with both sensors kept, or ``n/a`` where that
          share is NaN.
        """
        states = (_LIDAR_ONLY, _CAMERA_ONLY, *self.variant_states)
        lines = [
            "Trained with modality dropout: "
            f"{'yes' if self.trained_with_modality_dropout else 'no'}",
            "",
            f"| Metric | {_BOTH} | " + " | ".join(states) + " | Mean of fixed states |",
            "| --- |" + " ---: |" * (len(states) + 2),
        ]
        for row in self.rows:
            cells = " | ".join(
                f"{state.score:.4f} ({_share(state.retained)})"
                for state in (row.lidar_only, row.camera_only, *row.variants)
            )
            lines.append(f"| {row.name} | {row.both:.4f} | {cells} | {row.sensor_state_mean:.4f} |")
        if self.not_compared:
            lines += ["", "Not compared:", ""]
            lines += [f"- {item.name}: {item.reason}" for item in self.not_compared]
        return "\n".join(lines)


def _share(retained: float) -> str:
    """A retained share as a percentage, or ``n/a`` when there is none."""
    return "n/a" if math.isnan(retained) else f"{retained:.1%}"


def _state_score(state: str, score: float, both: float) -> SensorStateScore:
    """One sensor state of one metric against the score with both sensors."""
    return SensorStateScore(
        state=state,
        score=score,
        drop=score - both,
        retained=score / both if both != 0.0 else math.nan,
    )


def missing_modality_table(
    both: RunScores,
    lidar_only: RunScores,
    camera_only: RunScores,
    *,
    trained_with_modality_dropout: bool,
    variants: Mapping[str, RunScores] = MappingProxyType({}),
    names: Sequence[str],
) -> MissingModalityTable:
    """
    Build the missing-modality table of one set of weights.

    Every run evaluates the same weights on the same split, differing only in which sensor
    input is masked. Every derived value is a plain difference, ratio or mean, which reads as
    a cost, a share kept or a contribution on a metric where higher is better. On an error
    metric, such as ``ece`` or ``mATE_*``, the signs flip, so give those metrics a table of
    their own.

    Args:
      both: Scores with both sensors.
      lidar_only: Scores with the camera input masked.
      camera_only: Scores with the LiDAR input masked.
      trained_with_modality_dropout: Whether the weights were trained with sensors masked
        at random. It decides how the table reads and is recorded with it.
      variants: State name to the scores of further states with part of a sensor missing,
        for example one camera masked.
      names: Shell-style patterns selecting the metric names of the table, matched as in
        :func:`~autoware_ml.metrics.fusion.run_scores.select_names` against the names any
        run reports, for example ``["test/det3d/mAP*"]``. ``["*"]`` also selects the error
        metrics the suites log.

    Returns:
      MissingModalityTable: One row per compared metric and the metrics left out.

    Raises:
      ValueError: If a variant carries the name of one of the three fixed sensor states, no
        pattern is given, or a pattern matches no metric name.
    """
    reserved = sorted({_BOTH, _LIDAR_ONLY, _CAMERA_ONLY} & set(variants))
    if reserved:
        raise ValueError(
            f"The variant name(s) {reserved} are the fixed sensor states of the table, "
            "give the variants other names."
        )

    runs: dict[str, RunScores] = {
        f"the run with {_BOTH}": both,
        f"the run with {_LIDAR_ONLY}": lidar_only,
        f"the run with {_CAMERA_ONLY}": camera_only,
        **{f"the run with {state}": scores for state, scores in variants.items()},
    }
    rows: list[MissingModalityRow] = []
    not_compared: list[NotCompared] = []
    for name in select_names(runs, names):
        gap = comparison_gap(name, runs)
        if gap is not None:
            not_compared.append(NotCompared(name=name, reason=gap))
            continue
        both_score = float(both[name])
        rows.append(
            MissingModalityRow(
                name=name,
                both=both_score,
                lidar_only=_state_score(_LIDAR_ONLY, float(lidar_only[name]), both_score),
                camera_only=_state_score(_CAMERA_ONLY, float(camera_only[name]), both_score),
                variants=tuple(
                    _state_score(state, float(scores[name]), both_score)
                    for state, scores in variants.items()
                ),
            )
        )
    return MissingModalityTable(
        rows=tuple(rows),
        variant_states=tuple(variants),
        trained_with_modality_dropout=trained_with_modality_dropout,
        not_compared=tuple(not_compared),
    )
