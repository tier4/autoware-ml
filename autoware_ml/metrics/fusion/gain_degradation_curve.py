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

"""Gain of a fused model over a single-sensor model while one sensor is degraded in steps.

One sensor is degraded level by level, for example the LiDAR points thinned out more and more,
and the fused model and the single-sensor model that reads this sensor are both evaluated at
every level::

    gain(level) = score_fused(level) - score_single_sensor(level)

The first level of the curve shows how much fusion adds to a healthy sensor, the last one how
much the other sensor makes up for when this one fails.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from autoware_ml.metrics.fusion.run_scores import (
    NotCompared,
    RunScores,
    comparison_gap,
    select_names,
)

# A curve needs the clean level and at least one degraded level.
_MIN_NUM_LEVELS = 2


class CurvePoint(BaseModel):
    """
    Both models on one metric at one degradation level.

    Attributes:
      level: Label of the degradation level.
      fused: Value of the fused model.
      single_sensor: Value of the single-sensor model.
      gain: ``fused - single_sensor``, in the unit of the metric.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    level: str
    fused: float
    single_sensor: float
    gain: float


class GainCurve(BaseModel):
    """
    The gain of the fused model on one metric over the degradation levels.

    Attributes:
      name: Log name of the metric, which names its slice.
      points: One point per level, from the clean level to the most degraded one.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    name: str
    points: tuple[CurvePoint, ...]

    @property
    def gain_change(self) -> float:
        """Gain at the most degraded level minus the gain at the clean level."""
        return self.points[-1].gain - self.points[0].gain


class GainDegradationCurves(BaseModel):
    """
    The gain-versus-degradation curve of every compared metric.

    Attributes:
      levels: Labels of the degradation levels, from clean to most degraded.
      curves: One curve per compared metric, in the order the fused run of the first level
        reports them.
      not_compared: The selected metrics left out, each with its reason, in the order the runs
        first report them.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    levels: tuple[str, ...]
    curves: tuple[GainCurve, ...]
    not_compared: tuple[NotCompared, ...]

    def to_markdown(self) -> str:
        """
        Render the gains as a Markdown table, one row per metric and one column per level.

        Returns:
          str: The table, the last column being the change of the gain from the first to the
          last level, followed by the metrics left out with their reasons, if any.
        """
        lines = [
            "| Metric | " + " | ".join(f"Gain at {level}" for level in self.levels) + " | Change |",
            "| --- |" + " ---: |" * (len(self.levels) + 1),
        ]
        for curve in self.curves:
            gains = " | ".join(f"{point.gain:+.4f}" for point in curve.points)
            lines.append(f"| {curve.name} | {gains} | {curve.gain_change:+.4f} |")
        if self.not_compared:
            lines += ["", "Not compared:", ""]
            lines += [f"- {item.name}: {item.reason}" for item in self.not_compared]
        return "\n".join(lines)


def gain_degradation_curve(
    fused: Mapping[str, RunScores],
    single_sensor: Mapping[str, RunScores],
    *,
    names: Sequence[str],
) -> GainDegradationCurves:
    """
    Compare a fused model with a single-sensor model at every level of a degradation.

    Both models read the degraded sensor, and both mappings list the same levels in the same
    order, from the clean input to the most degraded one. The gain is the plain
    difference: for a metric where lower is better a negative gain favours the fused model.

    Args:
      fused: Level label to the scores of the fused model at this level.
      single_sensor: Level label to the scores of the single-sensor model at this level.
      names: Shell-style patterns selecting the metric names to compare, matched as in
        :func:`~autoware_ml.metrics.fusion.run_scores.select_names` against the names any
        run reports, for example ``["*"]`` for every metric.

    Returns:
      GainDegradationCurves: The curve of every compared metric and the metrics left out.

    Raises:
      ValueError: If fewer than two levels are given, the two models do not list the same
        levels in the same order, no pattern is given, or a pattern matches no metric name.
    """
    levels = tuple(fused)
    if levels != tuple(single_sensor):
        raise ValueError(
            "The fused and the single-sensor model must list the same degradation levels in "
            f"the same order, got {list(levels)} and {list(single_sensor)}."
        )
    if len(levels) < _MIN_NUM_LEVELS:
        raise ValueError(
            f"A degradation curve needs the clean level and at least one degraded level, "
            f"got {list(levels)}."
        )

    runs: dict[str, RunScores] = {}
    for level in levels:
        runs[f"the fused model at {level}"] = fused[level]
        runs[f"the single-sensor model at {level}"] = single_sensor[level]
    curves: list[GainCurve] = []
    not_compared: list[NotCompared] = []
    for name in select_names(runs, names):
        gap = comparison_gap(name, runs)
        if gap is not None:
            not_compared.append(NotCompared(name=name, reason=gap))
            continue
        points = []
        for level in levels:
            fused_value = float(fused[level][name])
            single_sensor_value = float(single_sensor[level][name])
            points.append(
                CurvePoint(
                    level=level,
                    fused=fused_value,
                    single_sensor=single_sensor_value,
                    gain=fused_value - single_sensor_value,
                )
            )
        curves.append(GainCurve(name=name, points=tuple(points)))
    return GainDegradationCurves(
        levels=levels, curves=tuple(curves), not_compared=tuple(not_compared)
    )
