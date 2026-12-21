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

"""Sensitivity of a fused model to a calibration error or a time offset between its sensors.

One set of weights is evaluated on clean inputs and with one perturbation applied at growing
magnitudes, for example the camera extrinsics rotated by 0.2, 0.5, 1 and 2 degrees, or the
camera images served 100, 200 and 300 ms late. The drop of a metric at a magnitude is how much
worse it scores than on clean inputs::

    drop(level) = score_clean - score(level)    for a metric where higher is better
    drop(level) = score(level) - score_clean    for a metric where lower is better

The tolerated level of a metric is the largest magnitude up to which every tested magnitude
keeps the drop within the allowed one, the tolerance envelope of that perturbation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, computed_field

from autoware_ml.metrics.fusion.run_scores import (
    NotCompared,
    RunScores,
    comparison_gap,
    match_names,
    select_names,
)

# Display name of the unperturbed run in the reasons of the metrics left out.
_CLEAN_RUN_NAME = "the clean run"


class SensitivityPoint(BaseModel):
    """
    One metric at one magnitude of the perturbation.

    Attributes:
      level: Magnitude of the perturbation, in the unit of the result.
      score: Metric value at this magnitude.
      drop: How much worse the metric is than on clean inputs, positive when worse, in the
        unit of the metric.
      within_tolerance: Whether the drop is at most the allowed drop.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    level: float
    score: float
    drop: float
    within_tolerance: bool


class SensitivityCurve(BaseModel):
    """
    One metric over every tested magnitude.

    Attributes:
      name: Log name of the metric.
      clean: Metric value on clean inputs.
      points: The metric at every magnitude, from the smallest to the largest.
      tolerated_level: Largest magnitude up to which every tested magnitude is within the
        tolerance, 0.0 when the smallest one already is not.
      tolerance_is_lower_bound: Whether every tested magnitude is within the tolerance, so the
        model may tolerate more than the largest magnitude tested.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    name: str
    clean: float
    points: tuple[SensitivityPoint, ...]
    tolerated_level: float
    tolerance_is_lower_bound: bool


class PerturbationSensitivity(BaseModel):
    """
    Sensitivity of every compared metric to one perturbation.

    Attributes:
      perturbation: What was perturbed, for example "camera extrinsics rotation".
      unit: Unit of the magnitudes, for example "deg", "m" or "ms".
      levels: The tested magnitudes, from the smallest to the largest.
      max_drop: The largest drop that is still within the tolerance, in the unit of the
        compared metrics.
      curves: One curve per compared metric.
      not_compared: Metrics left out, with the reason.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    perturbation: str
    unit: str
    levels: tuple[float, ...]
    max_drop: float
    curves: tuple[SensitivityCurve, ...]
    not_compared: tuple[NotCompared, ...]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tolerated_level(self) -> float | None:
        """
        Largest magnitude every compared metric tolerates: the smallest tolerated level over
        the curves, None when no metric was compared. When every curve passed every tested
        magnitude it is a lower bound, as the curves' levels are.
        """
        if not self.curves:
            return None
        return min(curve.tolerated_level for curve in self.curves)

    def to_markdown(self) -> str:
        """
        Render the result in Markdown: a table with one row per compared metric and the drop
        at every magnitude, then the allowed drop, the tolerated level over all metrics and the
        metrics left out with their reasons.

        Returns:
          str: The table and the lines below it.
        """
        level_headers = " | ".join(f"Drop at {level:g} {self.unit}" for level in self.levels)
        lines = [
            f"| Metric | Clean | {level_headers} | Tolerated level ({self.unit}) |",
            "| --- | ---: | " + "---: | " * len(self.levels) + "---: |",
        ]
        for curve in self.curves:
            drops = " | ".join(
                f"{point.drop:+.4f}" + ("" if point.within_tolerance else " (over)")
                for point in curve.points
            )
            bound = " or more" if curve.tolerance_is_lower_bound else ""
            lines.append(
                f"| {curve.name} | {curve.clean:.4f} | {drops} | {curve.tolerated_level:g}{bound} |"
            )
        lines += ["", f"Perturbation: {self.perturbation}. Allowed drop: {self.max_drop:.4f}."]
        if self.tolerated_level is not None:
            lower_bound = all(curve.tolerance_is_lower_bound for curve in self.curves)
            level = f"{self.tolerated_level:g} {self.unit}" + (" or more" if lower_bound else "")
            lines.append(f"Tolerated by every compared metric: {level}.")
        if self.not_compared:
            lines += ["", "Not compared:", ""]
            lines += [f"- {item.name}: {item.reason}" for item in self.not_compared]
        return "\n".join(lines)


def perturbation_sensitivity(
    clean: RunScores,
    perturbed: Mapping[float, RunScores],
    *,
    perturbation: str,
    unit: str,
    names: Sequence[str],
    lower_is_better: Sequence[str],
    max_drop: float,
) -> PerturbationSensitivity:
    """
    Measure how every selected metric drops as one perturbation grows.

    Every run evaluates the same weights on the same split, differing only in the magnitude of
    one perturbation, applied one kind at a time: a rotation and a shift of the extrinsics are
    two results, not one.

    Args:
      clean: Scores on unperturbed inputs.
      perturbed: Magnitude of the perturbation to the scores at that magnitude. The
        magnitudes may come in any order and are sorted.
      perturbation: What was perturbed, recorded with the result.
      unit: Unit of the magnitudes, recorded with the result.
      names: Shell-style patterns selecting the metric names to compare, matched as in
        :func:`~autoware_ml.metrics.fusion.run_scores.select_names` against the names any
        run reports, for example ``["*"]`` for every metric.
      lower_is_better: Shell-style patterns of the metric names where a lower value is
        better, such as a calibration error, or an empty list when every selected metric is
        higher is better. Each pattern has to match a selected name.
      max_drop: The largest drop that is still within the tolerance, in the unit of the
        compared metrics: a requirement, or at least the difference two evaluations of one
        unchanged setup show, so that noise alone does not end the envelope.

    Returns:
      PerturbationSensitivity: The curve of every compared metric and the metrics left out.

    Raises:
      ValueError: If no magnitude is given, a magnitude is not finite or not positive, two
        magnitudes print the same in the unit, the allowed drop is negative or not finite, or
        a pattern matches no metric name.
    """
    if not perturbed:
        raise ValueError("A sensitivity needs at least one perturbed run.")
    for level in perturbed:
        if not math.isfinite(level) or level <= 0.0:
            raise ValueError(
                f"Every magnitude must be finite and positive, the clean run is magnitude 0; "
                f"got {level}."
            )
    if not math.isfinite(max_drop) or max_drop < 0.0:
        raise ValueError(f"max_drop must be finite and not negative, got {max_drop}.")
    # A NumPy or pandas value would make the comparisons NumPy booleans, which the strict
    # models refuse.
    max_drop = float(max_drop)

    levels = tuple(sorted(float(level) for level in perturbed))
    runs: dict[str, RunScores] = {_CLEAN_RUN_NAME: clean}
    for level in levels:
        run_name = f"the run at {level:g} {unit}"
        if run_name in runs:
            raise ValueError(
                f"Two magnitudes both print as {level:g} {unit}, so their runs could not be told "
                "apart in the reasons and the table."
            )
        runs[run_name] = perturbed[level]

    curves: list[SensitivityCurve] = []
    not_compared: list[NotCompared] = []
    selected = select_names(runs, names)
    lower_names = set(match_names(selected, lower_is_better, "lower_is_better"))
    for name in selected:
        gap = comparison_gap(name, runs)
        if gap is not None:
            not_compared.append(NotCompared(name=name, reason=gap))
            continue
        lower = name in lower_names
        clean_score = float(clean[name])
        points = []
        for level in levels:
            score = float(perturbed[level][name])
            drop = score - clean_score if lower else clean_score - score
            points.append(
                SensitivityPoint(
                    level=level, score=score, drop=drop, within_tolerance=drop <= max_drop
                )
            )
        tolerated = 0.0
        for point in points:
            if not point.within_tolerance:
                break
            tolerated = point.level
        curves.append(
            SensitivityCurve(
                name=name,
                clean=clean_score,
                points=tuple(points),
                tolerated_level=tolerated,
                tolerance_is_lower_bound=all(point.within_tolerance for point in points),
            )
        )
    return PerturbationSensitivity(
        perturbation=perturbation,
        unit=unit,
        levels=levels,
        max_drop=max_drop,
        curves=tuple(curves),
        not_compared=tuple(not_compared),
    )
