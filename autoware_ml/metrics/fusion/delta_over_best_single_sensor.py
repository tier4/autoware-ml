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

"""Delta of a fused model over its best single-sensor model, slice by slice.

The benefit of sensor fusion is what the fused model scores above the best model that reads
one sensor alone::

    delta(slice) = score_fused(slice) - best over single-sensor models m of score_m(slice)

The best single-sensor model is chosen per slice, since the LiDAR model may lead in one slice
and the camera model in another. Every run is evaluated with the same metric suites, so a
metric log name names one slice (filter, range window, class) in all of them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from autoware_ml.metrics.fusion.run_scores import (
    NotCompared,
    RunScores,
    comparison_gap,
    match_names,
    select_names,
)

# Display name of the fused run in the reasons of the metrics left out.
_FUSED_RUN_NAME = "the fused model"


class SliceDelta(BaseModel):
    """
    The fused model against the best single-sensor model on one metric of one slice.

    Attributes:
      name: Log name of the metric, which names its slice.
      fused: Value of the fused model.
      best_single_sensor: Value of the best single-sensor model on this metric.
      best_single_sensor_model: Name of that model. The first one given wins a tie.
      delta: ``fused - best_single_sensor``, in the unit of the metric.
      fused_is_better: Whether the fused model is strictly better: a positive delta, or a
        negative one for a metric where lower is better.
      above_noise_floor: Whether the size of the delta exceeds the noise floor.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    name: str
    fused: float
    best_single_sensor: float
    best_single_sensor_model: str
    delta: float
    fused_is_better: bool
    above_noise_floor: bool


class DeltaOverBestSingleSensor(BaseModel):
    """
    The delta of a fused model over its best single-sensor model on every compared metric.

    Attributes:
      slices: One entry per compared metric, in the order the runs first report them, the
        fused run first.
      not_compared: The selected metrics left out, each with its reason.
      noise_floor: The noise floor the deltas were held against.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    slices: tuple[SliceDelta, ...]
    not_compared: tuple[NotCompared, ...]
    noise_floor: float

    def to_markdown(self) -> str:
        """
        Render the result in Markdown: a table with one row per compared metric, then the noise
        floor and the metrics left out with their reasons.

        Returns:
          str: The table and the lines below it.
        """
        lines = [
            "| Metric | Fused | Best single sensor | Best single-sensor model | Delta "
            "| Fused is better | Above noise floor |",
            "| --- | ---: | ---: | --- | ---: | --- | --- |",
        ]
        for slice_delta in self.slices:
            lines.append(
                f"| {slice_delta.name} | {slice_delta.fused:.4f} "
                f"| {slice_delta.best_single_sensor:.4f} "
                f"| {slice_delta.best_single_sensor_model} | {slice_delta.delta:+.4f} "
                f"| {'yes' if slice_delta.fused_is_better else 'no'} "
                f"| {'yes' if slice_delta.above_noise_floor else 'no'} |"
            )
        lines += ["", f"Noise floor: {self.noise_floor:.4f}"]
        if self.not_compared:
            lines += ["", "Not compared:", ""]
            lines += [f"- {item.name}: {item.reason}" for item in self.not_compared]
        return "\n".join(lines)


def delta_over_best_single_sensor(
    fused: RunScores,
    single_sensor: Mapping[str, RunScores],
    *,
    names: Sequence[str],
    lower_is_better: Sequence[str],
    noise_floor: float = 0.0,
) -> DeltaOverBestSingleSensor:
    """
    Compare a fused model with its best single-sensor model on every selected metric.

    A delta is only about the modality when the single-sensor models are the fused model with
    one sensor branch removed, trained on the same data with the same schedule. Otherwise it
    mixes the modality with the architecture.

    Args:
      fused: Scores of the fused model.
      single_sensor: Model name to the scores of each single-sensor model, for example
        ``{"lidar": ..., "camera": ...}``. No model may be named "the fused model", the name
        the fused run has in the reasons of the metrics left out.
      names: Shell-style patterns selecting the metric names to compare, matched as in
        :func:`~autoware_ml.metrics.fusion.run_scores.select_names` against the names any
        run reports, for example ``["*"]`` for every metric.
      lower_is_better: Shell-style patterns of the metric names where a lower value is
        better, such as a calibration error, or an empty list when every selected metric is
        higher is better. The best single-sensor model of these is the one with the lowest
        value. Every other metric counts as higher is better. Each pattern has to match a
        selected name. There is no default, so the direction of every metric is a choice of
        the caller: the metric suites also log errors, such as ``ece`` and ``mATE_*``.
      noise_floor: Size a delta has to exceed to count as above the noise, in the unit of the
        compared metrics: the difference two evaluations of one unchanged setup show.

    Returns:
      DeltaOverBestSingleSensor: The delta of every compared metric and the metrics left out.

    Raises:
      ValueError: If no single-sensor model is given, a single-sensor model has the name of
        the fused run, the noise floor is negative or not finite, or a pattern matches no
        metric name.
    """
    if not single_sensor:
        raise ValueError("A delta over the best single sensor needs a single-sensor model.")
    if _FUSED_RUN_NAME in single_sensor:
        raise ValueError(f"A single-sensor model must not be named {_FUSED_RUN_NAME!r}.")
    if not math.isfinite(noise_floor) or noise_floor < 0.0:
        raise ValueError(f"noise_floor must be finite and not negative, got {noise_floor}.")

    runs: dict[str, RunScores] = {_FUSED_RUN_NAME: fused, **single_sensor}
    slices: list[SliceDelta] = []
    not_compared: list[NotCompared] = []
    selected = select_names(runs, names)
    lower_names = set(match_names(selected, lower_is_better, "lower_is_better"))
    for name in selected:
        gap = comparison_gap(name, runs)
        if gap is not None:
            not_compared.append(NotCompared(name=name, reason=gap))
            continue
        lower = name in lower_names
        values = {model: float(scores[name]) for model, scores in single_sensor.items()}
        # min and max return the first of equal values, so the first model given wins a tie.
        pick_best = min if lower else max
        best_model = pick_best(values, key=values.__getitem__)
        best = values[best_model]
        delta = float(fused[name]) - best
        slices.append(
            SliceDelta(
                name=name,
                fused=float(fused[name]),
                best_single_sensor=best,
                best_single_sensor_model=best_model,
                delta=delta,
                fused_is_better=delta < 0.0 if lower else delta > 0.0,
                above_noise_floor=abs(delta) > noise_floor,
            )
        )
    return DeltaOverBestSingleSensor(
        slices=tuple(slices), not_compared=tuple(not_compared), noise_floor=float(noise_floor)
    )
