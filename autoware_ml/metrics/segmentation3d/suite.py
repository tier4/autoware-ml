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

"""The 3D semantic segmentation confusion-matrix suite: a task state-engine.

``Segmentation3DConfusionMatrixMetricSuite`` accumulates one fixed-size confusion
matrix per (filter, range) bucket in a single stacked ``(F+1, R+1, C, C)``
``"sum"`` state, where slice ``[0, 0]`` is whole-scene, filter slices 1..F are the
configured evaluation filters (region / corridor / collision) and range slices 1..R the
radial windows, so memory never grows with the dataset and torchmetrics sums the
matrices across ranks exactly. The frame count comes from the base suite's counters.
Per-point filter membership is resolved at ``update`` from each segmentation frame's
metadata (where the ego pose lives), which is what lets a bounded matrix support the
filter axis at all. It knows nothing about which metrics run: it hands each a ``ConfusionState``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from autoware_ml.metrics.base import IDENTITY, Metric, MetricFilter, MetricRange, MetricSuite
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.class_groups import fold_confusion
from autoware_ml.metrics.eval_output import EvalOutput, MetricRequirements
from autoware_ml.metrics.segmentation3d.confusion import ConfusionState


class Segmentation3DConfusionMatrixMetricSuite(MetricSuite[ConfusionState]):
    """Confusion-matrix segmentation suite over (filter, range) buckets."""

    prefix = "seg3d"

    def __init__(
        self,
        components: list[Metric[ConfusionState]],
        num_classes: int,
        ignore_index: int = -1,
        class_names: tuple[str, ...] | None = None,
        ranges: tuple[MetricRange, ...] = (),
        class_table: Segmentation3DClassTable | None = None,
        grouped: bool = False,
        **kwargs: Any,
    ) -> None:
        """Register the stacked confusion state for every (filter, range) bucket.

        Args:
            components: Injected confusion-reading metrics, as in :class:`MetricSuite`.
            num_classes: Number ``C`` of trained classes, the matrix is ``C x C``.
            ignore_index: Target label excluded from the accumulation.
            class_names: Ordered class names of length ``C`` for metric keys, or ``None``.
            ranges: Radial windows every key is also emitted for.
            class_table: Behaviour groups of the classes of ``class_names``.
            grouped: Whether the accumulated matrix is folded onto the behaviour groups of
                ``class_table`` at compute.
            **kwargs: Forwarded to :class:`MetricSuite`.
        """
        super().__init__(components=components, ranges=ranges, **kwargs)
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = tuple(class_names) if class_names is not None else None
        if self.class_names is not None and len(self.class_names) != self.num_classes:
            # The state rejects this at compute, fail before the epoch runs instead.
            raise ValueError(
                f"class_names names {len(self.class_names)} classes, num_classes is "
                f"{self.num_classes}."
            )
        if class_table is not None and class_table.class_names != self.class_names:
            raise ValueError(
                f"class_table describes the classes {class_table.class_names}, class_names is "
                f"{self.class_names}."
            )
        if grouped and class_table is None:
            raise ValueError("grouped needs a class_table, it carries the behaviour groups.")
        self._group_lut, self._grouped_names = (
            (class_table.group_index, class_table.group_names) if grouped else (None, None)
        )

        # Distinct evaluation filters used by the components. Bucket 0 is the
        # unfiltered (whole-scene) slice, filter buckets follow in registration
        # order.
        self._register_component_filters()

        # One matrix per (filter, range) bucket. Accumulation always uses the
        # trained classes and the behaviour-group fold is a compute-time view, so
        # the synced state is identical with or without grouping.
        self.add_state(
            "confusion",
            default=torch.zeros(
                len(self._component_filters) + 1,
                len(self.ranges) + 1,
                num_classes,
                num_classes,
                dtype=torch.long,
            ),
            dist_reduce_fx="sum",
        )

    def requirements(self) -> MetricRequirements:
        """The segmentation frames, plus the frame metadata when a filter reads it.

        Returns:
            The requirements at this suite instance's stage.
        """
        return MetricRequirements(segmentation3d=True, frame_meta=self._filters_need_frame_meta())

    def _counts(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        indices = targets * self.num_classes + predictions
        counts = torch.bincount(indices, minlength=self.num_classes**2)
        return counts.reshape(self.num_classes, self.num_classes).long()

    def update(self, eval_output: EvalOutput) -> None:
        """Fold one batch of per-frame point predictions into the matrices.

        Args:
            eval_output: The typed eval output the model built for one batch.
        """
        output = eval_output.segmentation3d
        if output is None:
            raise ValueError(
                "The segmentation suite needs the segmentation3d frames, the eval output "
                "carries none."
            )
        active_filter_keys = self._stage_filter_keys()
        for frame in output.frames:
            predictions = frame.pred.detach().reshape(-1)
            targets = frame.target.detach().reshape(-1)
            coord = frame.coord.detach().to(dtype=torch.float32)
            valid = (
                (targets != self.ignore_index)
                & (targets >= 0)
                & (targets < self.num_classes)
                & (predictions >= 0)
                & (predictions < self.num_classes)
            )
            targets = targets[valid].long()
            predictions = predictions[valid].long()
            coord = coord[valid]

            self._note_frame()
            self._accumulate(0, predictions, targets, coord)
            if not active_filter_keys:
                # No region filter is active at this stage (they are test-only):
                # skip the device-to-host copy entirely on validation epochs.
                continue
            coord_np = coord[:, :3].cpu().numpy()  # xyz only, filters convert dtype themselves
            for index, metric_filter in enumerate(self._component_filters):
                if metric_filter.cache_key not in active_filter_keys:
                    continue
                if not self._frame_available(index, metric_filter, frame.frame_meta):
                    continue  # scene without a lanelet map, excluded from this slice
                keep = torch.from_numpy(
                    np.asarray(metric_filter.keep_points(coord_np, frame.frame_meta), dtype=bool)
                ).to(predictions.device)
                self._accumulate(index + 1, predictions[keep], targets[keep], coord[keep])

    def _accumulate(
        self,
        filter_bucket: int,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        coord: torch.Tensor,
    ) -> None:
        """Add one frame's points to ``filter_bucket``.

        Bucket 0 is the whole scene, bucket ``i + 1`` the i-th registered filter.
        The points go into the bucket's unranged matrix and into every range
        window they fall in.
        """
        device = self.confusion.device
        self.confusion[filter_bucket, 0] += self._counts(predictions, targets).to(device)
        if not self.ranges:
            return
        distance = torch.linalg.vector_norm(coord[:, :2], dim=1)
        for index, metric_range in enumerate(self.ranges):
            in_range = distance >= metric_range.min_distance
            if metric_range.max_distance is not None:
                in_range &= distance < metric_range.max_distance
            self.confusion[filter_bucket, index + 1] += self._counts(
                predictions[in_range], targets[in_range]
            ).to(device)

    def state_for(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter = IDENTITY
    ) -> ConfusionState:
        """Build the confusion state for the requested (filter, range) bucket.

        Args:
            metric_range: Radial window in meters, or ``None`` for no clipping.
            metric_filter: Spatial filter selecting the bucket's points.

        Returns:
            The confusion state for the bucket.
        """
        index = self._filter_index(metric_filter)
        filter_bucket = 0 if index is None else index + 1
        range_bucket = 0 if metric_range is None else self.ranges.index(metric_range) + 1
        confusion = self.confusion[filter_bucket, range_bucket]
        num_frames = self.frame_count(metric_filter)
        if self._group_lut is not None:
            num_grouped = len(self._grouped_names)
            return ConfusionState(
                confusion=fold_confusion(confusion, self._group_lut, num_grouped),
                class_names=self._grouped_names,
                num_classes=num_grouped,
                num_frames=num_frames,
            )
        # Indexing the stacked state gives a view of it, so copy: an in-place edit of one
        # bucket's matrix must not reach the synced state. The fold above allocates already.
        return ConfusionState(
            confusion=confusion.clone(),
            class_names=self.class_names,
            num_classes=self.num_classes,
            num_frames=num_frames,
        )
