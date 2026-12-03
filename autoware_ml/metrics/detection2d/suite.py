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

"""The 2D detection metric suite: the images of a 2D detector, accumulated for its metrics.

``Detection2DMetricSuite`` keeps the predictions and the ground truth of every image as list
states, so torchmetrics gathers them across ranks, and hands them to the injected metrics as
a ``Detection2DState``. Images carry no distance or map, so the suite has neither ranges nor
filters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from typing import Any

from jaxtyping import Float32, Int64
import numpy as np
import torch

from autoware_ml.metrics.base import IDENTITY, Metric, MetricFilter, MetricRange, MetricSuite
from autoware_ml.metrics.detection3d.naming import metric_token
from autoware_ml.metrics.eval_output import Detection2DEvalFrame, EvalOutput, MetricRequirements
from autoware_ml.metrics.report import MetricReport

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection2DState:
    """
    The predictions and the ground truth of every accumulated image.

    Every sequence holds one array per image, in accumulation order. The boxes are
    ``(x_min, y_min, x_max, y_max)`` in the pixels the eval output gives them in.

    Attributes:
      pred_bboxes: Predicted boxes of every image.
      pred_scores: Score of every predicted box.
      pred_labels: Class index of every predicted box.
      gt_bboxes: Ground truth boxes of every image.
      gt_labels: Class index of every ground truth box.
      class_names: Class names, indexed by label.
    """

    pred_bboxes: Sequence[Float32[np.ndarray, "num_boxes 4"]]
    pred_scores: Sequence[Float32[np.ndarray, " num_boxes"]]
    pred_labels: Sequence[Int64[np.ndarray, " num_boxes"]]
    gt_bboxes: Sequence[Float32[np.ndarray, "num_gt_boxes 4"]]
    gt_labels: Sequence[Int64[np.ndarray, " num_gt_boxes"]]
    class_names: tuple[str, ...]


class Detection2DMetricSuite(MetricSuite[Detection2DState]):
    """Accumulates the predicted and ground truth boxes of 2D detection images."""

    prefix = "det2d"

    def __init__(
        self,
        components: list[Metric[Detection2DState]],
        class_names: Sequence[str],
        **kwargs: Any,
    ) -> None:
        """Register the per-image accumulation states.

        Args:
            components: Injected metrics, as in :class:`MetricSuite`.
            class_names: Class names, indexed by label.
            **kwargs: Forwarded to :class:`MetricSuite`, without ``ranges``: images have no
                distance to window.

        Raises:
            ValueError: If a component has a filter, which images have no map for, or two class
                names give the same metric key.
        """
        tokens = [metric_token(name) for name in class_names]
        if len(set(tokens)) != len(tokens):
            raise ValueError(
                f"class_names {tuple(class_names)} give the metric keys {tokens}, two of them "
                "the same."
            )
        filtered = [type(c).__name__ for c in components if c.filter is not IDENTITY]
        if filtered:
            raise ValueError(
                f"Detection2DMetricSuite takes no metric filters, got them on {filtered}."
            )
        super().__init__(components=components, ranges=(), **kwargs)
        self.class_names = tuple(class_names)
        self.add_state("pred_bboxes", default=[], dist_reduce_fx=None)
        self.add_state("pred_scores", default=[], dist_reduce_fx=None)
        self.add_state("pred_labels", default=[], dist_reduce_fx=None)
        self.add_state("gt_bboxes", default=[], dist_reduce_fx=None)
        self.add_state("gt_labels", default=[], dist_reduce_fx=None)

    def requirements(self) -> MetricRequirements:
        """The 2D detection images.

        Returns:
            The requirements at every stage.
        """
        return MetricRequirements(detection2d=True)

    def update(self, eval_output: EvalOutput) -> None:
        """Accumulate the images of one batch.

        Args:
            eval_output: The typed eval output the model built for one batch.

        Raises:
            ValueError: If the eval output carries no 2D detection images, or an image holds a
                label outside the classes or a box or score that is not finite.
        """
        output = eval_output.detection2d
        if output is None:
            raise ValueError(
                "The 2D detection suite needs the detection2d images, the eval output carries none."
            )
        for index, frame in enumerate(output.frames):
            self._check_frame(index, frame, len(self.class_names))
            predictions = frame.predictions
            self.pred_bboxes.append(predictions.bboxes_2d.detach())
            self.pred_scores.append(predictions.scores_2d.detach())
            self.pred_labels.append(predictions.labels_2d.detach())
            self.gt_bboxes.append(frame.gt_bboxes.detach())
            self.gt_labels.append(frame.gt_labels.detach())
            self._note_frame()

    def compute(self) -> MetricReport:
        """Run the metrics, warning when no image was accumulated.

        Returns:
            The report of the metrics, ``mAP`` NaN without images.
        """
        if int(self.frames_seen.item()) == 0:
            logger.warning(
                "Detection2DMetricSuite accumulated no image, so its metrics are NaN. Check "
                "that the evaluation dataset is not empty."
            )
        return super().compute()

    @staticmethod
    def _check_frame(index: int, frame: Detection2DEvalFrame, num_classes: int) -> None:
        """Refuse an image the metrics would score silently wrong.

        A label outside the classes would leave its box out of every class, and a NaN box or
        score out of every match, without an error.

        Args:
            index: Position of the image in its batch, for the message.
            frame: The image.
            num_classes: Number of classes, the labels range over ``[0, num_classes)``.

        Raises:
            ValueError: If a label is outside the classes or a box or score is not finite.
        """
        predictions = frame.predictions
        for name, labels in (
            ("ground truth", frame.gt_labels),
            ("predicted", predictions.labels_2d),
        ):
            outside = labels[(labels < 0) | (labels >= num_classes)]
            if outside.numel():
                raise ValueError(
                    f"Image {index} carries {name} labels {outside.unique().tolist()} outside the "
                    f"{num_classes} classes. The evaluation pipeline has to drop the boxes of "
                    "ignored classes."
                )
        for name, tensor in (
            ("ground truth boxes", frame.gt_bboxes),
            ("predicted boxes", predictions.bboxes_2d),
            ("predicted scores", predictions.scores_2d),
        ):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"Image {index} carries {name} that are not finite.")

    def state_for(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter
    ) -> Detection2DState:
        """Build the state of every accumulated image.

        Args:
            metric_range: Always ``None``, the suite has no ranges.
            metric_filter: Always the identity, the suite takes no filters.

        Returns:
            The accumulated predictions and ground truth as numpy arrays.
        """
        del metric_range, metric_filter
        return Detection2DState(
            pred_bboxes=[boxes.cpu().numpy() for boxes in self.pred_bboxes],
            pred_scores=[scores.cpu().numpy() for scores in self.pred_scores],
            pred_labels=[labels.cpu().numpy() for labels in self.pred_labels],
            gt_bboxes=[boxes.cpu().numpy() for boxes in self.gt_bboxes],
            gt_labels=[labels.cpu().numpy() for labels in self.gt_labels],
            class_names=self.class_names,
        )
