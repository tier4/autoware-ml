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

"""Suite of the multi-object tracking metrics of a temporal 3D detector.

The suite groups the frames of every stream in time order and matches the tracked boxes to the
ground truth of the same class by BEV center distance, keeping last frame's pairs while they
stay in reach (CLEAR MOT). It reports MOTA, MOTP and ID switches overall and per class and
fragmentations overall at the track score threshold, and the best MOTA over a sweep of score
thresholds. From the same boxes it reports IDF1, which pairs the objects and the tracks of a stream
over all its frames, and HOTA, which scores detection and association together over a range of
localization thresholds.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from jaxtyping import Float

from autoware_ml.metrics.base import Metric, MetricFilter, MetricRange, MetricSuite
from autoware_ml.metrics.class_catalog import Detection3DClassTable
from autoware_ml.metrics.detection3d.matching import gt_keep_mask, labels_outside_classes
from autoware_ml.metrics.detection3d.observation import StreamObserver, observe_detection_frame
from autoware_ml.metrics.eval_output import EvalOutput, MetricRequirements
from autoware_ml.metrics.tracking3d.structures import TrackingFrame, TrackingState


class TrackingMetricSuite(MetricSuite[TrackingState]):
    """Accumulate the tracked boxes of a temporal detector per stream."""

    prefix = "track"
    supports_filters = False

    def __init__(
        self,
        components: list[Metric[TrackingState]],
        class_names: tuple[str, ...],
        score_threshold: float,
        min_observed_points: int,
        sweep_score_thresholds: tuple[float, ...] = (),
        match_distance: float = 2.0,
        class_table: Detection3DClassTable | None = None,
        **kwargs: Any,
    ) -> None:
        """Register the per frame accumulation states.

        Args:
            components: Injected metrics, as in :class:`MetricSuite`.
            class_names: Class names in label order.
            score_threshold: Score from which a tracked box counts.
            min_observed_points: Lidar points a box needs in one frame of its stream for the
                metrics to count its object from then on, see :class:`StreamObserver`.
            sweep_score_thresholds: Further score thresholds searched for the best MOTA.
            match_distance: Largest BEV center distance of a match in meters.
            class_table: Metric settings of the classes of ``class_names``, as in the
                detection suites. A tracked box beyond the maximum distance of its class leaves,
                and a ground truth box beyond it leaves with the tracked boxes that claim it.
            **kwargs: Forwarded to :class:`MetricSuite`.

        Raises:
            ValueError: If ``ranges`` are given, or a component sets a filter.
        """
        super().__init__(components=components, **kwargs)
        if self.ranges:
            raise ValueError(
                f"{type(self).__name__} reports no range windows, a stream is matched whole, "
                f"got {[metric_range.name for metric_range in self.ranges]}."
            )
        self.observer = StreamObserver(min_observed_points)
        self.class_names = tuple(class_names)
        self.score_threshold = float(score_threshold)
        self.sweep_score_thresholds = tuple(float(value) for value in sweep_score_thresholds)
        self.min_score_threshold = min((self.score_threshold, *self.sweep_score_thresholds))
        self.match_distance = float(match_distance)
        if class_table is not None:
            class_table.check_class_names(self.class_names)
        self.max_distances = None if class_table is None else class_table.max_distances
        for name in (
            "unscored",
            "stream_ids",
            "timestamps",
            "gt_xy",
            "gt_labels",
            "gt_ids",
            "pred_xy",
            "pred_labels",
            "pred_ids",
            "pred_scores",
            "ignored_xy",
            "ignored_labels",
        ):
            self.add_state(name, default=[], dist_reduce_fx=None)

    def reset(self) -> None:
        """Clear the accumulated frames and forget what every stream observed."""
        super().reset()
        self.observer.reset()

    def requirements(self) -> MetricRequirements:
        """The detection frames with the identities, the point counts and the scene of the boxes.

        Returns:
            The requirements at this suite instance's stage.
        """
        return MetricRequirements(
            detection3d=True, frame_meta=True, gt_num_points=True, gt_instance_ids=True
        )

    def update(self, eval_output: EvalOutput) -> None:
        """Accumulate the observed ground truth and the confident tracked boxes of a batch.

        A query decodes into one box, so a track has at most one box per frame. A tracked box
        with a negative track id is a box the model does not track, it leaves the evaluation. The
        ground truth boxes the stream has not observed yet, and those beyond the distance of their
        class, are kept apart as ignored boxes, the tracked boxes beyond that distance leave.

        Args:
            eval_output: The typed eval output the model built for one batch.

        Raises:
            ValueError: If the output carries no detection frames, a frame lacks its tracks or
                timestamp, a label lies outside the classes, or a track holds two boxes of one
                frame.
        """
        output = eval_output.detection3d
        if output is None:
            raise ValueError(
                "The tracking suite needs the detection3d frames, the eval output carries none."
            )
        for index, frame in enumerate(output.frames):
            prediction = frame.predictions
            if prediction.instance_ids is None:
                raise ValueError("Tracking metrics need the track id of every predicted box.")
            if frame.gt_instance_ids is None or frame.frame_meta is None:
                raise ValueError(
                    f"Frame {index} lacks its object identities or its scene and timestamp."
                )
            boxes = frame.gt_boxes.detach().float()
            device = boxes.device
            self.unscored.append(torch.tensor([not frame.scored], device=device))
            self.timestamps.append(
                torch.tensor([frame.frame_meta.timestamp], dtype=torch.float64, device=device)
            )
            if not frame.scored:
                # An unscored frame keeps empty entries so every rank gathers as many
                self.stream_ids.append(torch.tensor([-1], dtype=torch.long, device=device))
                self._append_empty_frame(boxes, prediction.bboxes_3d)
                continue
            self._note_frame()
            labels = frame.gt_labels.long()
            num_classes = len(self.class_names)
            for name, frame_labels in (("ground truth", labels), ("tracked", prediction.labels_3d)):
                if labels_outside_classes(frame_labels, num_classes):
                    raise ValueError(
                        f"Frame {index} carries {name} labels outside the {num_classes} classes."
                    )
            in_range = gt_keep_mask(boxes, labels, None, self.max_distances, 0)
            observed = observe_detection_frame(self.observer, index, frame).to(device) & in_range
            # The observer starts a new stream where the model starts a new memory
            self.stream_ids.append(
                torch.tensor([self.observer.stream_id(index)], dtype=torch.long, device=device)
            )
            tracked = prediction.instance_ids >= 0
            track_ids = prediction.instance_ids[tracked]
            if torch.unique(track_ids).numel() != track_ids.numel():
                raise ValueError(
                    f"Frame {index} gives a track more than one box, a query decodes into one box."
                )
            keep = tracked & (prediction.scores_3d >= self.min_score_threshold)
            pred_boxes = prediction.bboxes_3d[keep].detach().float()
            pred_labels = prediction.labels_3d[keep].long()
            # The class distance bounds the tracked boxes as it bounds the ground truth
            near = gt_keep_mask(pred_boxes, pred_labels, None, self.max_distances, 0)
            pred_boxes = pred_boxes[near]
            pred_labels = pred_labels[near]
            pred_scores = prediction.scores_3d[keep][near].detach().float()
            pred_ids = prediction.instance_ids[keep][near].long()
            # A box beyond the distance of its class, or one the stream has not observed, is
            # ignored, the matching lets an unmatched tracked box claim it
            ignored = ~observed
            self.gt_xy.append(boxes[observed, :2])
            self.gt_labels.append(labels[observed])
            self.gt_ids.append(frame.gt_instance_ids[observed].long())
            self.pred_xy.append(pred_boxes[:, :2])
            self.pred_labels.append(pred_labels)
            self.pred_ids.append(pred_ids)
            self.pred_scores.append(pred_scores)
            self.ignored_xy.append(boxes[ignored, :2])
            self.ignored_labels.append(labels[ignored])

    def _append_empty_frame(
        self,
        gt_boxes: Float[torch.Tensor, "num_gts box_dim"],
        pred_boxes: Float[torch.Tensor, "num_preds box_dim"],
    ) -> None:
        """Give an unscored frame empty ground truth and prediction entries.

        Args:
            gt_boxes: Ground truth boxes of the frame, for their device.
            pred_boxes: Predicted boxes of the frame, for their device.
        """
        self.gt_xy.append(gt_boxes[:0, :2])
        self.gt_labels.append(torch.zeros(0, dtype=torch.long, device=gt_boxes.device))
        self.gt_ids.append(torch.zeros(0, dtype=torch.long, device=gt_boxes.device))
        self.pred_xy.append(pred_boxes.detach().float()[:0, :2])
        self.pred_labels.append(torch.zeros(0, dtype=torch.long, device=pred_boxes.device))
        self.pred_ids.append(torch.zeros(0, dtype=torch.long, device=pred_boxes.device))
        self.pred_scores.append(torch.zeros(0, device=pred_boxes.device))
        self.ignored_xy.append(gt_boxes[:0, :2])
        self.ignored_labels.append(torch.zeros(0, dtype=torch.long, device=gt_boxes.device))

    def state_for(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter
    ) -> TrackingState:
        """Group the frames by stream and order every stream in time, without unscored frames.

        Args:
            metric_range: Unused, the suite refuses range windows.
            metric_filter: Unused, the suite reports no filters.

        Returns:
            Frames of every stream.

        Raises:
            ValueError: If a stream holds two frames of one timestamp.
        """
        streams: dict[int, list[tuple[float, TrackingFrame]]] = defaultdict(list)
        for index in range(len(self.stream_ids)):
            if bool(self.unscored[index]):
                continue
            frame = TrackingFrame(
                gt_xy=self.gt_xy[index].cpu().numpy(),
                gt_labels=self.gt_labels[index].cpu().numpy(),
                gt_ids=self.gt_ids[index].cpu().numpy(),
                pred_xy=self.pred_xy[index].cpu().numpy(),
                pred_labels=self.pred_labels[index].cpu().numpy(),
                pred_ids=self.pred_ids[index].cpu().numpy(),
                pred_scores=self.pred_scores[index].cpu().numpy(),
                ignored_xy=self.ignored_xy[index].cpu().numpy(),
                ignored_labels=self.ignored_labels[index].cpu().numpy(),
            )
            streams[int(self.stream_ids[index])].append((float(self.timestamps[index]), frame))
        for stream_id, frames in streams.items():
            timestamps = [timestamp for timestamp, _ in frames]
            if len(set(timestamps)) != len(timestamps):
                raise ValueError(
                    f"Stream {stream_id} holds two frames of one timestamp, the sampler serves "
                    "every frame of a stream once."
                )
        return TrackingState(
            streams=[
                [frame for _, frame in sorted(frames, key=lambda item: item[0])]
                for frames in streams.values()
            ],
            class_names=self.class_names,
            match_distance=self.match_distance,
            score_threshold=self.score_threshold,
            sweep_score_thresholds=self.sweep_score_thresholds,
        )
