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

"""Filters of the 2D bounding boxes of a sample."""

from __future__ import annotations

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.base import BaseTransform


class BBoxes2DIgnoreIndexFilter(BaseTransform):
    """Drop the 2D boxes of no trained class, on every camera.

    A box whose label the taxonomy does not train carries the ignore index, as in 3D, see
    ``BBoxesIgnoreIndexFilter``. A 2D pipeline runs this filter first, in training and in
    evaluation alike: the augmentation then sees the trained boxes only, and neither the loss
    nor the metrics get a label outside the classes.
    """

    _required_keys = ["detection2d_gt_sample"]

    def __init__(self, ignore_index: int) -> None:
        """Initialize the BBoxes2DIgnoreIndexFilter transform.

        Args:
            ignore_index: Label index of the boxes of no trained class.
        """
        super().__init__(probability=None)
        self.ignore_index = ignore_index

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the boxes labelled with the ignore index, and their labels.

        Args:
            model_gt_sample: ModelGTSample instance containing `detection2d_gt_sample`.

        Returns:
            Updated ModelGTSample instance holding the boxes of trained classes of every
            camera.
        """
        # This is checked in the _validate_required_keys()
        detection2d_gt_sample: Detection2DGTSample = (
            model_gt_sample.detection2d_gt_sample  # type: ignore[reportOptionalMemberAccess]
        )
        kept_bboxes, kept_labels = [], []
        for bboxes, labels in zip(
            detection2d_gt_sample.gt_bboxes_2d, detection2d_gt_sample.gt_labels_2d, strict=True
        ):
            keep = labels != self.ignore_index
            kept_bboxes.append(bboxes[keep])
            kept_labels.append(labels[keep])
        return model_gt_sample._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=kept_bboxes, gt_labels_2d=kept_labels
            )
        )
