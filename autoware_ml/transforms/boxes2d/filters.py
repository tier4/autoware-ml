# Copyright (c) Soumith Chintala 2016. All rights reserved.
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

"""Filters of the 2D bounding boxes of a sample.

The size filter is modified based on the ``SanitizeBoundingBoxes`` of torchvision v0.24.1,
https://github.com/pytorch/vision/blob/v0.24.1/torchvision/transforms/v2/_misc.py, under the
BSD 3-Clause License, https://github.com/pytorch/vision/blob/v0.24.1/LICENSE.
"""

from __future__ import annotations

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.base import BaseTransform
from autoware_ml.types.geometry import Box2DFieldIndex


class BBoxes2DMinSizeFilter(BaseTransform):
    """Drop the 2D boxes narrower, shorter or smaller in area than a minimum, on every camera.

    This is the ``SanitizeBoundingBoxes`` of torchvision, which detector training runs after
    its augmentation, RT-DETR among them. A box is kept when its width and its height reach
    ``min_size`` and its area reaches ``min_area``, in pixels. Its checks that a box lies
    inside the image are left out, so the boxes have to be clipped to the image before it, as
    the projection and the image-space transforms clip them.

    The filter is for training, after the augmentation. In an evaluation pipeline it would
    drop ground truth boxes, so detections of the small objects would count as false
    positives. RT-DETR evaluates without it.
    """

    _required_keys = ["detection2d_gt_sample"]

    def __init__(self, min_size: float = 1.0, min_area: float = 1.0) -> None:
        """Initialize the BBoxes2DMinSizeFilter transform.

        The defaults are those of torchvision, which refuses values below 1 as this does.

        Args:
            min_size: Minimum width and height of a kept box, in pixels, at least 1.
            min_area: Minimum area of a kept box, in square pixels, at least 1.

        Raises:
            ValueError: If ``min_size`` or ``min_area`` is below 1.
        """
        for name, value in (("min_size", min_size), ("min_area", min_area)):
            if value < 1.0:
                raise ValueError(f"{name} must be at least 1, got {value}.")
        super().__init__(probability=None)
        self.min_size = min_size
        self.min_area = min_area

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the boxes below the minimum size or area, and their labels.

        Args:
            model_gt_sample: ModelGTSample instance containing `detection2d_gt_sample`.

        Returns:
            Updated ModelGTSample instance holding the kept boxes of every camera.
        """
        # This is checked in the _validate_required_keys()
        detection2d_gt_sample: Detection2DGTSample = (
            model_gt_sample.detection2d_gt_sample  # type: ignore[reportOptionalMemberAccess]
        )
        kept_bboxes, kept_labels = [], []
        for bboxes, labels in zip(
            detection2d_gt_sample.gt_bboxes_2d, detection2d_gt_sample.gt_labels_2d, strict=True
        ):
            widths = bboxes[:, Box2DFieldIndex.X_MAX] - bboxes[:, Box2DFieldIndex.X_MIN]
            heights = bboxes[:, Box2DFieldIndex.Y_MAX] - bboxes[:, Box2DFieldIndex.Y_MIN]
            keep = (
                (widths >= self.min_size)
                & (heights >= self.min_size)
                & (widths * heights >= self.min_area)
            )
            kept_bboxes.append(bboxes[keep])
            kept_labels.append(labels[keep])
        return model_gt_sample._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=kept_bboxes, gt_labels_2d=kept_labels
            )
        )
