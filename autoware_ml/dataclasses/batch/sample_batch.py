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

"""Multi-task sample and the batch collated from it for the model."""

from __future__ import annotations

from typing import NamedTuple
from collections.abc import Sequence

import torch
from jaxtyping import Bool
from torch import Tensor

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTBatch, Detection2DGTSample
from autoware_ml.dataclasses.batch.detection3d import (
    Detection3DGTBatch,
)
from autoware_ml.dataclasses.batch.motion import (
    MotionGTBatch,
    MotionGTSample,
    MotionSourceSample,
)
from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch, FrameMetaSample
from autoware_ml.dataclasses.batch.online_map import OnlineMapGTBatch, OnlineMapGTSample
from autoware_ml.dataclasses.batch.segmentation3d import (
    Segmentation3DGTBatch,
    Segmentation3DGTSample,
)
from autoware_ml.dataclasses.geometry.transformation import LiDARTransformationSample
from autoware_ml.geometry.bbox_3d.base_bbox3d import BaseBBoxes3D
from autoware_ml.geometry.points.base_points import BasePoints
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.dataclasses.geometry.images import ImageGTBatch, ImageSample
from autoware_ml.dataclasses.geometry.point_clouds import PointCloudGTBatch, LiDARPointCloudSample


class ModelGTSample(NamedTuple):
    """
    Named tuple to represent a single row/sample of multi-task data when inputting to the
    multi-task model.
    """

    # Can be multi-sweep LiDAR point cloud data, which is a list of LiDAR point cloud data rows for each sweep.
    lidar_point_cloud_samples: Sequence[LiDARPointCloudSample] | None
    # Sequence of image data, which is a list of image data row for each sample.
    image_samples: Sequence[ImageSample] | None

    # (number of point clouds, number of features for each point), can be None
    # if it doesn't need to be loaded
    point_cloud_data: BasePoints | None

    # (num_cameras, num_channels, height, width), can be None if it doesn't need to be loaded
    camera_image_data: BaseImages | None

    detection3d_gt_bboxes_3d: BaseBBoxes3D | None
    segmentation3d_gt_sample: Segmentation3DGTSample | None

    # Information about lidar transformation
    lidar_transformation_sample: LiDARTransformationSample | None = None

    # Per-frame evaluation metadata (map pose and scene identifier) read by the metrics.
    # None when the dataset does not provide it.
    frame_meta: FrameMetaSample | None = None

    # Temporary per-sample flag telling whether traffic cones and barriers are annotated in the
    # frame, so 3D detection can treat missing cone/barrier boxes as unlabeled rather than
    # negatives. None when the dataset does not carry the flag.
    detection3d_traffic_cone_barrier_bbox_status: bool | None = None

    # Seconds spent loading this sample and running it through the transform pipeline.
    # Assigned by the dataset once the pipeline has finished.
    io_processing_time: float = 0.0

    # 2D detection ground truth of every camera, from any source: boxes projected from the 3D
    # boxes (LoadAnnotations2DFromBoxes3D) or boxes annotated in 2D. None when the sample
    # carries none.
    detection2d_gt_sample: Detection2DGTSample | None = None

    # Whether the sample only pads a streaming lane, repeating the lane's last frame. Assigned by
    # the dataset, see ModelGTBatch.padding_mask.
    is_padding: bool = False

    # File references of the scenario of the motion task, resolved against the dataset
    # root; the loading transforms read them into motion_gt_sample. None when the sample
    # carries no scenario.
    motion_source_sample: MotionSourceSample | None = None

    # Ground truth of the motion task: the agent tracks and the vector map of the
    # scenario. None when the sample carries none.
    motion_gt_sample: MotionGTSample | None = None

    # Map elements near the frame in the raw frame, None without map GT.
    online_map_gt_sample: OnlineMapGTSample | None = None

    def keep_points(self, keep_mask: Bool[Tensor, " num_points"]) -> ModelGTSample:
        """
        Keep the masked points and, when the sample carries them, their semantic labels. The
        point cloud is filtered in place.

        Args:
          keep_mask: Mask of the points to keep.

        Returns:
          ModelGTSample: The sample holding the kept points and their labels.

        Raises:
          ValueError: If the sample carries no point cloud.
        """
        if self.point_cloud_data is None:
            raise ValueError("The sample carries no point cloud to filter.")
        self.point_cloud_data.remove_points(keep_mask)
        if self.segmentation3d_gt_sample is None:
            return self
        return self._replace(
            segmentation3d_gt_sample=self.segmentation3d_gt_sample.remove_labels(keep_mask)
        )


class ModelGTBatch(NamedTuple):
    """
    Named tuple to represent a batch of multi-task data after collating from sequence of
    ModelGTSample when inputting to the multi-task model.
    """

    # 3D branch
    point_cloud_gt_batch: PointCloudGTBatch | None
    detection3d_gt_batch: Detection3DGTBatch | None
    segmentation3d_gt_batch: Segmentation3DGTBatch | None

    # Images
    image_gt_batch: ImageGTBatch | None

    # Samples that only pad a streaming lane (see GroupStreamingSampler), all False when no
    # sample pads. A model leaves them out of its loss but still returns one on a batch of
    # padding only, as DDP needs a loss from every rank. The logged batch size
    # (num_supervised_samples) and the metrics leave them out, a prediction writer gets this
    # mask with the batch.
    padding_mask: Bool[Tensor, " batch_size"]

    # Summed io_processing_time of every sample collated into this batch.
    io_processing_time: float = 0.0

    # Per-frame evaluation metadata, None when the samples carry none.
    frame_meta_batch: FrameMetaBatch | None = None

    # 2D detection ground truth of every camera of every sample, None when the samples carry
    # none.
    detection2d_gt_batch: Detection2DGTBatch | None = None

    # Agent tracks and vector maps of every scenario, None when the samples carry none.
    motion_gt_batch: MotionGTBatch | None = None

    # Map elements in the augmented frames, resampled and padded. None without map GT.
    online_map_gt_batch: OnlineMapGTBatch | None = None

    def to_device(self, device: torch.device) -> ModelGTBatch:
        """
        Move the ModelGTBatch to the specified device.

        Args:
          device: The target device to move the batch to.

        Returns:
          ModelGTBatch: The batch moved to the specified device.
        """
        return ModelGTBatch(
            point_cloud_gt_batch=self.point_cloud_gt_batch.to_device(device)
            if self.point_cloud_gt_batch is not None
            else None,
            detection3d_gt_batch=self.detection3d_gt_batch.to_device(device)
            if self.detection3d_gt_batch is not None
            else None,
            segmentation3d_gt_batch=self.segmentation3d_gt_batch.to_device(device)
            if self.segmentation3d_gt_batch is not None
            else None,
            image_gt_batch=self.image_gt_batch.to_device(device)
            if self.image_gt_batch is not None
            else None,
            io_processing_time=self.io_processing_time,
            frame_meta_batch=self.frame_meta_batch.to_device(device)
            if self.frame_meta_batch is not None
            else None,
            detection2d_gt_batch=self.detection2d_gt_batch.to_device(device)
            if self.detection2d_gt_batch is not None
            else None,
            padding_mask=self.padding_mask.to(device),
            motion_gt_batch=self.motion_gt_batch.to_device(device)
            if self.motion_gt_batch is not None
            else None,
            online_map_gt_batch=self.online_map_gt_batch.to_device(device)
            if self.online_map_gt_batch is not None
            else None,
        )

    @property
    def batch_size(self) -> int:
        """
        Number of collated samples, padding slots included.

        ``padding_mask`` is the one per-sample tensor every batch carries, one flag per
        collated sample, so its length is the batch dimension; a batch of deployment inputs
        without ground truth has it too.
        """
        return int(self.padding_mask.shape[0])

    def key_frame_mask(self) -> Bool[Tensor, " batch_size"]:
        """
        Samples that are key frames of their scene, the frames between them carry no annotations.

        Returns:
          Bool[Tensor, " batch_size"]: One flag per collated sample, every sample when the batch
            carries no frame metadata. A dataset that serves non-key frames attaches the frame
            metadata.
        """
        if self.frame_meta_batch is None:
            return torch.ones_like(self.padding_mask)
        return torch.tensor(
            list(self.frame_meta_batch.key_frames),
            dtype=torch.bool,
            device=self.padding_mask.device,
        )

    def supervised_mask(self) -> Bool[Tensor, " batch_size"]:
        """
        Key frames that pad no lane, the samples the logged batch size counts.

        The PTv3 segmentation loss and the SparseDrive detection loss leave the other samples
        out with it. Other losses rely on the ignore labels the dataset writes on the frames
        between key frames, see ``skips_unsupervised_frames``.

        Returns:
          Bool[Tensor, " batch_size"]: One flag per collated sample.
        """
        return ~self.padding_mask & self.key_frame_mask()

    def num_supervised_samples(self) -> int:
        """
        Count the key frames that pad no lane, see :meth:`supervised_mask`.

        Returns:
          int: The key frames that pad no lane, zero for a batch without any.
        """
        return int(self.supervised_mask().sum().item())

    @staticmethod
    def collate_pointcloud_gt_samples(
        gt_samples: Sequence[ModelGTSample],
    ) -> PointCloudGTBatch | None:
        """
        Collate a sequence of point cloud GT samples into a PointCloudGTBatch.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.

        Returns:
          PointCloudGTBatch: Collated point cloud GT batch, None when no sample carries
            point cloud data.

        Raises:
          ValueError: If only some of the samples carry point cloud data.
        """
        if len(gt_samples) == 0:
            return None

        pointcloud_samples = [
            sample.point_cloud_data for sample in gt_samples if sample.point_cloud_data is not None
        ]

        # If no sample has point_cloud_data, this part of the batch is absent.
        if not len(pointcloud_samples):
            return None

        # If only some samples have point_cloud_data, the batch cannot be built.
        if len(pointcloud_samples) != len(gt_samples):
            raise ValueError("All samples must have point_cloud_data for collating.")

        return PointCloudGTBatch.collate_gt_samples(pointcloud_samples)

    @staticmethod
    def collate_detection3d_gt_samples(
        gt_samples: Sequence[ModelGTSample], max_num_3d_gt_bboxes: int | None
    ) -> Detection3DGTBatch | None:
        """
        Collate a sequence of detection3d GT samples into a Detection3DGTBatch.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.
          max_num_3d_gt_bboxes: Number of 3D boxes every sample is padded to. Required when the
            samples carry 3D boxes.

        Returns:
          Detection3DGTBatch: Collated detection3d GT batch, None when no sample carries 3D
            detection ground truth.

        Raises:
          ValueError: If only some of the samples carry 3D detection ground truth, or the samples
            carry 3D boxes without a padding size.
        """
        if len(gt_samples) == 0:
            return None

        detection3d_gt_bboxes_3d = [
            sample.detection3d_gt_bboxes_3d
            for sample in gt_samples
            if sample.detection3d_gt_bboxes_3d is not None
        ]

        # If no sample has detection3d_gt_bboxes_3d, this part of the batch is absent.
        if not len(detection3d_gt_bboxes_3d):
            return None

        # If only some samples have detection3d_gt_bboxes_3d, the batch cannot be built.
        if len(detection3d_gt_bboxes_3d) != len(gt_samples):
            raise ValueError("All samples must have detection3d_gt_bboxes_3d for collating.")

        if max_num_3d_gt_bboxes is None:
            raise ValueError(
                "The samples carry 3D boxes, so the dataset needs max_num_3d_gt_bboxes."
            )

        return Detection3DGTBatch.collate_gt_samples(
            detection3d_gt_bboxes_3d=detection3d_gt_bboxes_3d,
            max_num_3d_gt_bboxes=max_num_3d_gt_bboxes,
            detection3d_traffic_cone_barrier_bbox_status=[
                sample.detection3d_traffic_cone_barrier_bbox_status for sample in gt_samples
            ],
        )

    @staticmethod
    def collate_segmentation3d_gt_samples(
        gt_samples: Sequence[ModelGTSample],
    ) -> Segmentation3DGTBatch | None:
        """
        Collate a sequence of segmentation3d GT samples into a Segmentation3DGTBatch.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.

        Returns:
          Segmentation3DGTBatch: Collated segmentation3d GT batch, None when no sample
            carries semantic labels.

        Raises:
          ValueError: If only some of the samples carry semantic labels, or if a sample
            carries a label count its point count disagrees with.
        """
        segmentation3d_gt_samples = [
            sample.segmentation3d_gt_sample
            for sample in gt_samples
            if sample.segmentation3d_gt_sample is not None
        ]
        if not len(segmentation3d_gt_samples):
            return None

        if len(segmentation3d_gt_samples) != len(gt_samples):
            raise ValueError("All samples must have segmentation3d_gt_sample for collating.")

        # A label and its point share a position in the collated tensors, so a sample whose
        # counts disagree would pair every later sample label with another sample point
        for index, (sample, segmentation3d_gt_sample) in enumerate(
            zip(gt_samples, segmentation3d_gt_samples)
        ):
            num_labels = segmentation3d_gt_sample.gt_semantic_mask.shape[0]
            if sample.point_cloud_data is not None and len(sample.point_cloud_data) != num_labels:
                raise ValueError(
                    f"Sample {index} carries {num_labels} semantic labels for "
                    f"{len(sample.point_cloud_data)} points, every point takes one label."
                )

        return Segmentation3DGTBatch.collate_gt_samples(segmentation3d_gt_samples)

    @staticmethod
    def collate_image_gt_samples(gt_samples: Sequence[ModelGTSample]) -> ImageGTBatch | None:
        """
        Collate a sequence of ModelGTSample into an ImageGTBatch.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.

        Returns:
          ImageGTBatch: Collated images GT batch, None when no sample carries camera images.

        Raises:
          ValueError: If only some of the samples carry camera images.
        """
        if len(gt_samples) == 0:
            return None

        image_gt_samples = [
            sample.camera_image_data
            for sample in gt_samples
            if sample.camera_image_data is not None
        ]

        # If no sample has camera_image_data, this part of the batch is absent.
        if not len(image_gt_samples):
            return None

        # If only some samples have camera_image_data, the batch cannot be built.
        if len(image_gt_samples) != len(gt_samples):
            raise ValueError("All samples must have camera_image_data for collating.")

        return ImageGTBatch.collate_gt_samples(images_gt_samples=image_gt_samples)

    @staticmethod
    def collate_detection2d_gt_samples(
        gt_samples: Sequence[ModelGTSample], max_num_2d_gt_bboxes: int | None
    ) -> Detection2DGTBatch | None:
        """
        Collate the per-camera 2D boxes of a sequence of ModelGTSample into a Detection2DGTBatch.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.
          max_num_2d_gt_bboxes: Number of 2D boxes every camera of every sample is padded to.
            Required when the samples carry 2D boxes.

        Returns:
          Detection2DGTBatch: Collated 2D boxes, None when no sample carries any.

        Raises:
          ValueError: If only some of the samples carry 2D boxes, or the samples carry 2D boxes
            without a padding size.
        """
        detection2d_gt_samples = [
            sample.detection2d_gt_sample
            for sample in gt_samples
            if sample.detection2d_gt_sample is not None
        ]
        if not len(detection2d_gt_samples):
            return None

        if len(detection2d_gt_samples) != len(gt_samples):
            raise ValueError("All samples must have detection2d_gt_sample for collating.")

        if max_num_2d_gt_bboxes is None:
            raise ValueError(
                "The samples carry 2D boxes, so the dataset needs max_num_2d_gt_bboxes."
            )

        return Detection2DGTBatch.collate_gt_samples(
            detection2d_gt_samples, max_num_2d_gt_bboxes=max_num_2d_gt_bboxes
        )

    @staticmethod
    def collate_motion_gt_samples(
        gt_samples: Sequence[ModelGTSample],
    ) -> MotionGTBatch | None:
        """
        Collate the motion ground truth of a sequence of ModelGTSample into a
        MotionGTBatch.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.

        Returns:
          MotionGTBatch: Collated motion GT batch, None when no sample carries a
            scenario.

        Raises:
          ValueError: If only some of the samples carry motion ground truth.
        """
        motion_gt_samples = [
            sample.motion_gt_sample for sample in gt_samples if sample.motion_gt_sample is not None
        ]
        if not len(motion_gt_samples):
            return None

        if len(motion_gt_samples) != len(gt_samples):
            raise ValueError("All samples must have motion_gt_sample for collating.")

        return MotionGTBatch.collate_gt_samples(motion_gt_samples)

    @staticmethod
    def collate_frame_meta_samples(gt_samples: Sequence[ModelGTSample]) -> FrameMetaBatch | None:
        """
        Collate the frame metadata of a sequence of ModelGTSample into a FrameMetaBatch.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.

        Returns:
          FrameMetaBatch: Collated frame metadata, None when the samples carry none.

        Raises:
          ValueError: If only some of the samples carry frame metadata.
        """
        if len(gt_samples) == 0:
            return None

        frame_meta_samples = [
            sample.frame_meta for sample in gt_samples if sample.frame_meta is not None
        ]

        # If no sample has frame_meta, this part of the batch is absent.
        if not len(frame_meta_samples):
            return None

        # If only some samples have frame_meta, the batch cannot be built.
        if len(frame_meta_samples) != len(gt_samples):
            raise ValueError("All samples must have frame_meta for collating.")

        return FrameMetaBatch.collate_gt_samples(
            frame_meta_samples=frame_meta_samples,
            lidar_transformation_samples=[
                sample.lidar_transformation_sample for sample in gt_samples
            ],
        )

    @staticmethod
    def collate_online_map_gt_samples(
        gt_samples: Sequence[ModelGTSample],
    ) -> OnlineMapGTBatch | None:
        """
        Collate the map elements of a batch into the augmented frames.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.

        Returns:
          OnlineMapGTBatch | None: Collated map elements, None when no sample carries them.

        Raises:
          ValueError: If only some samples carry map elements.
        """
        online_map_gt_samples = [
            sample.online_map_gt_sample
            for sample in gt_samples
            if sample.online_map_gt_sample is not None
        ]
        if not len(online_map_gt_samples):
            return None
        if len(online_map_gt_samples) != len(gt_samples):
            raise ValueError("All samples must have online_map_gt_sample for collating.")
        return OnlineMapGTBatch.collate_gt_samples(
            online_map_gt_samples=online_map_gt_samples,
            lidar_transformation_samples=[
                sample.lidar_transformation_sample for sample in gt_samples
            ],
        )

    @staticmethod
    def collate_gt_samples(
        gt_samples: Sequence[ModelGTSample],
        max_num_3d_gt_bboxes: int | None,
        max_num_2d_gt_bboxes: int | None,
    ) -> ModelGTBatch:
        """
        Collate a sequence of ModelGTSample into a ModelGTBatch.

        Args:
          gt_samples: Sequence of ModelGTSample to be collated.
          max_num_3d_gt_bboxes: Number of 3D boxes every sample is padded to. Required when the
            samples carry 3D boxes.
          max_num_2d_gt_bboxes: Number of 2D boxes every camera of every sample is padded to.
            Required when the samples carry 2D boxes.

        Returns:
          ModelGTBatch: Collated multi-task GT batch, flagging the padding samples in its
            padding_mask.
        """
        # Collate point cloud GT batch
        point_cloud_gt_batch = ModelGTBatch.collate_pointcloud_gt_samples(gt_samples)

        # Collate detection3d GT batch
        detection3d_gt_batch = ModelGTBatch.collate_detection3d_gt_samples(
            gt_samples=gt_samples, max_num_3d_gt_bboxes=max_num_3d_gt_bboxes
        )

        # Collate segmentation3d GT batch
        segmentation3d_gt_batch = ModelGTBatch.collate_segmentation3d_gt_samples(
            gt_samples=gt_samples
        )

        # Collate image gt batch
        image_gt_batch = ModelGTBatch.collate_image_gt_samples(gt_samples=gt_samples)

        # Collate the per-frame evaluation metadata
        frame_meta_batch = ModelGTBatch.collate_frame_meta_samples(gt_samples=gt_samples)

        # Collate the per-camera 2D boxes
        detection2d_gt_batch = ModelGTBatch.collate_detection2d_gt_samples(
            gt_samples=gt_samples, max_num_2d_gt_bboxes=max_num_2d_gt_bboxes
        )

        # Collate the scenarios of the motion task
        motion_gt_batch = ModelGTBatch.collate_motion_gt_samples(gt_samples=gt_samples)

        # Collate the map elements into the augmented frames
        online_map_gt_batch = ModelGTBatch.collate_online_map_gt_samples(gt_samples=gt_samples)

        return ModelGTBatch(
            point_cloud_gt_batch=point_cloud_gt_batch,
            detection3d_gt_batch=detection3d_gt_batch,
            segmentation3d_gt_batch=segmentation3d_gt_batch,
            image_gt_batch=image_gt_batch,
            io_processing_time=sum(sample.io_processing_time for sample in gt_samples),
            frame_meta_batch=frame_meta_batch,
            detection2d_gt_batch=detection2d_gt_batch,
            padding_mask=torch.tensor(
                [sample.is_padding for sample in gt_samples], dtype=torch.bool
            ),
            motion_gt_batch=motion_gt_batch,
            online_map_gt_batch=online_map_gt_batch,
        )
