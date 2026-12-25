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

"""Unit tests for collating ``ModelGTSample`` sequences into a ``ModelGTBatch``."""

from __future__ import annotations

from collections.abc import Sequence
import unittest

import torch

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.detection3d import Detection3DGTBatch
from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch, FrameMetaSample
from autoware_ml.dataclasses.batch.motion import (
    AgentTracksSample,
    MotionGTBatch,
    MotionGTSample,
)
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch, ModelGTSample
from autoware_ml.dataclasses.batch.segmentation3d import (
    Segmentation3DGTBatch,
    Segmentation3DGTSample,
)
from autoware_ml.dataclasses.geometry.transformation import LiDARTransformationSample
from autoware_ml.geometry.bbox_3d.lidar_bbox3d import LidarBBoxes3D
from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.types.geometry import (
    Box2DFieldIndex,
    Box3DCenterCoordinateType,
    Box3DFieldIndex,
    PointFeatureName,
)


class TestModelGTBatchDetection3DCollation(unittest.TestCase):
    """Unit tests for the 3D detection part of ``ModelGTBatch.collate_gt_samples``."""

    def setUp(self) -> None:
        """Set up the padding size shared by every test."""
        self.max_num_3d_gt_bboxes = 3

    def _build_bboxes_3d(self, num_bboxes: int) -> LidarBBoxes3D:
        """Build ``num_bboxes`` unit boxes spread one metre apart along x."""
        bbox_params = torch.zeros((num_bboxes, len(Box3DFieldIndex)), dtype=torch.float32)
        bbox_params[:, Box3DFieldIndex.X] = torch.arange(num_bboxes, dtype=torch.float32)
        bbox_params[:, Box3DFieldIndex.LENGTH : Box3DFieldIndex.HEIGHT + 1] = 1.0
        return LidarBBoxes3D(
            bbox_params=bbox_params,
            bbox_labels=torch.zeros(num_bboxes, dtype=torch.int32),
            bbox_label_names=["car"] * num_bboxes,
            bbox_num_lidar_points=torch.full((num_bboxes,), 5, dtype=torch.int32),
            bbox_instance_ids=torch.arange(num_bboxes),
            bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
        )

    def _build_sample(
        self, num_bboxes: int, traffic_cone_barrier_bbox_status: bool | None
    ) -> ModelGTSample:
        """Build a sample holding only 3D detection ground truth and the cone/barrier flag."""
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=self._build_bboxes_3d(num_bboxes),
            segmentation3d_gt_sample=None,
            detection3d_traffic_cone_barrier_bbox_status=traffic_cone_barrier_bbox_status,
        )

    def test_samples_with_boxes_need_a_padding_size(self) -> None:
        """Collating 3D boxes without a padding size fails instead of dropping them."""
        with self.assertRaises(ValueError):
            ModelGTBatch.collate_gt_samples(
                gt_samples=[self._build_sample(2, None)],
                max_num_3d_gt_bboxes=None,
                max_num_2d_gt_bboxes=None,
            )

    def _collate(self, samples: Sequence[ModelGTSample]) -> Detection3DGTBatch:
        """Collate the samples and return the 3D detection batch, which must exist."""
        batch = ModelGTBatch.collate_gt_samples(
            gt_samples=samples,
            max_num_3d_gt_bboxes=self.max_num_3d_gt_bboxes,
            max_num_2d_gt_bboxes=None,
        )
        assert batch.detection3d_gt_batch is not None
        return batch.detection3d_gt_batch

    def test_sample_defaults_to_unknown_status(self) -> None:
        """Test that a sample built without the flag reports it as unknown."""
        sample = ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=self._build_bboxes_3d(1),
            segmentation3d_gt_sample=None,
        )

        self.assertIsNone(sample.detection3d_traffic_cone_barrier_bbox_status)

    def test_collate_stacks_one_status_per_sample(self) -> None:
        """Test that the per-sample flags become one boolean tensor aligned with the boxes."""
        detection3d_gt_batch = self._collate(
            [
                self._build_sample(num_bboxes=2, traffic_cone_barrier_bbox_status=True),
                self._build_sample(num_bboxes=1, traffic_cone_barrier_bbox_status=False),
                self._build_sample(num_bboxes=3, traffic_cone_barrier_bbox_status=True),
            ]
        )

        status = detection3d_gt_batch.gt_traffic_cone_barrier_bbox_status
        assert status is not None
        self.assertEqual(status.dtype, torch.bool)
        self.assertEqual(status.device, detection3d_gt_batch.gt_bboxes_3d.device)
        self.assertEqual(status.tolist(), [True, False, True])
        self.assertEqual(detection3d_gt_batch.gt_valid_bboxes.tolist(), [2, 1, 3])

    def test_collate_without_any_status_leaves_it_none(self) -> None:
        """Test that datasets without the flag collate to a batch without the flag."""
        detection3d_gt_batch = self._collate(
            [
                self._build_sample(num_bboxes=1, traffic_cone_barrier_bbox_status=None),
                self._build_sample(num_bboxes=2, traffic_cone_barrier_bbox_status=None),
            ]
        )

        self.assertIsNone(detection3d_gt_batch.gt_traffic_cone_barrier_bbox_status)
        self.assertEqual(detection3d_gt_batch.gt_valid_bboxes.tolist(), [1, 2])

    def test_collate_counts_unknown_status_as_annotated_in_mixed_batch(self) -> None:
        """Test that a batch mixing known and unknown flags reads the unknown ones as True."""
        samples = [
            self._build_sample(num_bboxes=1, traffic_cone_barrier_bbox_status=False),
            self._build_sample(num_bboxes=1, traffic_cone_barrier_bbox_status=None),
        ]

        status = self._collate(samples).gt_traffic_cone_barrier_bbox_status

        assert status is not None
        self.assertEqual(status.tolist(), [False, True])

    def test_collate_gt_samples_rejects_misaligned_status(self) -> None:
        """Test that the batch collation rejects a flag list not matching the sample count."""
        bboxes = [self._build_bboxes_3d(1), self._build_bboxes_3d(2)]

        with self.assertRaisesRegex(ValueError, "one entry per sample"):
            Detection3DGTBatch.collate_gt_samples(
                detection3d_gt_bboxes_3d=bboxes,
                max_num_3d_gt_bboxes=self.max_num_3d_gt_bboxes,
                detection3d_traffic_cone_barrier_bbox_status=[True],
            )

    def test_collate_gt_samples_without_status_argument_keeps_it_none(self) -> None:
        """Test that callers not passing the flags get a batch without them."""
        detection3d_gt_batch = Detection3DGTBatch.collate_gt_samples(
            detection3d_gt_bboxes_3d=[self._build_bboxes_3d(1)],
            max_num_3d_gt_bboxes=self.max_num_3d_gt_bboxes,
        )

        assert detection3d_gt_batch is not None
        self.assertIsNone(detection3d_gt_batch.gt_traffic_cone_barrier_bbox_status)

    def test_to_device_moves_status_and_keeps_none(self) -> None:
        """Test that moving the batch carries the flag along and keeps a missing flag missing."""
        with_status = self._collate(
            [self._build_sample(num_bboxes=1, traffic_cone_barrier_bbox_status=True)]
        )
        without_status = self._collate(
            [self._build_sample(num_bboxes=1, traffic_cone_barrier_bbox_status=None)]
        )
        device = torch.device("cpu")

        moved_with_status = with_status.to_device(device)
        moved_without_status = without_status.to_device(device)

        assert moved_with_status.gt_traffic_cone_barrier_bbox_status is not None
        self.assertEqual(moved_with_status.gt_traffic_cone_barrier_bbox_status.device, device)
        self.assertEqual(moved_with_status.gt_traffic_cone_barrier_bbox_status.tolist(), [True])
        self.assertIsNone(moved_without_status.gt_traffic_cone_barrier_bbox_status)


class TestModelGTBatchDetection2DCollation(unittest.TestCase):
    """Unit tests for the 2D detection part of ``ModelGTBatch.collate_gt_samples``."""

    def _build_sample(self, num_boxes: int | None) -> ModelGTSample:
        """Build a sample of one camera holding ``num_boxes`` 2D boxes, or none at all."""
        detection2d_gt_sample = (
            None
            if num_boxes is None
            else Detection2DGTSample(
                gt_bboxes_2d=[torch.ones((num_boxes, len(Box2DFieldIndex)))],
                gt_labels_2d=[torch.zeros(num_boxes, dtype=torch.int32)],
            )
        )
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            detection2d_gt_sample=detection2d_gt_sample,
        )

    def test_collates_and_moves_the_2d_boxes(self) -> None:
        """
        Input: two samples of one camera holding 2 and 1 boxes, collated with
        max_num_2d_gt_bboxes 3, then moved to the CPU.
        Expected: the batch carries the 2D boxes padded to the given size in
        detection2d_gt_batch, and to_device moves them with the rest of the batch.
        Check: the valid counts, the label shape, and the moved boxes equal the collated ones.
        """
        batch = ModelGTBatch.collate_gt_samples(
            [self._build_sample(2), self._build_sample(1)],
            max_num_3d_gt_bboxes=0,
            max_num_2d_gt_bboxes=3,
        )

        assert batch.detection2d_gt_batch is not None
        self.assertEqual(batch.detection2d_gt_batch.gt_valid_bboxes_2d.tolist(), [[2], [1]])
        self.assertEqual(batch.detection2d_gt_batch.gt_labels_2d.shape, (2, 1, 3))
        moved = batch.to_device(torch.device("cpu"))
        assert moved.detection2d_gt_batch is not None
        self.assertTrue(
            torch.equal(
                moved.detection2d_gt_batch.gt_bboxes_2d, batch.detection2d_gt_batch.gt_bboxes_2d
            )
        )

    def test_samples_without_2d_boxes_collate_to_none(self) -> None:
        """
        Input: two samples without 2D boxes, collated without max_num_2d_gt_bboxes.
        Expected: the 2D part of the batch is absent, so it needs no padding size.
        Check: detection2d_gt_batch is None.
        """
        batch = ModelGTBatch.collate_gt_samples(
            [self._build_sample(None), self._build_sample(None)],
            max_num_3d_gt_bboxes=0,
            max_num_2d_gt_bboxes=None,
        )

        self.assertIsNone(batch.detection2d_gt_batch)

    def test_rejects_2d_boxes_on_only_some_samples(self) -> None:
        """
        Input: a sample carrying 2D boxes next to a sample carrying none.
        Expected: the batch cannot hold 2D boxes for only some of its samples.
        Check: a ValueError naming detection2d_gt_sample is raised.
        """
        with self.assertRaisesRegex(ValueError, "detection2d_gt_sample"):
            ModelGTBatch.collate_gt_samples(
                [self._build_sample(1), self._build_sample(None)],
                max_num_3d_gt_bboxes=0,
                max_num_2d_gt_bboxes=3,
            )


class TestModelGTBatchFrameMetaCollation(unittest.TestCase):
    """Unit tests for the frame metadata part of ``ModelGTBatch.collate_gt_samples``."""

    def _build_ego2global(self, translation_x: float) -> torch.Tensor:
        ego2global = torch.eye(4, dtype=torch.float32)
        ego2global[0, 3] = translation_x
        return ego2global

    def _build_sample(
        self,
        frame_meta: FrameMetaSample | None,
        lidar_transformation_sample: LiDARTransformationSample | None = None,
    ) -> ModelGTSample:
        """Build a sample holding only frame metadata and an optional lidar augmentation."""
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            lidar_transformation_sample=lidar_transformation_sample,
            frame_meta=frame_meta,
        )

    def _collate(self, samples: Sequence[ModelGTSample]) -> FrameMetaBatch | None:
        return ModelGTBatch.collate_gt_samples(
            samples, max_num_3d_gt_bboxes=0, max_num_2d_gt_bboxes=None
        ).frame_meta_batch

    def test_sample_defaults_to_no_frame_meta(self) -> None:
        self.assertIsNone(self._build_sample(frame_meta=None).frame_meta)

    def test_collate_stacks_poses_and_scene_tokens_in_batch_order(self) -> None:
        samples = [
            self._build_sample(
                FrameMetaSample(self._build_ego2global(1.0), "db/scene_a/0", 0.0, key_frame=True)
            ),
            self._build_sample(
                FrameMetaSample(self._build_ego2global(2.0), "db/scene_b/1", 0.0, key_frame=True)
            ),
        ]

        frame_meta_batch = self._collate(samples)

        assert frame_meta_batch is not None
        self.assertEqual(tuple(frame_meta_batch.ego2globals.shape), (2, 4, 4))
        torch.testing.assert_close(frame_meta_batch.ego2globals[:, 0, 3], torch.tensor([1.0, 2.0]))
        self.assertEqual(list(frame_meta_batch.scene_tokens), ["db/scene_a/0", "db/scene_b/1"])

    def test_collate_follows_the_lidar_augmentation(self) -> None:
        # The augmentation moved the points by +5 m along x, so the augmented frame sits 5 m
        # further along x than the raw lidar frame and the map transform must undo that.
        augmentation = torch.eye(4, dtype=torch.float32)
        augmentation[0, 3] = 5.0
        sample = self._build_sample(
            FrameMetaSample(self._build_ego2global(1.0), "db/scene/0", 0.0, key_frame=True),
            LiDARTransformationSample(transformation_matrix=augmentation, transformation_order=[]),
        )

        frame_meta_batch = self._collate([sample])

        assert frame_meta_batch is not None
        expected = self._build_ego2global(1.0) @ torch.linalg.inv(augmentation)
        torch.testing.assert_close(frame_meta_batch.ego2globals[0], expected)
        # A point at the augmented origin maps to x = 1 - 5 in the map frame.
        origin = frame_meta_batch.ego2globals[0] @ torch.tensor([0.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(float(origin[0]), -4.0, places=5)

    def test_collate_without_frame_meta_leaves_it_none(self) -> None:
        self.assertIsNone(self._collate([self._build_sample(None), self._build_sample(None)]))

    def test_collate_rejects_partial_frame_meta(self) -> None:
        with_meta = self._build_sample(
            FrameMetaSample(self._build_ego2global(0.0), "db/s/0", 0.0, key_frame=True)
        )
        without_meta = self._build_sample(None)

        with self.assertRaisesRegex(ValueError, "frame_meta"):
            self._collate([with_meta, without_meta])
        with self.assertRaisesRegex(ValueError, "frame_meta"):
            self._collate([without_meta, with_meta])

    def test_to_device_moves_poses_and_keeps_tokens(self) -> None:
        batch = ModelGTBatch.collate_gt_samples(
            [
                self._build_sample(
                    FrameMetaSample(self._build_ego2global(3.0), "db/s/0", 0.0, key_frame=True)
                )
            ],
            max_num_3d_gt_bboxes=0,
            max_num_2d_gt_bboxes=None,
        )

        moved = batch.to_device(torch.device("cpu"))

        assert moved.frame_meta_batch is not None
        torch.testing.assert_close(moved.frame_meta_batch.ego2globals[0, 0, 3], torch.tensor(3.0))
        self.assertEqual(list(moved.frame_meta_batch.scene_tokens), ["db/s/0"])
        self.assertIsNone(batch.to_device(torch.device("cpu")).point_cloud_gt_batch)


if __name__ == "__main__":
    unittest.main()


class TestModelGTBatchSegmentation3DCollation(unittest.TestCase):
    """Collation of the semantic labels into the batch."""

    max_num_3d_gt_bboxes = 4

    def _build_sample(
        self, labels: Sequence[int] | None, num_points: int | None = None
    ) -> ModelGTSample:
        """Build a sample holding the semantic labels of its points, and optionally points."""
        segmentation3d_gt_sample = (
            None
            if labels is None
            else Segmentation3DGTSample(
                gt_semantic_mask=torch.tensor(labels, dtype=torch.int64),
                ignore_index=-1,
            )
        )
        point_cloud_data = (
            None
            if num_points is None
            else LiDARPoints(
                points=torch.zeros((num_points, 3), dtype=torch.float32),
                point_feature_names=[
                    PointFeatureName.X,
                    PointFeatureName.Y,
                    PointFeatureName.Z,
                ],
                timestamp=0.0,
            )
        )
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=point_cloud_data,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=segmentation3d_gt_sample,
        )

    def _collate(self, samples: Sequence[ModelGTSample]) -> Segmentation3DGTBatch | None:
        """Collate the samples and return the segmentation batch."""
        batch = ModelGTBatch.collate_gt_samples(
            gt_samples=samples,
            max_num_3d_gt_bboxes=self.max_num_3d_gt_bboxes,
            max_num_2d_gt_bboxes=None,
        )
        return batch.segmentation3d_gt_batch

    def test_collate_concatenates_the_labels_in_batch_order(self) -> None:
        batch = self._collate([self._build_sample([1, 2]), self._build_sample([3])])

        assert batch is not None
        self.assertEqual(batch.gt_semantic_masks.tolist(), [1, 2, 3])
        self.assertEqual(batch.batch_indices.tolist(), [0, 0, 1])

    def test_collate_keeps_one_label_per_point(self) -> None:
        batch = self._collate([self._build_sample([4, 5, 6])])

        assert batch is not None
        self.assertEqual(batch.gt_semantic_masks.shape[0], 3)
        self.assertEqual(batch.gt_semantic_masks.dtype, torch.int64)

    def test_collate_without_any_mask_leaves_it_none(self) -> None:
        self.assertIsNone(self._collate([self._build_sample(None), self._build_sample(None)]))

    def test_collate_rejects_a_partially_labelled_batch(self) -> None:
        with self.assertRaises(ValueError):
            self._collate([self._build_sample([1]), self._build_sample(None)])

    def test_collate_rejects_a_partially_labelled_batch_in_any_order(self) -> None:
        # Reading the availability off the first sample alone would drop the second sample's
        # labels without a word, so the whole batch decides
        with self.assertRaises(ValueError):
            self._collate([self._build_sample(None), self._build_sample([1])])

    def test_collate_rejects_a_sample_whose_counts_disagree(self) -> None:
        # The labels of a sample whose counts disagree would land on another sample's points
        with self.assertRaisesRegex(ValueError, "every point takes one label"):
            self._collate(
                [
                    self._build_sample([1], num_points=2),
                    self._build_sample([2, 3], num_points=1),
                ]
            )

    def test_collate_accepts_a_sample_with_one_label_per_point(self) -> None:
        batch = self._collate(
            [
                self._build_sample([1, 2], num_points=2),
                self._build_sample([3], num_points=1),
            ]
        )

        assert batch is not None
        self.assertEqual(batch.gt_semantic_masks.tolist(), [1, 2, 3])
        self.assertEqual(batch.batch_indices.tolist(), [0, 0, 1])

    def test_to_device_moves_the_labels_and_the_indices(self) -> None:
        batch = self._collate([self._build_sample([1, 2])])

        assert batch is not None
        moved = batch.to_device(torch.device("cpu"))

        self.assertEqual(moved.gt_semantic_masks.device.type, "cpu")
        self.assertEqual(moved.batch_indices.device.type, "cpu")


class TestModelGTBatchMotionCollation(unittest.TestCase):
    """Collation of the scenarios of the motion task into the batch."""

    def _build_sample(self, num_agents: int | None) -> ModelGTSample:
        """Build a sample holding the agent tracks of a scenario, or no scenario."""
        motion_gt_sample = (
            None
            if num_agents is None
            else MotionGTSample(
                agents=AgentTracksSample(
                    positions=torch.zeros(num_agents, 3, 3),
                    headings=torch.zeros(num_agents, 3),
                    velocities=torch.zeros(num_agents, 3, 2),
                    valid=torch.ones(num_agents, 3, dtype=torch.bool),
                    agent_types=torch.zeros(num_agents, dtype=torch.int64),
                    agent_roles=torch.zeros(num_agents, dtype=torch.int64),
                    track_ids=[str(index) for index in range(num_agents)],
                    current_step_index=1,
                    step_seconds=0.1,
                    ignore_index=-1,
                )
            )
        )
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            motion_gt_sample=motion_gt_sample,
        )

    def _collate(self, samples: Sequence[ModelGTSample]) -> MotionGTBatch | None:
        batch = ModelGTBatch.collate_gt_samples(
            gt_samples=samples, max_num_3d_gt_bboxes=None, max_num_2d_gt_bboxes=None
        )
        return batch.motion_gt_batch

    def test_sample_defaults_to_no_scenario(self) -> None:
        sample = self._build_sample(None)

        self.assertIsNone(sample.motion_source_sample)
        self.assertIsNone(sample.motion_gt_sample)

    def test_collate_pads_the_scenarios_in_batch_order(self) -> None:
        batch = self._collate([self._build_sample(1), self._build_sample(2)])

        assert batch is not None
        self.assertEqual(batch.batch_size, 2)
        self.assertEqual(batch.agents.mask.tolist(), [[True, False], [True, True]])
        self.assertEqual(batch.agents.track_ids, [["0"], ["0", "1"]])

    def test_collate_without_any_scenario_leaves_it_none(self) -> None:
        self.assertIsNone(self._collate([self._build_sample(None), self._build_sample(None)]))

    def test_collate_rejects_a_partial_batch(self) -> None:
        with self.assertRaises(ValueError):
            self._collate([self._build_sample(1), self._build_sample(None)])
        with self.assertRaises(ValueError):
            self._collate([self._build_sample(None), self._build_sample(1)])

    def test_to_device_moves_the_scenarios_and_keeps_none(self) -> None:
        batch = ModelGTBatch.collate_gt_samples(
            gt_samples=[self._build_sample(1)], max_num_3d_gt_bboxes=None, max_num_2d_gt_bboxes=None
        )
        moved = batch.to_device(torch.device("cpu"))
        self.assertEqual(moved.motion_gt_batch.agents.positions.device.type, "cpu")

        empty = ModelGTBatch.collate_gt_samples(
            gt_samples=[self._build_sample(None)],
            max_num_3d_gt_bboxes=None,
            max_num_2d_gt_bboxes=None,
        )
        self.assertIsNone(empty.to_device(torch.device("cpu")).motion_gt_batch)


class TestModelGTBatchPaddingMask(unittest.TestCase):
    """Unit tests for the padding flags of ``ModelGTBatch.collate_gt_samples``."""

    def _build_sample(self, is_padding: bool) -> ModelGTSample:
        """Build a sample holding one 3D box, flagged as padding or not."""
        bbox_params = torch.zeros((1, len(Box3DFieldIndex)), dtype=torch.float32)
        bbox_params[:, Box3DFieldIndex.LENGTH : Box3DFieldIndex.HEIGHT + 1] = 1.0
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=LidarBBoxes3D(
                bbox_params=bbox_params,
                bbox_labels=torch.zeros(1, dtype=torch.int32),
                bbox_label_names=["car"],
                bbox_num_lidar_points=torch.full((1,), 5, dtype=torch.int32),
                bbox_instance_ids=torch.zeros(1, dtype=torch.int64),
                bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
            ),
            segmentation3d_gt_sample=None,
            is_padding=is_padding,
        )

    def _collate(self, flags: Sequence[bool]) -> ModelGTBatch:
        """Collate one sample per flag, in order."""
        return ModelGTBatch.collate_gt_samples(
            [self._build_sample(is_padding) for is_padding in flags],
            max_num_3d_gt_bboxes=2,
            max_num_2d_gt_bboxes=None,
        )

    def test_sample_defaults_to_a_frame_of_the_split(self) -> None:
        """
        Input: a sample built without the padding flag.
        Expected: only the dataset stamps a sample as padding, so a sample serves a frame of
        the split by default.
        Check: the flag is False.
        """
        sample = ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )

        self.assertFalse(sample.is_padding)

    def test_collate_flags_the_padding_samples_in_batch_order(self) -> None:
        """
        Input: three samples, the middle one padding.
        Expected: the batch flags each sample at its position, so the loss, the metrics and the
        logged batch size can leave the padded one out, and counts the other two as real.
        Check: the padding mask and the number of real samples.
        """
        batch = self._collate([False, True, False])

        self.assertEqual(batch.padding_mask.dtype, torch.bool)
        self.assertEqual(batch.padding_mask.tolist(), [False, True, False])
        self.assertEqual(batch.num_supervised_samples(), 2)

    def test_collate_without_padding_gives_an_all_false_mask(self) -> None:
        """
        Input: two samples, neither of them padding.
        Expected: a batch without padding carries an all-False mask, the one way a batch says
        that none of its samples pads.
        Check: the mask is a tensor of two False values and both samples count as real.
        """
        batch = self._collate([False, False])

        self.assertEqual(batch.padding_mask.tolist(), [False, False])
        self.assertEqual(batch.num_supervised_samples(), 2)

    def test_a_batch_of_padding_slots_has_no_real_sample(self) -> None:
        """
        Input: two samples, both padding, as the last batch of a rank whose lanes all end
        early can be.
        Expected: such a batch still runs through the model, every rank keeping the same
        number of steps, but it holds no real sample.
        Check: the number of real samples is zero.
        """
        self.assertEqual(self._collate([True, True]).num_supervised_samples(), 0)

    def test_to_device_moves_the_padding_mask(self) -> None:
        """
        Input: a collated batch with one padding sample, moved to a device.
        Expected: the mask travels with the batch, so the model reads it on its own device.
        Check: the device and the values of the moved mask.
        """
        device = torch.device("cpu")

        moved = self._collate([True, False]).to_device(device)

        self.assertEqual(moved.padding_mask.device, device)
        self.assertEqual(moved.padding_mask.tolist(), [True, False])

    def test_counts_every_collated_sample_padding_included(self) -> None:
        """
        Input: three samples, one of them padding.
        Expected: the batch size is the number of collated samples, the padding slot
        included, as the model shapes its outputs per slot.
        Check: batch_size against the sample count, before and after a device move.
        """
        batch = self._collate([False, True, False])

        self.assertEqual(batch.batch_size, 3)
        self.assertEqual(batch.to_device(torch.device("cpu")).batch_size, 3)
