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

"""Tests of the device lidar fusion against the CPU LidarCameraFusion transform."""

from __future__ import annotations

import math
import unittest

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.geometry.images import ImageGTBatch
from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_point_cloud_batch,
)
from autoware_ml.preprocessing.camera.lidar_camera_fusion import LidarCameraFusionPreprocessor
from autoware_ml.transforms.camera_lidar.camera_lidar import LidarCameraFusion
from autoware_ml.types.geometry import PointFeatureName

HEIGHT, WIDTH = 60, 80
EGO_BOX = (-1.0, -1.0, -0.5, 1.0, 1.0, 1.0)


def _scene(seed: int) -> tuple[BaseImages, torch.Tensor]:
    """One camera looking along +x of the lidar from inside the ego box, and random points."""
    generator = torch.Generator().manual_seed(seed)
    intrinsics = torch.tensor([[40.0, 0.0, 40.0], [0.0, 40.0, 30.0], [0.0, 0.0, 1.0]])[None]
    # Augmented intrinsics as a crop of 3 and 5 pixels would leave them
    augmented = intrinsics.clone()
    augmented[0, 0, 2] -= 3.0
    augmented[0, 1, 2] -= 5.0
    # lidar x forward, y left, z up -> camera x right, y down, z forward, slightly turned
    base = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    angle = math.radians(2.0)
    turn = torch.tensor(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ]
    )
    lidar2cam = torch.eye(4)
    lidar2cam[:3, :3] = turn @ base
    lidar2cam[:3, 3] = -(turn @ base) @ torch.tensor([0.5, 0.1, 0.6])  # camera inside the ego box
    lidar2cams = lidar2cam[None]
    images = BaseImages(
        images=torch.rand((1, 3, HEIGHT, WIDTH), generator=generator),
        timestamps=torch.zeros(1, dtype=torch.float64),
        camera_intrinsics=intrinsics,
        camera_names=["camera0"],
        lidar2images=compose_lidar2images(augmented, lidar2cams),
        lidar2cams=lidar2cams,
        distortion_models=["plumb_bob"],
        distortion_coefficients=[torch.zeros(0)],
        augmented_camera_intrinsics=augmented,
        image_augmentation_matrices=torch.eye(4)[None],
    )
    far = torch.rand((4000, 3), generator=generator) * torch.tensor(
        [60.0, 40.0, 6.0]
    ) + torch.tensor([1.5, -20.0, -2.0])
    behind = torch.rand((300, 3), generator=generator) * torch.tensor(
        [10.0, 10.0, 3.0]
    ) - torch.tensor([12.0, 5.0, 1.0])
    near_box = torch.rand((300, 3), generator=generator) * torch.tensor(
        [4.0, 4.0, 2.0]
    ) - torch.tensor([2.0, 2.0, 0.5])
    xyz = torch.cat([far, behind, near_box])
    intensity = torch.rand((xyz.shape[0], 1), generator=generator) * 1.2  # some above 1, clipped
    return images, torch.cat([xyz, intensity], dim=1).to(torch.float32)


def _cpu(images: BaseImages, points: torch.Tensor, from_drawing: bool = False) -> torch.Tensor:
    sample = ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=None,
        point_cloud_data=LiDARPoints(
            points=points,
            point_feature_names=[
                PointFeatureName.X,
                PointFeatureName.Y,
                PointFeatureName.Z,
                PointFeatureName.INTENSITY,
            ],
            timestamp=0.0,
        ),
        camera_image_data=images,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=None,
    )
    fusion = LidarCameraFusion(ego_box=EGO_BOX, occlusion_from_drawing_transform=from_drawing)
    return fusion(sample).camera_image_data.depth_maps


def _device(
    images: list[BaseImages],
    points: list[torch.Tensor],
    device: torch.device,
    is_training: bool = True,
    occlusion_from_drawing_transform: bool = False,
) -> torch.Tensor:
    image_batch = ImageGTBatch.collate_gt_samples(images)
    assert image_batch is not None
    batch = build_batch_inputs(point_cloud=build_point_cloud_batch(points), images=image_batch)
    batch = batch.model_copy(
        update={
            "image_data": batch.image_data.to_device(device),
            "multi_task_gt_batch": batch.multi_task_gt_batch.to_device(device),
        }
    )
    fusion = LidarCameraFusionPreprocessor(
        ego_box=EGO_BOX, occlusion_from_drawing_transform=occlusion_from_drawing_transform
    )
    return fusion(batch, is_training=is_training).image_data.depth_maps.cpu()


def _with_noise(images: BaseImages) -> BaseImages:
    """The same camera with a 30 cm, 1 degree misalignment composed into its extrinsics."""
    noise = torch.eye(4)
    angle = math.radians(1.0)
    noise[:3, :3] = torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    noise[:3, 3] = torch.tensor([0.3, 0.0, 0.2])
    lidar2cams = noise[None] @ images.lidar2cams
    return images.model_copy(
        update={
            "noises": noise[None],
            "lidar2cams": lidar2cams,
            "lidar2images": compose_lidar2images(images.augmented_camera_intrinsics, lidar2cams),
        }
    )


class TestLidarCameraFusionPreprocessor(unittest.TestCase):
    def devices(self) -> list[torch.device]:
        return [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])

    def test_matches_the_cpu_fusion_pixel_for_pixel(self) -> None:
        """
        Input: random scenes with points in front, behind and inside the ego box, intensities
            above one, augmented intrinsics and a camera inside the ego box, one per batch.
        Expected: the device channels equal the CPU LidarCameraFusion channels exactly.
        Check: torch.equal on depth and intensity, on every available device.
        """
        for seed in range(3):
            images, points = _scene(seed)
            reference = _cpu(images, points)
            self.assertGreater(int((reference[0, 0] > 0).sum()), 100)
            for device in self.devices():
                with self.subTest(seed=seed, device=str(device)):
                    self.assertTrue(torch.equal(_device([images], [points], device)[0], reference))

    def test_a_batch_matches_every_sample_drawn_alone(self) -> None:
        """
        Input: three scenes with different point counts in one batch.
        Expected: every sample's channels equal its CPU channels, so painting the batch in one
            pass mixes nothing between samples.
        Check: torch.equal per sample, on every available device.
        """
        scenes = [_scene(seed) for seed in range(3)]
        scenes[1] = (scenes[1][0], scenes[1][1][:2500])
        references = [_cpu(images, points) for images, points in scenes]
        for device in self.devices():
            output = _device(
                [images for images, _ in scenes], [points for _, points in scenes], device
            )
            for index, reference in enumerate(references):
                with self.subTest(device=str(device), sample=index):
                    self.assertTrue(torch.equal(output[index], reference))

    def test_removes_the_noise_to_place_the_camera(self) -> None:
        """
        Input: a miscalibrated sample next to a calibrated one, in training and in evaluation.
        Expected: the camera of the ego occlusion is placed with the noise removed, as
            LidarCameraFusion does, in every mode.
        Check: torch.equal against the CPU fusion, and the camera center with the noise removed
            is that of the calibrated camera.
        """
        images, points = _scene(1)
        noisy = _with_noise(images)
        for device in self.devices():
            for is_training in (True, False):
                output = _device([noisy, images], [points, points], device, is_training=is_training)
                with self.subTest(device=str(device), is_training=is_training):
                    self.assertTrue(torch.equal(output[0], _cpu(noisy, points)))
                    self.assertTrue(torch.equal(output[1], _cpu(images, points)))
        fusion = LidarCameraFusionPreprocessor(ego_box=EGO_BOX)
        torch.testing.assert_close(
            torch.from_numpy(fusion.camera_frames(noisy.lidar2cams, noisy.noises)[0][0]),
            torch.from_numpy(fusion.camera_frames(images.lidar2cams, None)[0][0]),
        )
        self.assertGreater(
            float(
                abs(
                    fusion.camera_frames(noisy.lidar2cams, None)[0][0]
                    - fusion.camera_frames(images.lidar2cams, None)[0][0]
                ).max()
            ),
            0.1,
        )

    def test_training_option_places_the_camera_with_the_drawing_extrinsics(self) -> None:
        """
        Input: a miscalibrated sample next to a calibrated one, with
            occlusion_from_drawing_transform set, in training and in evaluation.
        Expected: training batches place the camera of the ego occlusion with the drawing
            extrinsics, as LidarCameraFusion(occlusion_from_drawing_transform=True); evaluation
            batches still remove the noise.
        Check: torch.equal against the matching CPU setting.
        """
        images, points = _scene(1)
        noisy = _with_noise(images)
        for device in self.devices():
            training = _device(
                [noisy, images],
                [points, points],
                device,
                True,
                occlusion_from_drawing_transform=True,
            )
            evaluation = _device(
                [noisy, images],
                [points, points],
                device,
                False,
                occlusion_from_drawing_transform=True,
            )
            with self.subTest(device=str(device)):
                self.assertTrue(torch.equal(training[0], _cpu(noisy, points, from_drawing=True)))
                self.assertTrue(torch.equal(training[1], _cpu(images, points, from_drawing=True)))
                self.assertTrue(torch.equal(evaluation[0], _cpu(noisy, points)))

    def test_brighter_point_wins_an_exact_depth_tie(self) -> None:
        """
        Input: two points at the same place with intensities 0.2 and 0.7.
        Expected: their pixels carry the brighter intensity, independent of the point order.
        Check: the maximum of the intensity channel for both orders.
        """
        images, _ = _scene(0)
        twin = torch.tensor([[10.0, 0.0, 0.6, 0.2], [10.0, 0.0, 0.6, 0.7]])
        for points in (twin, twin.flip(0)):
            channels = _device([images], [points], torch.device("cpu"))[0]
            self.assertAlmostEqual(float(channels[0, 1].max()), 0.7, places=6)

    def test_passes_a_batch_with_depth_maps(self) -> None:
        """
        Input: a batch whose images already carry depth maps.
        Expected: the batch is returned unchanged.
        Check: identity of the returned object.
        """
        images, points = _scene(0)
        fused = images.model_copy(update={"depth_maps": torch.zeros((1, 2, HEIGHT, WIDTH))})
        image_batch = ImageGTBatch.collate_gt_samples([fused])
        batch = build_batch_inputs(
            point_cloud=build_point_cloud_batch([points]), images=image_batch
        )
        self.assertIs(LidarCameraFusionPreprocessor()(batch, is_training=False), batch)


if __name__ == "__main__":
    unittest.main()
