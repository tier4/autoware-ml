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

"""Tests of the calibration status classifier's export specification."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from autoware_ml.dataclasses.geometry.images import ImageGTBatch
from autoware_ml.models.calibration_status.calibration_status import (
    CalibrationStatusClassifier,
    _CalibrationStatusExportModule,
)
from autoware_ml.models.common.backbones.resnet import ResNet18
from autoware_ml.models.common.heads.linear_cls_head import LinearClsHead
from autoware_ml.models.common.necks.global_average_pooling import GlobalAveragePooling
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.tests.batch_inputs_fixtures import build_batch_inputs
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor

BATCH_SIZE = 2
NUM_CAMERAS = 3
NUM_IMAGE_CHANNELS = 3
NUM_DEPTH_CHANNELS = 2
HEIGHT = 4
WIDTH = 6
NUM_CLASSES = 2


class _Head(nn.Module):
    """A classifier over the pooled features with the ``predict`` the model calls."""

    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(NUM_IMAGE_CHANNELS + NUM_DEPTH_CHANNELS, NUM_CLASSES)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.classifier(feats.mean(dim=(2, 3)))

    def predict(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.softmax(dim=1)


def _image_batch() -> ImageGTBatch:
    return ImageGTBatch(
        images=torch.rand(BATCH_SIZE, NUM_CAMERAS, NUM_IMAGE_CHANNELS, HEIGHT, WIDTH),
        depth_maps=torch.rand(BATCH_SIZE, NUM_CAMERAS, NUM_DEPTH_CHANNELS, HEIGHT, WIDTH),
        camera_intrinsics=torch.eye(3).expand(BATCH_SIZE, NUM_CAMERAS, 3, 3),
        image_augmentation_matrices=torch.eye(4).expand(BATCH_SIZE, NUM_CAMERAS, 4, 4),
        lidar2images=torch.eye(4).expand(BATCH_SIZE, NUM_CAMERAS, 4, 4),
        lidar2cams=torch.eye(4).expand(BATCH_SIZE, NUM_CAMERAS, 4, 4),
        calibration_statuses=torch.zeros(BATCH_SIZE, NUM_CAMERAS, dtype=torch.long),
    )


class TestCalibrationStatusExportSpec(unittest.TestCase):
    def test_export_spec_declares_the_node_names_and_the_image_axes(self) -> None:
        """
        Input: a batch of two samples with three cameras, images and depth maps.
        Expected: the spec names the tensors the node binds, ``input`` and ``output``, declares
            the image height and width dynamic, and traces one fused image per camera.
        Check: the export spec of ``build_export_specs``.
        """
        model = CalibrationStatusClassifier(
            backbone=nn.Identity(),
            neck=nn.Identity(),
            head=_Head(),
            log_dict_configs=LogDictConfigs(prog_bar=False),
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        )

        spec = model.build_export_specs(build_batch_inputs(images=_image_batch()))["end_to_end"]

        self.assertIsInstance(spec.module, _CalibrationStatusExportModule)
        self.assertEqual(spec.input_names, ["input"])
        self.assertEqual(spec.output_names, ["output"])
        self.assertEqual(spec.dynamic_axes, {"input": {2: "height", 3: "width"}})
        (fused_images,) = spec.args
        self.assertEqual(
            tuple(fused_images.shape),
            (BATCH_SIZE * NUM_CAMERAS, NUM_IMAGE_CHANNELS + NUM_DEPTH_CHANNELS, HEIGHT, WIDTH),
        )
        self.assertEqual(
            tuple(spec.module(fused_images).shape), (BATCH_SIZE * NUM_CAMERAS, NUM_CLASSES)
        )


class TestCalibrationStatusChannelsLast(unittest.TestCase):
    def test_channels_last_keeps_the_logits_and_the_weights(self) -> None:
        """
        Input: one ResNet18 classifier built twice from the same weights, with and without
            channels_last, and a batch of fused images.
        Expected: the same state dict keys and values, the backbone weights in channels-last
            memory, logits equal up to float rounding, and an export backbone with the same
            weights in the default memory format.
        Check: state dict equality, the memory format of the first convolution, allclose, the
            export spec's backbone.
        """

        def build(channels_last: bool) -> CalibrationStatusClassifier:
            torch.manual_seed(0)
            return CalibrationStatusClassifier(
                backbone=ResNet18(in_channels=NUM_IMAGE_CHANNELS + NUM_DEPTH_CHANNELS),
                neck=GlobalAveragePooling(),
                head=LinearClsHead(
                    num_classes=NUM_CLASSES, in_channels=512, loss=nn.CrossEntropyLoss(), topk=[1]
                ),
                log_dict_configs=LogDictConfigs(prog_bar=False),
                data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
                channels_last=channels_last,
            ).eval()

        plain, fast = build(False), build(True)
        for (key, value), (other_key, other) in zip(
            plain.state_dict().items(), fast.state_dict().items(), strict=True
        ):
            self.assertEqual(key, other_key)
            self.assertTrue(torch.equal(value, other))
        first_convolution = next(fast.backbone.parameters())
        self.assertTrue(first_convolution.is_contiguous(memory_format=torch.channels_last))
        images = _image_batch()._replace(
            images=torch.rand(BATCH_SIZE, NUM_CAMERAS, NUM_IMAGE_CHANNELS, 64, 96),
            depth_maps=torch.rand(BATCH_SIZE, NUM_CAMERAS, NUM_DEPTH_CHANNELS, 64, 96),
        )
        batch = build_batch_inputs(images=images)
        with torch.no_grad():
            expected = plain(batch).calibration_status().logits
            actual = fast(batch).calibration_status().logits
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

        # The export takes a copy of the backbone in the default memory format and leaves the
        # training model in channels-last memory.
        exported = fast.build_export_spec(batch).module
        for (key, value), (_, other) in zip(
            plain.backbone.state_dict().items(), exported.backbone.state_dict().items(), strict=True
        ):
            self.assertTrue(torch.equal(value, other), key)
            self.assertTrue(other.is_contiguous(), key)
        self.assertTrue(first_convolution.is_contiguous(memory_format=torch.channels_last))
