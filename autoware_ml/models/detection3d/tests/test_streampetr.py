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

"""Unit tests for the native StreamPETR detector."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from jaxtyping import Float32, Float64, Int64
import numpy as np
from omegaconf import OmegaConf
import onnxruntime
import torch
import torch.nn as nn

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTBatch, Detection2DGTSample
from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch
from autoware_ml.dataclasses.geometry.images import ImageGTBatch
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.deployment.graphs import run_deployment_in_torch
from autoware_ml.metrics.base import EvalStage, MetricFilter, MetricRange, MetricSuite
from autoware_ml.metrics.eval_output import EvalOutput, MetricRequirements
from autoware_ml.models.common.necks.lss_fpn import GeneralizedLSSFPN
from autoware_ml.models.detection2d.heads.focal2d import FocalHead2D
from autoware_ml.models.detection3d.heads.streampetr import StreamPETRHead
from autoware_ml.models.detection3d.streampetr import StreamPETRDetection3DModel, _ground_truth
from autoware_ml.models.detection3d.task_modules.assigners import HungarianAssigner3D
from autoware_ml.models.detection3d.task_modules.bbox_coders import NMSFreeBBoxCoder3D
from autoware_ml.models.detection3d.task_modules.partial_annotations import PartialAnnotations
from autoware_ml.models.detection3d.task_modules.match_costs import (
    BBox3DL1Cost,
    ClassificationCost,
    IoU3DCost,
)
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_detection3d_gt_batch,
)
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.types.geometry import Box2DFieldIndex
from autoware_ml.utils.deploy import ExportSpec, export_to_onnx

NUM_CAMS = 6
IMAGE_HW = (96, 160)
#: Feature map of ``IMAGE_HW`` on the tiny backbone, at the stride of 8 the head takes.
FEATURE_HW = (12, 20)
CLASS_NAMES = ["car", "traffic_cone", "barrier"]


_FeatureMap = Float32[torch.Tensor, "batch_size channels feature_height feature_width"]
_Images = Float32[torch.Tensor, "batch_size num_cams 3 height width"]
_CameraMatrices = Float32[torch.Tensor, "batch_size num_cams 3 3"]
_CameraTransforms = Float32[torch.Tensor, "batch_size num_cams 4 4"]
_Poses = Float32[torch.Tensor, "batch_size 4 4"]
_CollatedBoxes = Float32[torch.Tensor, "num_boxes 10"]
_Labels = Int64[torch.Tensor, " num_boxes"]


class _TinyMultiScaleBackbone(torch.nn.Module):
    """Stride-8, 16 and 32 maps of 128, 256 and 512 channels, as a multi-scale backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.stage1 = torch.nn.Conv2d(3, 128, kernel_size=8, stride=8)
        self.stage2 = torch.nn.Conv2d(128, 256, kernel_size=2, stride=2)
        self.stage3 = torch.nn.Conv2d(256, 512, kernel_size=2, stride=2)

    def forward(
        self, x: Float32[torch.Tensor, "batch_size 3 height width"]
    ) -> tuple[_FeatureMap, _FeatureMap, _FeatureMap]:
        """Return the three maps of ``x``, finest first.

        Args:
            x: Images ``(B, 3, H, W)``.

        Returns:
            The stride-8, stride-16 and stride-32 feature maps.
        """
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5


class _ResetCountingSuite(MetricSuite[None]):
    """A stateless suite that only counts how often it is reset."""

    prefix = "fake"

    def __init__(self) -> None:
        super().__init__(components=[])
        self.resets = 0

    def runs_at(self, stage: EvalStage) -> bool:
        del stage
        return True

    def reset(self) -> None:
        super().reset()
        self.resets += 1

    def update(self, eval_output: EvalOutput) -> None:
        del eval_output

    def state_for(self, metric_range: MetricRange | None, metric_filter: MetricFilter) -> None:
        """Give no state: the suite only counts its resets.

        Args:
            metric_range: The range of the state, unused.
            metric_filter: The filter of the state, unused.
        """
        del metric_range, metric_filter

    def requirements(self) -> MetricRequirements:
        return MetricRequirements()


def _build_model(
    metric_suites: Sequence[MetricSuite] | None = None,
    auxiliary_2d_head: FocalHead2D | None = None,
    partial_annotations: PartialAnnotations | None = None,
    class_names: Sequence[str] = CLASS_NAMES,
) -> StreamPETRDetection3DModel:
    """Build a small StreamPETR on the tiny backbone, without preprocessing.

    Args:
        metric_suites: Metric suites the model evaluates, if any.
        auxiliary_2d_head: The auxiliary 2D head, ``None`` to train without it.
        partial_annotations: The partially annotated classes, ``None`` to supervise every class.
        class_names: Classes of the detection head.

    Returns:
        The model.
    """
    return StreamPETRDetection3DModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        img_backbone=_TinyMultiScaleBackbone(),
        img_neck=GeneralizedLSSFPN(in_channels=[128, 256, 512], out_channels=128),
        bbox_head=_build_head(class_names=class_names),
        log_dict_configs=LogDictConfigs(prog_bar=False),
        image_size=IMAGE_HW,
        auxiliary_2d_head=auxiliary_2d_head,
        metric_suites=metric_suites,
        partial_annotations=partial_annotations,
    )


def _cone_barrier_annotations(class_names: Sequence[str] = CLASS_NAMES) -> PartialAnnotations:
    """Give traffic cones and barriers as annotated only where the frame's status says so.

    Args:
        class_names: Classes of the detection head.

    Returns:
        The partial annotations of the two classes.
    """
    return PartialAnnotations(class_names, ["traffic_cone", "barrier"])


def _build_head(
    memory_len: int = 32,
    topk_proposals: int = 8,
    num_propagated: int = 8,
    class_names: Sequence[str] = CLASS_NAMES,
) -> StreamPETRHead:
    """Build a small StreamPETR head with denoising queries on the +-10 m range.

    Args:
        memory_len: Entries of the temporal memory bank.
        topk_proposals: Proposals of every frame that enter the bank.
        num_propagated: Bank entries that extend the queries of the next frame.
        class_names: Classes of the head.

    Returns:
        The head.
    """
    return StreamPETRHead(
        class_names=class_names,
        in_channels=128,
        hidden_dim=128,
        num_queries=32,
        num_decoder_layers=3,
        num_heads=4,
        feedforward_channels=256,
        memory_len=memory_len,
        topk_proposals=topk_proposals,
        num_propagated=num_propagated,
        with_dn=True,
        with_ego_pos=True,
        depth_num=8,
        LID=True,
        position_range=[-12.0, -12.0, -6.0, 12.0, 12.0, 6.0],
        scalar=2,
        noise_scale=0.5,
        dn_weight=1.0,
        split=0.5,
        bbox_coder=NMSFreeBBoxCoder3D(
            pc_range=[-10.0, -10.0, -5.0, 10.0, 10.0, 5.0],
            post_center_range=[-12.0, -12.0, -6.0, 12.0, 12.0, 6.0],
            score_threshold=0.01,
            max_num=16,
        ),
        assigner=HungarianAssigner3D(
            cls_cost=ClassificationCost(weight=2.0),
            reg_cost=BBox3DL1Cost(
                weight=0.25, code_weights=(2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)
            ),
            iou_cost=IoU3DCost(weight=0.0),
            point_cloud_range=[-10.0, -10.0, -5.0, 10.0, 10.0, 5.0],
        ),
        point_cloud_range=[-10.0, -10.0, -5.0, 10.0, 10.0, 5.0],
        code_weights=[2.0, 2.0] + [1.0] * 8,
    )


def _build_images(
    img: _Images,
    camera_intrinsics: _CameraMatrices | None = None,
    pixel_affines: _CameraMatrices | None = None,
    lidar2cams: _CameraTransforms | None = None,
) -> ImageGTBatch:
    """Image batch for the given images, identity calibration by default.

    ``lidar2images`` is composed from the augmented intrinsics as the loaders do.

    Args:
        img: Images ``(B, N, 3, H, W)``.
        camera_intrinsics: Raw intrinsics of every camera, the identity if ``None``.
        pixel_affines: Image-space augmentations applied to the raw pixels, the identity if
            ``None``.
        lidar2cams: Lidar-to-camera extrinsics, the identity if ``None``.

    Returns:
        The image batch.
    """
    batch_size, num_cams = img.shape[:2]
    identity_4x4 = torch.eye(4).expand(batch_size, num_cams, 4, 4).clone()
    if camera_intrinsics is None:
        camera_intrinsics = torch.eye(3).expand(batch_size, num_cams, 3, 3).clone()
    if pixel_affines is None:
        pixel_affines = torch.eye(3).expand(batch_size, num_cams, 3, 3).clone()
    if lidar2cams is None:
        lidar2cams = identity_4x4.clone()
    augmentation_matrices = identity_4x4.clone()
    augmentation_matrices[..., :2, :2] = pixel_affines[..., :2, :2]
    augmentation_matrices[..., :2, 3] = pixel_affines[..., :2, 2]
    augmented_intrinsics = pixel_affines @ camera_intrinsics
    homogeneous_intrinsics = identity_4x4.clone()
    homogeneous_intrinsics[..., :3, :3] = augmented_intrinsics
    return ImageGTBatch(
        images=img,
        depth_maps=None,
        camera_intrinsics=camera_intrinsics,
        image_augmentation_matrices=augmentation_matrices,
        lidar2images=homogeneous_intrinsics @ lidar2cams,
        lidar2cams=lidar2cams,
        calibration_statuses=None,
    )


def _resize_crop_flip_affines(batch_size: int) -> _CameraMatrices:
    """Per-camera pixel affines of a resize, a bottom crop and a flip of every other camera.

    Args:
        batch_size: Samples of the batch.

    Returns:
        The affines ``(B, N, 3, 3)``.
    """
    affines = torch.eye(3).repeat(batch_size, NUM_CAMS, 1, 1)
    for index in range(NUM_CAMS):
        scale = 0.5 + 0.01 * index
        affines[:, index, 0, 0] = scale
        affines[:, index, 1, 1] = scale
        affines[:, index, 1, 2] = -20.0 - index
        if index % 2 == 1:
            flip = torch.tensor([[-1.0, 0.0, IMAGE_HW[1] - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            affines[:, index] = flip @ affines[:, index]
    return affines


def _build_frame_meta(
    timestamps: Sequence[float],
    scene_tokens: Sequence[str] | None = None,
    ego2globals: _Poses | None = None,
) -> FrameMetaBatch:
    """Frame metadata of one frame per lane.

    Args:
        timestamps: Sample time of every frame in seconds.
        scene_tokens: Scene of every frame, a scene of its own per frame if ``None``.
        ego2globals: Lidar-to-map pose of every frame, the identity if ``None``.

    Returns:
        The frame metadata.
    """
    batch_size = len(timestamps)
    return FrameMetaBatch(
        ego2globals=torch.eye(4).repeat(batch_size, 1, 1) if ego2globals is None else ego2globals,
        scene_tokens=list(scene_tokens or [f"db/scene_{index}/0" for index in range(batch_size)]),
        timestamps=torch.tensor(timestamps, dtype=torch.float64),
        lanelet_map_paths=[None] * batch_size,
    )


def _build_batch_inputs(
    img: _Images,
    timestamps: Sequence[float] | None = None,
    scene_tokens: Sequence[str] | None = None,
    gt_boxes: Sequence[_CollatedBoxes] | None = None,
    gt_labels: Sequence[_Labels] | None = None,
    ego2globals: _Poses | None = None,
) -> ModelBatchInputs:
    """Typed model inputs of one frame per lane, with identity calibration.

    Args:
        img: Images ``(B, N, 3, H, W)``.
        timestamps: Sample time of every frame in seconds, 0 if ``None``.
        scene_tokens: Scene of every frame, a scene of its own per frame if ``None``.
        gt_boxes: 10-wide collated boxes of every sample, no ground truth if ``None``.
        gt_labels: Labels of every sample, no ground truth if ``None``.
        ego2globals: Lidar-to-map pose of every frame, the identity if ``None``.

    Returns:
        The model inputs.
    """
    batch_size = img.shape[0]
    detection = None
    if gt_boxes is not None and gt_labels is not None:
        detection = build_detection3d_gt_batch(gt_boxes, gt_labels)
    return build_batch_inputs(
        detection=detection,
        images=_build_images(img),
        frame_meta=_build_frame_meta(
            [0.0] * batch_size if timestamps is None else timestamps, scene_tokens, ego2globals
        ),
    )


def _collated_box(*values: float) -> Float32[torch.Tensor, "1 10"]:
    """One collated box.

    Args:
        values: The ten fields ``[x, y, z, l, w, h, yaw, vx, vy, vz]``.

    Returns:
        The box ``(1, 10)``.
    """
    return torch.tensor([values], dtype=torch.float32)


class TestStreamPETRModel(unittest.TestCase):
    """The forward pass, the ground truth, the steps, the checkpoint keys and the stream memory."""

    def test_streampetr_forward_returns_per_layer_decoder_outputs(self) -> None:
        """Test that the forward returns the logits and boxes of every decoder layer and query.

        Input: two samples of six random camera images, each the first frame of its own scene.
        Expected: the head returns the class logits and the boxes of every decoder layer for the 32
        learnable queries and the 8 propagated from the temporal memory, ``(3, 2, 40, 3)`` and
        ``(3, 2, 40, 10)`` with the three-layer test head.
        Check: compare the shapes of the two head outputs.
        """
        model = _build_model()
        outputs = model(_build_batch_inputs(torch.randn(2, NUM_CAMS, 3, *IMAGE_HW)))

        head_outputs = outputs.detection3d().streampetr_head()
        # 3 decoder layers x (32 learnable queries + 8 propagated from the temporal memory).
        self.assertEqual(head_outputs.all_cls_scores.shape, (3, 2, 40, 3))
        self.assertEqual(head_outputs.all_bbox_preds.shape, (3, 2, 40, 10))

    def test_forward_reads_the_stream_metadata_of_the_batch(self) -> None:
        """Test that the forward remembers the scene and float64 time and stores the frame pose.

        Input: two frames of one lane in the same scene, 0.1 s apart at an epoch time of 1.7e9 s,
        the second one 65 km from the map origin.
        Expected: the head remembers the scene and the float64 time of the last frame, and leads the
        map-frame bank with an entry carrying the second frame's pose.
        Check: the remembered scene tokens, the dtype of the remembered times and the first bank
        pose.
        """
        model = _build_model().eval()
        head = model.bbox_head
        ego2global = torch.eye(4)
        ego2global[:3, 3] = torch.tensor([65460.2, 675.7, 715.4])
        img = torch.randn(1, NUM_CAMS, 3, *IMAGE_HW)

        with torch.no_grad():
            model(_build_batch_inputs(img, timestamps=[1.7e9], scene_tokens=["db/scene_a/0"]))
            model(
                _build_batch_inputs(
                    img,
                    timestamps=[1.7e9 + 0.1],
                    scene_tokens=["db/scene_a/0"],
                    ego2globals=ego2global.unsqueeze(0),
                ),
            )

        self.assertEqual(head.stream_continuity.scene_tokens, ["db/scene_a/0"])
        self.assertEqual(head.stream_continuity.timestamps.dtype, torch.float64)
        # The bank is stored in the map frame, so the stored pose is the frame's pose.
        torch.testing.assert_close(head.memory_bank.egopose[0, 0], ego2global)

    def test_checkpoint_keys_keep_the_image_encoder_prefixes(self) -> None:
        """Test that the image weights keep the checkpoint prefixes of the image encoder.

        Input: the state dict of the test model.
        Expected: every weight outside the head lives under ``image_feature_extractor.img_backbone``
        or ``image_feature_extractor.img_neck``, the prefixes by which trained checkpoints and the
        AWML converter name the image weights.
        Check: the two-level prefixes of the keys outside ``bbox_head`` are exactly those two.
        """
        keys = _build_model().state_dict()

        encoder_prefixes = {
            ".".join(key.split(".")[:2]) for key in keys if not key.startswith("bbox_head.")
        }

        self.assertEqual(
            encoder_prefixes,
            {
                "image_feature_extractor.img_backbone",
                "image_feature_extractor.img_neck",
            },
        )

    def test_forward_rejects_a_batch_without_images_or_frame_meta(self) -> None:
        """Test that the forward refuses a batch without frame metadata.

        Input: a batch that carries the images but no frame metadata.
        Expected: without the scene and the time of every frame the memory cannot tell a continuing
        stream from a new one, so the forward refuses the batch instead of guessing.
        Check: a ValueError naming the images and the frame metadata is raised.
        """
        model = _build_model()
        with self.assertRaisesRegex(ValueError, "images and the frame metadata"):
            model(build_batch_inputs(images=_build_images(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW))))

    def test_ground_truth_drops_the_vertical_velocity(self) -> None:
        """Test that the ground truth conversion drops the vertical velocity.

        Input: one collated ground truth box ``[x, y, z, l, w, h, yaw, vx, vy, vz]`` with label 1.
        Expected: the head regresses ``[x, y, z, l, w, h, yaw, vx, vy]``, so the conversion drops
        the vertical velocity, keeps the other fields in order and hands the labels over as int64.
        Check: compare the converted box and read the dtype of the labels.
        """
        gt_detections = build_detection3d_gt_batch(
            [_collated_box(1.0, 2.0, 0.5, 4.0, 2.0, 1.5, 0.2, 0.3, 0.4, 0.9)], [torch.tensor([1])]
        )

        gt_boxes, gt_labels = _ground_truth(gt_detections, torch.zeros(1, dtype=torch.bool))

        # The head regresses [x, y, z, l, w, h, yaw, vx, vy]; the vertical velocity is dropped.
        torch.testing.assert_close(
            gt_boxes[0], torch.tensor([[1.0, 2.0, 0.5, 4.0, 2.0, 1.5, 0.2, 0.3, 0.4]])
        )
        self.assertEqual(gt_labels[0].dtype, torch.int64)

    def test_a_training_forward_seeds_denoising_queries_and_predicts(self) -> None:
        """Test that a training forward seeds denoising queries and decodes one prediction per sample.

        Input: a training batch of two samples of which only the first carries a box.
        Expected: the forward seeds the denoising queries with that box, the loss is finite and
        backpropagates, and the decode returns one typed prediction per sample, the contract the
        metric suite consumes.
        Check: the loss is finite, the outputs carry denoising queries, and the decode returns two
        ``Detection3DSamplePredictions``.
        """
        model = _build_model().train()
        batch_inputs = _build_batch_inputs(
            torch.randn(2, NUM_CAMS, 3, *IMAGE_HW),
            gt_boxes=[
                _collated_box(0.0, 0.0, 0.5, 4.0, 2.0, 1.5, 0.2, 0.0, 0.0, 0.0),
                torch.zeros(0, 10),
            ],
            gt_labels=[torch.tensor([1]), torch.zeros(0, dtype=torch.int64)],
        )

        outputs = model(batch_inputs)
        loss = model.compute_metrics(batch_inputs, outputs)["loss"]
        loss.backward()
        predictions = model.decode_outputs(batch_inputs, outputs)

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(outputs.detection3d().streampetr_head().denoising)
        self.assertEqual(len(predictions.detection3d_predictions), 2)
        for prediction in predictions.detection3d_predictions:
            self.assertIsInstance(prediction, Detection3DSamplePredictions)

    def test_build_eval_output_pairs_predictions_with_ground_truth(self) -> None:
        """Test that the eval output pairs a frame's predictions with its ground truth and scene.

        Input: one eval frame with one ground truth box.
        Expected: the eval output pairs the predictions of the frame with its ground truth boxes, in
        the 10-wide collated layout, and with its scene token.
        Check: the eval output holds one frame, with ``(1, 10)`` ground truth boxes and the scene
        token of the batch.
        """
        model = _build_model().eval()
        batch_inputs = _build_batch_inputs(
            torch.randn(1, NUM_CAMS, 3, *IMAGE_HW),
            gt_boxes=[_collated_box(0.0, 0.0, 0.5, 4.0, 2.0, 1.5, 0.2, 0.0, 0.0, 0.0)],
            gt_labels=[torch.tensor([1])],
        )

        with torch.no_grad():
            eval_out = model.build_eval_output(batch_inputs, model(batch_inputs))

        self.assertIsNotNone(eval_out.detection3d)
        (frame,) = eval_out.detection3d.frames
        self.assertEqual(frame.gt_boxes.shape, (1, 10))
        self.assertIsNotNone(frame.frame_meta)
        self.assertEqual(frame.frame_meta.scene_token, "db/scene_0/0")

    def test_streampetr_memory_resets_when_the_lane_changes_scene(self) -> None:
        """Test that a scene change drops the bank of the previous frame.

        Input: two frames of one lane, the first in scene ``a`` and the second in scene ``b``.
        Expected: the scene change drops the first frame's bank; only the second frame's top-k
        proposals remain, at the front.
        Check: the slots behind the first top-k are zero, the first top-k are not, and the bank is
        finite.
        """
        model = _build_model().eval()
        head = model.bbox_head
        topk = head.topk_proposals

        with torch.no_grad():
            model(
                _build_batch_inputs(
                    torch.randn(1, NUM_CAMS, 3, *IMAGE_HW), timestamps=[0.0], scene_tokens=["a"]
                ),
            )
            self.assertTrue((head.memory_bank.embedding[:, :topk] != 0).any())
            model(
                _build_batch_inputs(
                    torch.randn(1, NUM_CAMS, 3, *IMAGE_HW), timestamps=[1.0], scene_tokens=["b"]
                ),
            )

        # The first frame's proposals were pushed to slots [topk, 2 * topk) and must be gone.
        self.assertTrue((head.memory_bank.embedding[:, topk:] == 0).all())
        self.assertTrue((head.memory_bank.embedding[:, :topk] != 0).any())
        self.assertTrue(torch.isfinite(head.memory_bank.embedding).all())

    def test_pre_update_memory_gives_the_bank_of_the_frame_without_keeping_it(self) -> None:
        """Test that aligning the bank to a frame leaves the bank the head keeps alone.

        Input: a fresh head, then the same head keeping a bank, each aligned to a frame.
        Expected: only post_update_memory stores a bank, so the alignment stores nothing.
        Check: the head keeps no bank after the first call and the same bank after the second.
        """
        head = _build_head().eval()
        zero_time = torch.zeros(1, dtype=torch.float64)
        pose = torch.eye(4).unsqueeze(0)

        head.reset_memory()
        stored = head.pre_update_memory(zero_time, torch.zeros(1), pose)
        self.assertIsNone(head.memory_bank)
        head.memory_bank = stored
        head.pre_update_memory(zero_time, torch.ones(1), pose)
        self.assertIs(head.memory_bank, stored)


def _far_pose(x: float, y: float, yaw: float) -> Float32[torch.Tensor, "1 4 4"]:
    """A lidar-to-map pose, kilometers from the map origin and turned by a yaw.

    Args:
        x: Map-frame x of the lidar in meters.
        y: Map-frame y of the lidar in meters.
        yaw: Heading in radians.

    Returns:
        The pose ``(1, 4, 4)``.
    """
    pose = torch.eye(4)
    pose[:2, :2] = torch.tensor([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    pose[:3, 3] = torch.tensor([x, y, 1.8])
    return pose.unsqueeze(0)


def _exported_head_outputs(
    model: StreamPETRDetection3DModel,
    batch_inputs: ModelBatchInputs,
    pose: Float32[torch.Tensor, "1 4 4"],
    pre_memory: tuple[Float32[torch.Tensor, "1 memory_len *entry"], ...],
) -> dict[str, Float32[torch.Tensor, "*shape"]]:
    """Run the export wrapper of the memory graph on one frame with the given bank.

    Args:
        model: The eval model.
        batch_inputs: The frame.
        pose: Lidar-to-map pose of the frame.
        pre_memory: The bank the graph starts from, in the order of its ``pre_memory_*`` inputs.

    Returns:
        The outputs of the memory graph by name.
    """
    head = model.bbox_head
    img = batch_inputs.image_data.images
    img_features = model.image_feature_extractor(img)
    pos_embed, cone = head.position_embedding(
        img_features,
        batch_inputs.image_data.augmented_camera_intrinsics(),
        *IMAGE_HW,
        img2lidar=torch.inverse(batch_inputs.image_data.lidar2images),
    )
    specs = model.build_export_specs(batch_inputs)
    # Inverted in float64 like forward does; a float32 inverse at kilometer scale would move the
    # bank by 1e-4 m and fail the exact comparison.
    outputs = specs["pts_head_memory"].module(
        img_features, pos_embed, cone, pose, torch.linalg.inv(pose.double()).float(), *pre_memory
    )
    return dict(zip(specs["pts_head_memory"].output_names, outputs))


class TestStreamPETRExportedHead(unittest.TestCase):
    """The export specs and their checks, and the exported head graph against the eval forward."""

    def test_exported_head_matches_eval_forward_on_a_propagated_frame(self) -> None:
        """Test that the exported memory graph emits what the eval forward predicts and stores.

        Input: a warm-up frame and a second frame of the same scene 0.5 s later, kilometers from the
        map origin with a yaw; the warm-up bank feeds both the export module and the head.
        Expected: the graph emits exactly what ``predict`` evaluates, with the last decoder layer
        only, and the bank the head keeps; the offline decode takes the graph's centers unchanged,
        as the runtime does.
        Check: the output shapes, the last-layer predictions, the first ``memory_len`` entries of
        every ``post_memory_*`` tensor, and that every decoded center is one of the raw centers.
        """
        torch.manual_seed(0)
        model = _build_model().eval()
        head = model.bbox_head
        # Lift the scores off the 1 % prior, which sits on the score threshold and would leave the
        # decode empty, depending on the weights.
        with torch.no_grad():
            nn.init.zeros_(head.cls_branches[0][-1].bias)
        img = torch.randn(1, NUM_CAMS, 3, *IMAGE_HW)
        pose = _far_pose(3000.0, -1200.0, 0.3)
        # The second frame sits at t = 0, where the head's absolute-time bookkeeping and the
        # frame-relative ages the runtime feeds the graph coincide.
        warm_up = _build_batch_inputs(
            img, timestamps=[-0.5], scene_tokens=["a"], ego2globals=_far_pose(2998.0, -1201.0, 0.25)
        )
        second = _build_batch_inputs(img, timestamps=[0.0], scene_tokens=["a"], ego2globals=pose)

        with torch.no_grad():
            model(warm_up)
            pre_memory = (
                head.memory_bank.embedding.clone(),
                head.memory_bank.reference_point.clone(),
                head.memory_bank.timestamp.clone().float(),
                head.memory_bank.egopose.clone(),
                head.memory_bank.velo.clone(),
            )

            reference = model(second).detection3d().streampetr_head()
            reference_memory = (
                head.memory_bank.embedding,
                head.memory_bank.reference_point,
                head.memory_bank.timestamp.float(),
                head.memory_bank.egopose,
                head.memory_bank.velo,
            )

            exported = _exported_head_outputs(model, second, pose, pre_memory)

        # Only the last decoder layer leaves the graph, the one predict() decodes: the runtime
        # decodes every row of the two outputs, so nothing else may be there.
        num_queries = reference.all_bbox_preds.shape[2]
        self.assertEqual(num_queries, head.num_queries + head.num_propagated)
        self.assertEqual(exported["all_cls_scores"].shape, (1, head.num_classes, num_queries))
        self.assertEqual(exported["all_bbox_preds"].shape, (1, 10, num_queries))
        self.assertEqual(
            exported["post_memory_embedding"].shape,
            (
                1,
                head.memory_len + head.topk_proposals,
                head.hidden_dim,
            ),
        )
        torch.testing.assert_close(exported["all_bbox_preds"][0].T, reference.all_bbox_preds[-1, 0])
        torch.testing.assert_close(exported["all_cls_scores"][0].T, reference.all_cls_scores[-1, 0])
        # The graph emits the concatenated bank; the head keeps the first memory_len entries.
        for name, expected in zip(
            ("embedding", "reference_point", "timestamp", "egopose", "velo"), reference_memory
        ):
            torch.testing.assert_close(
                exported[f"post_memory_{name}"][:, : head.memory_len], expected
            )
        decoded_centers = head.predict(reference)[0].bboxes_3d[:, :3]
        raw_centers = reference.all_bbox_preds[-1, 0, :, :3]
        self.assertGreater(len(decoded_centers), 0)
        offsets = (decoded_centers[:, None] - raw_centers[None]).norm(dim=-1)
        torch.testing.assert_close(decoded_centers, raw_centers[offsets.argmin(dim=1)])

    def test_export_modules_are_in_eval_mode(self) -> None:
        """Test that the head export modules are in eval mode and hold the model's head.

        Input: the export specs of an eval-mode model.
        Expected: both head export modules are in eval mode, since the exporter restores a module's
        mode onto the head they share with the model after tracing and a training module would
        leave the decoder dropout on.
        Check: neither module nor its head is training, and both modules hold the model's head.
        """
        model = _build_model().eval()
        batch_inputs = _build_batch_inputs(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW))

        with torch.no_grad():
            specs = model.build_export_specs(batch_inputs)

        for name in ("position_embedding", "pts_head_memory"):
            self.assertFalse(specs[name].module.training)
            self.assertFalse(specs[name].module.head.training)
        self.assertIs(specs["position_embedding"].module.head, model.bbox_head)
        self.assertIs(specs["pts_head_memory"].module.head, model.bbox_head)

    def test_export_holds_the_token_grid_of_image_size(self) -> None:
        """Test that the position embedding spec embeds the feature map of the configured images.

        Input: the export specs of an eval model configured for and given ``IMAGE_HW`` images.
        Expected: the graph embeds one token per camera and cell of ``FEATURE_HW``, the feature
        map the tiny encoder makes of ``IMAGE_HW``.
        Check: the token count of both outputs of the position embedding spec.
        """
        model = _build_model().eval()
        batch_inputs = _build_batch_inputs(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW))

        with torch.no_grad():
            spec = model.build_export_specs(batch_inputs)["position_embedding"]
            pos_embed, cone = spec.module(*spec.args)

        num_tokens = NUM_CAMS * FEATURE_HW[0] * FEATURE_HW[1]
        self.assertEqual(pos_embed.shape, (1, num_tokens, model.bbox_head.hidden_dim))
        self.assertEqual(cone.shape, (1, num_tokens, 8))

    def test_export_refuses_images_of_another_size(self) -> None:
        """Test that the export refuses a frame of another size than the configured images.

        Input: a frame of images twice as large as ``IMAGE_HW``, the configured size.
        Expected: ValueError naming the configured size, instead of an image encoder graph whose
        token grid differs from the one of the position embedding graph.
        Check: the error message.
        """
        model = _build_model().eval()
        large = torch.randn(1, NUM_CAMS, 3, 2 * IMAGE_HW[0], 2 * IMAGE_HW[1])

        with self.assertRaisesRegex(ValueError, r"exported for \(96, 160\) images"):
            model.build_export_specs(_build_batch_inputs(large))

    def test_export_refuses_a_feature_map_of_another_layout(self) -> None:
        """Test that the export refuses a feature map that is not the one the model derived.

        Input: a model whose ``feature_size`` is the transposed ``FEATURE_HW``, the same number of
        tokens in another layout, and a frame of ``IMAGE_HW`` images.
        Expected: ValueError naming both sizes, instead of a position embedding graph whose tokens
        sit in other cells than those of the image encoder graph.
        Check: the error message.
        """
        model = _build_model().eval()
        model.feature_size = (FEATURE_HW[1], FEATURE_HW[0])

        with self.assertRaisesRegex(ValueError, r"makes \(12, 20\) feature maps.*for \(20, 12\)"):
            model.build_export_specs(_build_batch_inputs(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW)))


def _onnx_sessions(
    model: StreamPETRDetection3DModel, batch_inputs: ModelBatchInputs, directory: Path
) -> tuple[dict[str, ExportSpec], dict[str, onnxruntime.InferenceSession]]:
    """Export the three graphs with the settings of the deploy config and open them.

    Args:
        model: The model to export.
        batch_inputs: The frame that traces the graphs.
        directory: Where the ONNX files are written.

    Returns:
        The export specs and an ONNX Runtime session on the CPU, both by graph name.
    """
    specs = model.build_export_specs(batch_inputs)
    onnx_cfg = OmegaConf.create({"opset_version": 17, "dynamo": False, "do_constant_folding": True})
    sessions = {}
    for name, spec in specs.items():
        path = directory / f"{name}.onnx"
        export_to_onnx(spec, onnx_cfg, path)
        sessions[name] = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return specs, sessions


def _in_vehicle_frame(
    points: Float32[torch.Tensor, "num_points 3"], to_vehicle: Float64[torch.Tensor, "4 4"]
) -> Float64[torch.Tensor, "num_points 3"]:
    """Move map-frame or graph-frame points into the vehicle frame, in float64.

    Args:
        points: Points ``(P, 3)``.
        to_vehicle: Transform into the vehicle frame.

    Returns:
        The points in the vehicle frame.
    """
    return points.double() @ to_vehicle[:3, :3].T + to_vehicle[:3, 3]


class TestStreamPETROnnxStream(unittest.TestCase):
    """The three ONNX graphs against the eval forward over a stream."""

    def test_onnx_graphs_match_the_eval_forward_over_a_stream(self) -> None:
        """Test that the ONNX graphs predict what the eval forward predicts over a stream.

        Input: three frames of one scene kilometers from the map origin, turning, seen by six
        differently calibrated cameras; the exported graphs run in ONNX Runtime the way the node
        runs them: a zero bank first, then the previous post bank with its ages dated, bound to
        the map-frame poses. The deployed function binds the motion since the previous frame
        instead; ``test_streampetr_export.py`` runs it on ONNX Runtime.
        Expected: the ONNX graphs predict what the eval forward predicts on every frame.
        Check: the last-layer logits and boxes, and the post-bank reference points and poses in the
        vehicle frame.
        """
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        torch.manual_seed(0)
        model = _build_model().eval()
        head = model.bbox_head
        # Spread the logits around zero: the 1 % prior of an untrained head puts every score in the
        # sigmoid tail, where ONNX Runtime rounds them into ties that would decide the top-k order.
        with torch.no_grad():
            nn.init.normal_(head.cls_branches[0][-1].weight, std=0.15)
            nn.init.zeros_(head.cls_branches[0][-1].bias)
        intrinsics = torch.eye(3).repeat(1, NUM_CAMS, 1, 1)
        intrinsics[0, :, 0, 0] = 100.0 + 40.0 * torch.arange(NUM_CAMS)
        intrinsics[0, :, 1, 1] = 1.05 * intrinsics[0, :, 0, 0]
        intrinsics[0, :, 0, 2] = IMAGE_HW[1] / 2
        intrinsics[0, :, 1, 2] = IMAGE_HW[0] / 2
        lidar2cams = torch.eye(4).repeat(1, NUM_CAMS, 1, 1)
        # Optical axes along the lidar x axis turned by each camera's heading.
        lidar_to_optical = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        for index in range(NUM_CAMS):
            heading = _far_pose(0.0, 0.0, 2 * math.pi * index / NUM_CAMS)[0, :3, :3]
            rotation = lidar_to_optical @ heading.T
            lidar2cams[0, index, :3, :3] = rotation
            lidar2cams[0, index, :3, 3] = -rotation @ torch.tensor([0.3 * index, 0.1, 1.6])
        images = [torch.randn(1, NUM_CAMS, 3, *IMAGE_HW) for _ in range(3)]
        poses = [
            _far_pose(3000.0 + 1.2 * index, -1200.0 + 0.4 * index, 0.3 + 0.02 * index)
            for index in range(3)
        ]

        def frame_inputs(index: int) -> ModelBatchInputs:
            """Give one frame of the stream, 0.5 s after the previous one.

            Args:
                index: Position of the frame in the stream.

            Returns:
                The frame's images, calibration and frame metadata.
            """
            return build_batch_inputs(
                images=_build_images(
                    images[index], camera_intrinsics=intrinsics, lidar2cams=lidar2cams
                ),
                frame_meta=_build_frame_meta([0.5 * index], ["a"], poses[index]),
            )

        with torch.no_grad():
            specs, sessions = _onnx_sessions(model, frame_inputs(0), directory)
        calibration = specs["position_embedding"]
        pos_embed, cone = sessions["position_embedding"].run(
            None,
            {name: arg.numpy() for name, arg in zip(calibration.input_names, calibration.args)},
        )
        head_spec = specs["pts_head_memory"]
        # The bank the runtime clears at start-up, and the date of every entry it keeps between
        # frames.
        bank = {
            name: arg.numpy() for name, arg in zip(head_spec.input_names[5:], head_spec.args[5:])
        }
        dates = np.zeros_like(bank["pre_memory_timestamp"])

        for index, pose in enumerate(poses):
            frame_time = np.float32(0.5 * index)
            ego_pose = pose.double()
            ego_pose_inv = torch.linalg.inv(ego_pose)
            with torch.no_grad():
                expected = model(frame_inputs(index)).detection3d().streampetr_head()
            img_feats = sessions["extract_img_feat"].run(None, {"img": images[index].numpy()})[0]
            feeds = dict(bank)
            feeds.update(
                {
                    "x": img_feats,
                    "pos_embed": pos_embed,
                    "cone": cone,
                    "data_ego_pose": ego_pose.float().numpy(),
                    "data_ego_pose_inv": ego_pose_inv.float().numpy(),
                    "pre_memory_timestamp": dates + frame_time,
                }
            )
            outputs = dict(
                zip(head_spec.output_names, sessions["pts_head_memory"].run(None, feeds))
            )

            # The float32 map-frame bank has a 0.24 mm ulp at 3 km and ONNX Runtime sums in another
            # order, so the boxes are compared to 1 mm.
            torch.testing.assert_close(
                torch.from_numpy(outputs["all_cls_scores"][0].T),
                expected.all_cls_scores[-1, 0],
                atol=1e-4,
                rtol=1e-4,
            )
            torch.testing.assert_close(
                torch.from_numpy(outputs["all_bbox_preds"][0].T),
                expected.all_bbox_preds[-1, 0],
                atol=1e-3,
                rtol=1e-4,
            )
            # The banks are compared in the vehicle frame, where the eval head's float32 map-frame
            # bank rounds to a fraction of a millimeter at 3 km.
            graph_to_vehicle = torch.linalg.inv(ego_pose)[0]
            head_to_vehicle = torch.linalg.inv(pose.double())[0]
            torch.testing.assert_close(
                _in_vehicle_frame(
                    torch.from_numpy(outputs["post_memory_reference_point"][0, : head.memory_len]),
                    graph_to_vehicle,
                ),
                _in_vehicle_frame(head.memory_bank.reference_point[0], head_to_vehicle),
                atol=2e-3,
                rtol=0.0,
            )
            torch.testing.assert_close(
                graph_to_vehicle
                @ torch.from_numpy(outputs["post_memory_egopose"][0, : head.memory_len]).double(),
                head_to_vehicle @ head.memory_bank.egopose[0].double(),
                atol=2e-3,
                rtol=0.0,
            )
            bank = {
                f"pre_memory_{name}": outputs[f"post_memory_{name}"][:, : head.memory_len]
                for name in ("embedding", "reference_point", "egopose", "velo")
            }
            dates = outputs["post_memory_timestamp"][:, : head.memory_len] - frame_time


class TestStreamPETRHeadGeometry(unittest.TestCase):
    """The reference points, the bank sizes and the position embedding of the head."""

    def test_pseudo_reference_points_cover_the_whole_range_on_every_axis(self) -> None:
        """Test that the frozen pseudo reference points reach both ends of every axis.

        Input: the test head with 8 propagated queries, and a bare head with the 256 of the
        production recipe.
        Expected: the frozen pseudo reference points are picked evenly from the 7 x 7 x 7 grid, so
        they reach both ends of every axis (the reference's first 256 cells stop at x = 0.79).
        Check: the shapes, the frozen flag, and per-axis minima below 0.1 and maxima above 0.9.
        """
        points = _build_model().bbox_head.pseudo_reference_points
        self.assertEqual(points.shape, (8, 3))
        self.assertFalse(points.requires_grad)
        # 256 of a 7 x 7 x 7 grid, the production setting: the reference's first 256 cells
        # never reach x > 0.79, the even pick does on every axis.
        production = StreamPETRHead.__new__(StreamPETRHead)
        nn.Module.__init__(production)
        production.num_propagated = 256
        production._init_pseudo_reference_points()
        points = production.pseudo_reference_points
        self.assertEqual(points.shape, (256, 3))
        self.assertTrue((points.amin(dim=0) < 0.1).all())
        self.assertTrue((points.amax(dim=0) > 0.9).all())

    def test_rejects_a_bank_too_small_for_the_propagated_entries(self) -> None:
        """Test that a bank or a top-k smaller than the propagated entries is refused.

        Input: a bank of 4 entries for 8 propagated ones, and a top-k of 4 for 8 propagated ones.
        Expected: the bank has to hold the propagated entries, and the top-k has to cover them
        because they are the strongest proposals of the previous frame, so both heads are rejected
        at construction.
        Check: a ValueError naming ``memory_len`` and one naming ``topk_proposals`` are raised.
        """
        with self.assertRaisesRegex(ValueError, "memory_len"):
            _build_head(memory_len=4, topk_proposals=8, num_propagated=8)
        with self.assertRaisesRegex(ValueError, "topk_proposals"):
            _build_head(memory_len=32, topk_proposals=4, num_propagated=8)

    def test_rejects_a_top_k_larger_than_the_queries_of_a_frame(self) -> None:
        """Test that a top-k above the queries of a frame is refused and the largest fills the bank.

        Input: a top-k of 41 for a frame of 32 + 8 queries, and the largest accepted top-k, 40.
        Expected: 41 is rejected at construction, since the runtime reads
        ``memory_len + topk_proposals`` post-bank entries without checking; 40 fills the bank.
        Check: a ValueError naming the 40 queries, and ``memory_len + 40`` entries in every tensor
        ``push_memory`` returns.
        """
        with self.assertRaisesRegex(ValueError, "exceeds the 40 queries"):
            _build_head(memory_len=64, topk_proposals=41, num_propagated=8)
        head = _build_head(memory_len=64, topk_proposals=40, num_propagated=8)
        num_layers, num_slots = head.num_decoder_layers, head.num_queries + head.num_propagated
        pose = torch.eye(4).unsqueeze(0)
        frame_bank = head.pre_update_memory(
            torch.zeros(1, dtype=torch.float64), torch.zeros(1), pose
        )

        bank = head.push_memory(
            frame_bank,
            pose,
            torch.randn(num_layers, 1, num_slots, head.num_classes),
            torch.randn(num_layers, 1, num_slots, 10),
            torch.randn(num_layers, 1, num_slots, head.hidden_dim),
        )

        for tensor in bank:
            self.assertEqual(tensor.shape[1], head.memory_len + 40)

    def test_every_token_carries_the_focal_length_of_its_own_camera(self) -> None:
        """Test that every token carries the focal lengths of its own camera.

        Input: six cameras with focal lengths of 1000 to 6000 pixels and 3 x 5 feature maps.
        Expected: the tokens are camera-major, so the cone of every token carries the focal lengths
        of its own camera, in thousands of pixels; the reference tiles them camera-minor, which
        gives most tokens the focal length of another camera.
        Check: compare both focal channels of the cone with the focal lengths repeated per token.
        """
        head = _build_model().bbox_head
        intrinsics = torch.eye(3).repeat(1, NUM_CAMS, 1, 1)
        focal_lengths = 1000.0 * torch.arange(1, NUM_CAMS + 1, dtype=torch.float32)
        intrinsics[0, :, 0, 0] = intrinsics[0, :, 1, 1] = focal_lengths
        feature_hw = (3, 5)
        img_features = torch.zeros(1, NUM_CAMS, head.hidden_dim, *feature_hw)
        img2lidar = torch.eye(4).repeat(1, NUM_CAMS, 1, 1)

        _, cone = head.position_embedding(img_features, intrinsics, *IMAGE_HW, img2lidar=img2lidar)

        tokens_per_camera = feature_hw[0] * feature_hw[1]
        expected = (focal_lengths / 1e3).repeat_interleave(tokens_per_camera)
        torch.testing.assert_close(cone[0, :, 0], expected)
        torch.testing.assert_close(cone[0, :, 1], expected)

    def test_position_embedding_and_export_see_the_intrinsics_of_the_augmented_images(self) -> None:
        """Test that the forward and the export see the intrinsics of the augmented images.

        Input: two samples of six cameras, resized, bottom-cropped and every other one flipped, with
        random lidar-to-camera translations.
        Expected: the head and the exported graph see the intrinsics of the augmented images, as the
        runtime binds them, not the raw ones the batch carries.
        Check: the augmented intrinsics reproduce ``lidar2images`` and differ from the raw ones, the
        forward passes them to ``position_embedding``, and the export of the first sample binds
        its own, padded to 4 x 4.
        """
        model = _build_model().eval()
        head = model.bbox_head
        batch_size = 2
        raw_intrinsics = torch.eye(3).repeat(batch_size, NUM_CAMS, 1, 1)
        raw_intrinsics[..., 0, 0] = 1000.0
        raw_intrinsics[..., 1, 1] = 1100.0
        raw_intrinsics[..., 0, 2] = IMAGE_HW[1]
        raw_intrinsics[..., 1, 2] = IMAGE_HW[0]
        lidar2cams = torch.eye(4).repeat(batch_size, NUM_CAMS, 1, 1)
        lidar2cams[..., :3, 3] = torch.randn(batch_size, NUM_CAMS, 3)
        images = torch.randn(batch_size, NUM_CAMS, 3, *IMAGE_HW)
        pixel_affines = _resize_crop_flip_affines(batch_size)
        image_data = _build_images(
            images,
            camera_intrinsics=raw_intrinsics,
            pixel_affines=pixel_affines,
            lidar2cams=lidar2cams,
        )
        batch_inputs = build_batch_inputs(
            images=image_data, frame_meta=_build_frame_meta([0.0, 0.0])
        )
        expected = image_data.augmented_camera_intrinsics()
        # The augmented intrinsics are what lidar2images carries on top of the extrinsics.
        torch.testing.assert_close(
            (image_data.lidar2images @ torch.inverse(image_data.lidar2cams))[..., :3, :3],
            expected,
            atol=1e-3,
            rtol=1e-5,
        )
        self.assertFalse(torch.allclose(expected, raw_intrinsics))

        seen: list[_CameraMatrices] = []
        original = head.position_embedding

        def spy(
            img_features: Float32[torch.Tensor, "batch_size num_cams channels height width"],
            camera_intrinsics: _CameraMatrices,
            image_height: int | Float32[torch.Tensor, ""],
            image_width: int | Float32[torch.Tensor, ""],
            img2lidar: _CameraTransforms,
        ) -> tuple[
            Float32[torch.Tensor, "batch_size num_tokens channels"],
            Float32[torch.Tensor, "batch_size num_tokens 8"],
        ]:
            """Record the intrinsics the head is given, then run its position embedding.

            Args:
                img_features: The image features.
                camera_intrinsics: The intrinsics to record.
                image_height: Height of the input images.
                image_width: Width of the input images.
                img2lidar: The image-to-lidar transforms.

            Returns:
                What the head's position embedding returns.
            """
            seen.append(camera_intrinsics)
            return original(img_features, camera_intrinsics, image_height, image_width, img2lidar)

        with mock.patch.object(head, "position_embedding", spy), torch.no_grad():
            model(batch_inputs)
        (intrinsics,) = seen
        torch.testing.assert_close(intrinsics, expected)

        first_sample = build_batch_inputs(
            images=_build_images(
                images[:1],
                camera_intrinsics=raw_intrinsics[:1],
                pixel_affines=pixel_affines[:1],
                lidar2cams=lidar2cams[:1],
            ),
            frame_meta=_build_frame_meta([0.0]),
        )
        with torch.no_grad():
            specs = model.build_export_specs(first_sample)
        exported_intrinsics = specs["position_embedding"].args[1]
        self.assertEqual(exported_intrinsics.shape, (1, NUM_CAMS, 4, 4))
        torch.testing.assert_close(exported_intrinsics[..., :3, :3], expected[:1])


class TestStreamPETRPhaseHooks(unittest.TestCase):
    """The epoch-start hooks that reset the metrics and start new streams."""

    def test_every_phase_hook_runs_the_base_hook_and_starts_new_streams(self) -> None:
        """Test that every epoch-start hook runs the base hook and starts new streams.

        Input: an eval model that ran one frame through ``forward()`` and one through the deployed
        function, then each of the four epoch-start hooks, with the hook of the base model replaced
        by a recorder.
        Expected: the stream reset does not hide the base hook, and every hook starts new streams:
        it clears the head's bank and remembered lanes, and the frame the deployed function kept.
        Check: the recorder saw exactly that hook; the head's bank and scene tokens and the deployed
        frame are set before the hook, and all of them are None after it.
        """
        for hook in [
            "on_train_epoch_start",
            "on_validation_epoch_start",
            "on_test_epoch_start",
            "on_predict_epoch_start",
        ]:
            with self.subTest(hook=hook):
                calls: list[str] = []
                model = _build_model().eval()
                head = model.bbox_head
                batch_inputs = _build_batch_inputs(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW))
                with torch.no_grad():
                    model(batch_inputs)
                run_deployment_in_torch(
                    model.deployment_declaration(), batch_inputs, torch.device("cpu")
                )
                self.assertIsNotNone(head.memory_bank)
                self.assertIsNotNone(head.stream_continuity.scene_tokens)
                self.assertIsNotNone(model._deployed_frame)

                with mock.patch.object(ModuleBaseModel, hook, lambda self: calls.append(hook)):
                    getattr(model, hook)()

                self.assertEqual(calls, [hook])
                self.assertIsNone(head.memory_bank)
                self.assertIsNone(head.stream_continuity.scene_tokens)
                self.assertIsNone(model._deployed_frame)

    def test_validation_and_test_hooks_reset_the_metrics(self) -> None:
        """Test that the validation and test hooks keep the metric reset of the eval mixin.

        Input: a model whose metric suite counts its resets, at the start of a validation and of a
        test epoch.
        Expected: the stream hooks keep the metric reset of the eval mixin, so the monitored mAP
        does not accumulate across validation epochs.
        Check: each suite was reset once more.
        """
        model = _build_model(metric_suites=[_ResetCountingSuite()])
        val_suite = model._stage_suites(EvalStage.VAL)[0]
        test_suite = model._stage_suites(EvalStage.TEST)[0]
        resets_after_construction = (val_suite.resets, test_suite.resets)

        model.on_validation_epoch_start()
        model.on_test_epoch_start()

        self.assertEqual(val_suite.resets, resets_after_construction[0] + 1)
        self.assertEqual(test_suite.resets, resets_after_construction[1] + 1)


@contextlib.contextmanager
def _cli_matmul_precision() -> Iterator[None]:
    """Run a test under the float32 matmul precision the CLI runtime sets, then restore it.

    Yields:
        None, with ``torch.get_float32_matmul_precision()`` set to ``"medium"`` for the body.
    """
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


class TestStreamPETRMemoryPrecision(unittest.TestCase):
    """The memory bank under reduced precision and with non-finite entries."""

    def test_memory_alignment_preserves_meter_motion_under_bf16_autocast(self) -> None:
        """Test that the memory alignment keeps meter-scale motion under bf16 autocast.

        Input: a bank entry stored at an ego origin 65 km from the map origin, aligned under bf16
        autocast to the next frame, 2.5 m further along x.
        Expected: the alignment runs in float32 regardless of autocast, so the 2.5 m of motion
        survives; bf16 would round the map-frame point to 256 m steps.
        Check: the bank stays float32, and the entry lands at (-2.5, 0, 0) within 5 cm.
        """
        head = _build_model().bbox_head
        first_pose = torch.eye(4)
        first_pose[:3, 3] = torch.tensor([65460.2, 675.7, 715.4])
        second_pose = first_pose.clone()
        second_pose[0, 3] += 2.5

        head.reset_memory()
        zero_time = torch.zeros(1, dtype=torch.float64)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            bank = head.pre_update_memory(
                zero_time, torch.zeros(1), torch.inverse(first_pose).unsqueeze(0)
            )
            # Store one bank entry at the first ego origin, in the global frame.
            bank.reference_point[:, 0] = first_pose[:3, 3]
            head.memory_bank = bank
            bank = head.pre_update_memory(
                zero_time, torch.ones(1), torch.inverse(second_pose).unsqueeze(0)
            )

        self.assertEqual(bank.reference_point.dtype, torch.float32)
        self.assertEqual(bank.egopose.dtype, torch.float32)
        local_point = bank.reference_point[0, 0]
        torch.testing.assert_close(local_point, torch.tensor([-2.5, 0.0, 0.0]), atol=0.05, rtol=0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "TF32 matmuls run on CUDA only")
    def test_memory_alignment_keeps_millimeters_under_the_cli_matmul_precision(self) -> None:
        """Test that the bank geometry keeps millimeters under the CLI matmul precision.

        Input: on CUDA, under the ``"medium"`` matmul precision the CLI sets, two consecutive
        rotated poses 65 km from the map origin, every query of the first frame predicting the same
        center.
        Expected: the bank geometry does not depend on the matmul precision; a TF32 pose product
        would be off by meters here.
        Check: the pushed poses and reference points are within 1 cm of the float64 relative pose
        and center.
        """
        self.enterContext(_cli_matmul_precision())
        device = torch.device("cuda")
        head = _build_head().to(device).eval()
        first_pose = _far_pose(65460.2, 675.7, 0.4).to(device)
        second_pose = _far_pose(65461.4, 676.5, 0.41).to(device)
        num_layers, num_slots = head.num_decoder_layers, head.num_queries + head.num_propagated
        # Every query predicts the same center, so every entry pushed to the bank carries it.
        local_center = torch.tensor([12.3, -4.5, 0.7], device=device)
        boxes = torch.zeros(num_layers, 1, num_slots, 10, device=device)
        boxes[..., :3] = local_center
        zero_time = torch.zeros(1, dtype=torch.float64, device=device)

        head.reset_memory()
        bank = head.pre_update_memory(
            zero_time, torch.zeros(1, device=device), torch.linalg.inv(first_pose.double()).float()
        )
        head.post_update_memory(
            bank,
            zero_time,
            first_pose,
            torch.randn(num_layers, 1, num_slots, head.num_classes, device=device),
            boxes,
            torch.randn(num_layers, 1, num_slots, head.hidden_dim, device=device),
        )
        bank = head.pre_update_memory(
            zero_time, torch.ones(1, device=device), torch.linalg.inv(second_pose.double()).float()
        )

        relative = (torch.linalg.inv(second_pose.double()) @ first_pose.double())[0]
        pushed_poses = bank.egopose[0, : head.topk_proposals].double()
        self.assertLess((pushed_poses[:, :3, 3] - relative[:3, 3]).norm(dim=-1).max(), 0.01)
        # The reference points the bank stores are map-frame too and move by elementwise products
        # as well, so they hold the same precision.
        pushed_centers = bank.reference_point[0, : head.topk_proposals].double()
        expected_center = relative[:3, :3] @ local_center.double() + relative[:3, 3]
        self.assertLess((pushed_centers - expected_center).norm(dim=-1).max(), 0.01)

    def test_forward_sanitizes_nan_poisoned_memory(self) -> None:
        """Test that NaN entries of the bank do not reach the predictions.

        Input: the second frame of a stream whose bank holds four NaN embeddings.
        Expected: the forward replaces non-finite post-normed queries like the reference does, so a
        poisoned bank cannot turn the predictions into NaN.
        Check: every class score and box of the outputs is finite.
        """
        model = _build_model().eval()
        img = torch.randn(1, NUM_CAMS, 3, *IMAGE_HW)

        model(_build_batch_inputs(img, timestamps=[0.0], scene_tokens=["a"]))
        head = model.bbox_head
        head.memory_bank.embedding[:, :4] = float("nan")
        outputs = model(_build_batch_inputs(img, timestamps=[0.5], scene_tokens=["a"]))

        head_outputs = outputs.detection3d().streampetr_head()
        self.assertTrue(torch.isfinite(head_outputs.all_cls_scores).all())
        self.assertTrue(torch.isfinite(head_outputs.all_bbox_preds).all())


def _with_padding(batch_inputs: ModelBatchInputs, padding: Sequence[bool]) -> ModelBatchInputs:
    """Flag the given samples as padding slots, as a streaming batch collates them.

    Args:
        batch_inputs: The batch.
        padding: Whether each sample is a padding slot, one flag per sample in batch order.

    Returns:
        The batch with that padding mask.
    """
    gt_batch = batch_inputs.multi_task_gt_batch._replace(padding_mask=torch.tensor(padding))
    return batch_inputs.replace(multi_task_gt_batch=gt_batch)


def _with_cone_barrier_status(
    batch_inputs: ModelBatchInputs, status: Sequence[bool]
) -> ModelBatchInputs:
    """Set the traffic-cone and barrier annotation status of every sample.

    Args:
        batch_inputs: The batch.
        status: Whether the cones and barriers of each sample are annotated, in batch order.

    Returns:
        The batch with that status.
    """
    gt_batch = batch_inputs.multi_task_gt_batch
    detection = gt_batch.detection3d_gt_batch._replace(
        gt_traffic_cone_barrier_bbox_status=torch.tensor(status)
    )
    return batch_inputs.replace(
        multi_task_gt_batch=gt_batch._replace(detection3d_gt_batch=detection)
    )


def _independent_samples(model: StreamPETRDetection3DModel) -> StreamPETRDetection3DModel:
    """Keep the training mode but switch off what couples or randomizes the samples.

    BatchNorm in training mode mixes the samples through its batch statistics (StreamPETR's
    VoVNet runs with ``norm_eval`` and its neck has no normalization, but the test neck has
    BatchNorm), and dropout draws its masks over the whole batch.

    Args:
        model: The model, changed in place.

    Returns:
        The same model.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
        elif isinstance(module, nn.Dropout):
            module.p = 0.0
        elif isinstance(module, nn.MultiheadAttention):
            module.dropout = 0.0
    return model


def _two_samples_with_boxes() -> tuple[_Images, list[_CollatedBoxes], list[_Labels]]:
    """Give the images of two samples and one box of class 1 for each.

    Returns:
        The images, the collated boxes of each sample and their labels.
    """
    images = torch.randn(2, NUM_CAMS, 3, *IMAGE_HW)
    boxes = [
        _collated_box(1.0, 0.5, 0.5, 4.0, 2.0, 1.5, 0.2, 0.0, 0.0, 0.0),
        _collated_box(-2.0, 3.0, 0.4, 3.5, 1.8, 1.4, -0.4, 0.5, 0.0, 0.0),
    ]
    return images, boxes, [torch.tensor([1]), torch.tensor([1])]


AUXILIARY_2D_LOSS_KEYS = (
    "loss_cls2d",
    "loss_bbox2d",
    "loss_iou2d",
    "loss_centers2d",
    "loss_heatmap2d",
)


def _build_focal_head(class_names: Sequence[str] = CLASS_NAMES) -> FocalHead2D:
    """Build a small auxiliary 2D head at stride 8, where the tiny neck emits its tokens.

    Args:
        class_names: Classes of the head.

    Returns:
        The 2D head.
    """
    return FocalHead2D(class_names=class_names, in_channels=128, embed_dims=32, stride=8)


def _with_2d_boxes(
    batch_inputs: ModelBatchInputs,
    rows: Float32[torch.Tensor, "num_rows num_Box2DFieldIndex"] | None = None,
) -> ModelBatchInputs:
    """Give every camera of every sample the 2D rows, of class 0, the last camera none.

    Args:
        batch_inputs: The batch.
        rows: The 2D rows laid out by ``Box2DFieldIndex``, ``None`` for one box with its center
            in the middle.

    Returns:
        The batch with those 2D boxes.
    """
    if rows is None:
        rows = torch.tensor([[10.0, 10.0, 60.0, 60.0, 35.0, 35.0]])
    num_samples = batch_inputs.batch_size()
    samples = [
        Detection2DGTSample(
            gt_bboxes_2d=[rows] * (NUM_CAMS - 1) + [torch.zeros(0, len(Box2DFieldIndex))],
            gt_labels_2d=[torch.zeros(len(rows), dtype=torch.int32)] * (NUM_CAMS - 1)
            + [torch.zeros(0, dtype=torch.int32)],
        )
        for _ in range(num_samples)
    ]
    gt_batch = batch_inputs.multi_task_gt_batch._replace(
        detection2d_gt_batch=Detection2DGTBatch.collate_gt_samples(samples, max_num_2d_gt_bboxes=4)
    )
    return batch_inputs.replace(multi_task_gt_batch=gt_batch)


class TestStreamPETRPadding(unittest.TestCase):
    """The padding samples of a batch in the losses, the predictions and the stream."""

    def test_a_padding_sample_takes_no_part_in_the_loss(self) -> None:
        """Test that a padding sample takes no part in the loss of either head.

        Input: two real training samples with one box each, once alone and once followed by a
        padding sample that carries a box too, every image requiring a gradient; without partial
        annotations, and with them, the second sample annotated without traffic cones and barriers
        and the padding sample flagged as annotated with them; without and with the auxiliary
        FocalHead2D, every sample then carrying 2D rows too.
        Expected: the padding sample seeds no denoising query, matches no query and gets no
        classification weight whatever its flag says, and the 2D head leaves out its 2D boxes and
        the classification and heatmap of its image tokens, so the loss is that of the real
        samples and none of it reaches the padding sample's images.
        Check: the loss terms of the two batches, the five 2D terms among them with the 2D head,
        the denoising queries, and the image gradients (zero only for the padding sample).
        """
        for cone_barrier_status in [None, [True, False, True]]:
            for with_2d_head in [False, True]:
                with self.subTest(
                    with_2d_head=with_2d_head, cone_barrier_status=cone_barrier_status
                ):
                    torch.manual_seed(0)
                    partial_annotations = (
                        None if cone_barrier_status is None else _cone_barrier_annotations()
                    )
                    auxiliary_2d_head = _build_focal_head() if with_2d_head else None
                    model = _independent_samples(
                        _build_model(
                            auxiliary_2d_head=auxiliary_2d_head,
                            partial_annotations=partial_annotations,
                        ).train()
                    )
                    images, boxes, labels = _two_samples_with_boxes()
                    padded_images = torch.cat([images, images[:1]]).requires_grad_()
                    real_batch = _build_batch_inputs(images, gt_boxes=boxes, gt_labels=labels)
                    padded_batch = _with_padding(
                        _build_batch_inputs(
                            padded_images,
                            gt_boxes=[*boxes, boxes[0]],
                            gt_labels=[*labels, labels[0]],
                        ),
                        [False, False, True],
                    )
                    if with_2d_head:
                        real_batch = _with_2d_boxes(real_batch)
                        padded_batch = _with_2d_boxes(padded_batch)
                    if cone_barrier_status is not None:
                        real_batch = _with_cone_barrier_status(real_batch, cone_barrier_status[:2])
                        padded_batch = _with_cone_barrier_status(padded_batch, cone_barrier_status)

                    torch.manual_seed(1)
                    real_outputs = model(real_batch)
                    real_losses = model.compute_metrics(real_batch, real_outputs)
                    model.bbox_head.reset_memory()
                    torch.manual_seed(1)
                    padded_outputs = model(padded_batch)
                    padded_losses = model.compute_metrics(padded_batch, padded_outputs)
                    padded_losses["loss"].backward()

                    self.assertEqual(padded_losses.keys(), real_losses.keys())
                    if with_2d_head:
                        self.assertLessEqual(set(AUXILIARY_2D_LOSS_KEYS), real_losses.keys())
                    for key, value in real_losses.items():
                        torch.testing.assert_close(padded_losses[key], value, msg=key)
                    denoising = padded_outputs.detection3d().streampetr_head().denoising
                    self.assertIsNotNone(denoising)
                    self.assertNotIn(2, denoising.batch_indices.tolist())
                    self.assertEqual(
                        denoising.batch_indices.numel(),
                        real_outputs.detection3d()
                        .streampetr_head()
                        .denoising.batch_indices.numel(),
                    )
                    self.assertIsNotNone(padded_images.grad)
                    self.assertEqual(torch.count_nonzero(padded_images.grad[2]), 0)
                    self.assertGreater(torch.count_nonzero(padded_images.grad[0]), 0)
                    self.assertGreater(torch.count_nonzero(padded_images.grad[1]), 0)

    def test_a_batch_of_padding_alone_gives_a_zero_loss_over_the_whole_graph(self) -> None:
        """Test that a batch of padding alone gives a zero loss that reaches every branch.

        Input: a training batch whose two samples are both padding slots carrying 3D boxes, through
        the model alone and with the auxiliary FocalHead2D, the samples then carrying 2D rows too.
        A padding sample loses its boxes, so this is also the batch of a rank without ground truth.
        Expected: the batch supervises nothing, but it runs through every head so the ranks take
        the same steps: the loss and every 2D term are a zero that keeps the graph, the loss keys
        are those of a supervised batch, and backward reaches every branch of both heads.
        Check: the loss and the 2D terms are zero and the loss requires a gradient, no denoising
        query is seeded, the denoising loss keys exist, and every parameter of the classification
        and regression branches and of the 2D head has a gradient.
        """
        for with_2d_head in [False, True]:
            with self.subTest(with_2d_head=with_2d_head):
                auxiliary_2d_head = _build_focal_head() if with_2d_head else None
                model = _build_model(auxiliary_2d_head=auxiliary_2d_head).train()
                images, boxes, labels = _two_samples_with_boxes()
                batch_inputs = _build_batch_inputs(images, gt_boxes=boxes, gt_labels=labels)
                if with_2d_head:
                    batch_inputs = _with_2d_boxes(batch_inputs)
                batch_inputs = _with_padding(batch_inputs, [True, True])

                outputs = model(batch_inputs)
                losses = model.compute_metrics(batch_inputs, outputs)
                losses["loss"].backward()

                self.assertIsNone(outputs.detection3d().streampetr_head().denoising)
                self.assertEqual(float(losses["loss"].detach()), 0.0)
                self.assertTrue(losses["loss"].requires_grad)
                self.assertIn("dn_loss_cls", losses)
                self.assertIn("dn_loss_bbox", losses)
                branches = [model.bbox_head.cls_branches, model.bbox_head.reg_branches]
                if with_2d_head:
                    branches.append(model.auxiliary_2d_head)
                    for key in AUXILIARY_2D_LOSS_KEYS:
                        self.assertEqual(float(losses[key].detach()), 0.0, key)
                for branch in branches:
                    for name, parameter in branch.named_parameters():
                        self.assertIsNotNone(parameter.grad, name)

    def test_a_padded_eval_batch_keeps_one_entry_per_sample(self) -> None:
        """Test that a padded eval batch keeps one prediction and one eval entry per sample.

        Input: an eval batch of three frames with one box each, the middle one a padding slot.
        Expected: the predictions and the eval output keep one entry per sample in batch order, and
        the eval output flags the padding slot for the metrics.
        Check: the number of predictions and per-frame entries, the padding flags and the scene
        tokens.
        """
        model = _build_model().eval()
        images = torch.randn(3, NUM_CAMS, 3, *IMAGE_HW)
        box = _collated_box(0.0, 0.0, 0.5, 4.0, 2.0, 1.5, 0.2, 0.0, 0.0, 0.0)
        batch_inputs = _with_padding(
            _build_batch_inputs(
                images,
                scene_tokens=["db/a/0", "db/b/0", "db/c/0"],
                gt_boxes=[box, box, box],
                gt_labels=[torch.tensor([1])] * 3,
            ),
            [False, True, False],
        )

        with torch.no_grad():
            outputs = model(batch_inputs)
            eval_out = model.build_eval_output(batch_inputs, outputs)
            predictions = model.decode_outputs(batch_inputs, outputs)

        self.assertEqual(len(predictions.detection3d_predictions), 3)
        self.assertIsNotNone(eval_out.detection3d)
        frames = eval_out.detection3d.frames
        self.assertEqual(len(frames), 3)
        self.assertEqual([frame.is_padding for frame in frames], [False, True, False])
        self.assertEqual(
            [frame.frame_meta.scene_token for frame in frames if frame.frame_meta],
            [
                "db/a/0",
                "db/b/0",
                "db/c/0",
            ],
        )

    def test_a_padding_slot_starts_a_new_stream_and_leaves_the_next_epoch_alone(self) -> None:
        """Test that a padding slot starts a new stream and leaves the next epoch alone.

        Input: a lane that ends on a frame of scene ``a`` and is padded with a slot repeating that
        frame, followed by the first frame of the next epoch.
        Expected: the slot repeats the time of the frame before it, so the stream continuity starts
        a new stream for it, and the next epoch's first frame does not see it.
        Check: the outputs of the slot and of the next epoch's first frame against a model that saw
        neither.
        """
        model = _build_model().eval()
        fresh = deepcopy(model)
        earlier, last, next_first = (torch.randn(1, NUM_CAMS, 3, *IMAGE_HW) for _ in range(3))
        with torch.no_grad():
            model(_build_batch_inputs(earlier, timestamps=[3.5], scene_tokens=["a"]))
            model(_build_batch_inputs(last, timestamps=[4.0], scene_tokens=["a"]))
            slot = model(
                _with_padding(
                    _build_batch_inputs(last, timestamps=[4.0], scene_tokens=["a"]), [True]
                ),
            )
            model.on_train_epoch_start()
            after_slot = model(
                _build_batch_inputs(next_first, timestamps=[0.0], scene_tokens=["b"])
            )

            first_frame = fresh(_build_batch_inputs(last, timestamps=[4.0], scene_tokens=["a"]))
            fresh.on_train_epoch_start()
            alone = fresh(_build_batch_inputs(next_first, timestamps=[0.0], scene_tokens=["b"]))

        for observed, expected in ((slot, first_frame), (after_slot, alone)):
            observed_head = observed.detection3d().streampetr_head()
            expected_head = expected.detection3d().streampetr_head()
            torch.testing.assert_close(observed_head.all_cls_scores, expected_head.all_cls_scores)
            torch.testing.assert_close(observed_head.all_bbox_preds, expected_head.all_bbox_preds)


def _one_box_batch(batch_size: int = 1) -> ModelBatchInputs:
    """Give frames with one car each.

    Args:
        batch_size: Number of frames.

    Returns:
        The batch.
    """
    return _build_batch_inputs(
        torch.randn(batch_size, NUM_CAMS, 3, *IMAGE_HW),
        gt_boxes=[_collated_box(0.0, 0.0, 0.5, 4.0, 2.0, 1.5, 0.2, 0.0, 0.0, 0.0)] * batch_size,
        gt_labels=[torch.tensor([0])] * batch_size,
    )


class TestStreamPETRAuxiliary2DHead(unittest.TestCase):
    """The auxiliary 2D head of the model."""

    def test_auxiliary_2d_head_trains_on_the_2d_boxes_of_the_batch(self) -> None:
        """Test that the auxiliary 2D head trains on the 2D boxes and adds its losses to the total.

        Input: a training batch of two samples with one 3D box each and one 2D box on every camera
        but the last, through a StreamPETR model with the auxiliary FocalHead2D.
        Expected: the 2D head predicts on every camera image of the batch and adds its five losses,
        all finite, to the detection loss, and its classification layer is trained.
        Check: the number of 2D predictions, the five 2D losses finite, the total against the
        detection loss plus the five 2D terms, and the gradients of the 2D classification layer
        after backward.
        """
        model = _build_model(auxiliary_2d_head=_build_focal_head()).train()
        batch_inputs = _with_2d_boxes(_one_box_batch(batch_size=2))

        outputs = model(batch_inputs)
        losses = model.compute_metrics(batch_inputs, outputs)

        auxiliary = outputs.detection3d().streampetr_head().auxiliary_2d
        self.assertIsNotNone(auxiliary)
        self.assertEqual(auxiliary.cls_scores.shape[0], 2 * NUM_CAMS)
        for key in AUXILIARY_2D_LOSS_KEYS:
            self.assertTrue(torch.isfinite(losses[key]), key)
        gt_detections = batch_inputs.multi_task_gt_batch.detection3d_gt_batch
        padding_mask = batch_inputs.multi_task_gt_batch.padding_mask
        without_auxiliary = model.bbox_head.loss(
            outputs.detection3d().streampetr_head(),
            *_ground_truth(gt_detections, padding_mask),
            padding_mask=padding_mask,
        )
        torch.testing.assert_close(
            losses["loss"],
            without_auxiliary["loss"] + sum(losses[key] for key in AUXILIARY_2D_LOSS_KEYS),
        )
        losses["loss"].backward()
        for name, parameter in model.auxiliary_2d_head.cls.named_parameters():
            self.assertIsNotNone(parameter.grad, name)

    def test_the_auxiliary_2d_losses_train_the_image_features_and_leave_the_3d_head_alone(
        self,
    ) -> None:
        """Test that the 2D losses reach the image features and no parameter of the 3D head.

        Input: a training batch of two samples with 2D boxes through a model with the auxiliary
        FocalHead2D, back-propagating the five 2D losses alone.
        Expected: the 2D head supervises the image features it shares with the 3D head, so its
        losses reach the neck and the backbone, and no parameter of the 3D head, which reads the
        same features but none of the 2D outputs.
        Check: the neck and the backbone have non-zero gradients, the 3D head has none.
        """
        model = _build_model(auxiliary_2d_head=_build_focal_head()).train()
        batch_inputs = _with_2d_boxes(_one_box_batch(batch_size=2))

        outputs = model(batch_inputs)
        losses = model.compute_metrics(batch_inputs, outputs)
        sum(losses[key] for key in AUXILIARY_2D_LOSS_KEYS).backward()

        encoder = model.image_feature_extractor
        for module in (encoder.img_neck, encoder.img_backbone):
            self.assertTrue(
                any(
                    parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
                    for parameter in module.parameters()
                )
            )
        for name, parameter in model.bbox_head.named_parameters():
            self.assertIsNone(parameter.grad, name)

    def test_auxiliary_2d_head_trains_on_the_collated_2d_boxes_as_they_are(self) -> None:
        """Test that the model hands the collated 2D batch to the 2D head as it is.

        Input: a training batch whose cameras hold two 2D rows each, laid out by Box2DFieldIndex,
        with the object centers off the box middles, and a last camera without boxes.
        Expected: FocalHead2D takes the collated 2D batch, padded per camera with its valid
        counts, so the model hands it over as it is and splits nothing.
        Check: the five 2D terms of the model equal those of the 2D head's loss on the collated
        batch.
        """
        model = _build_model(auxiliary_2d_head=_build_focal_head()).train()
        rows = torch.tensor(
            [[10.0, 10.0, 60.0, 60.0, 30.0, 40.0], [70.0, 20.0, 110.0, 80.0, 95.0, 45.0]]
        )
        batch_inputs = _with_2d_boxes(_one_box_batch(), rows)
        outputs = model(batch_inputs)

        losses = model.compute_metrics(batch_inputs, outputs)

        expected = model.auxiliary_2d_head.loss(
            outputs.detection3d().streampetr_head().auxiliary_2d,
            batch_inputs.multi_task_gt_batch.detection2d_gt_batch,
            padding_mask=batch_inputs.multi_task_gt_batch.padding_mask,
        )
        for key in AUXILIARY_2D_LOSS_KEYS:
            torch.testing.assert_close(losses[key], expected[key], msg=key)

    def test_auxiliary_2d_head_needs_the_2d_boxes_in_training(self) -> None:
        """Test that a training batch without 2D boxes is refused, naming the transform.

        Input: a training batch without 2D ground truth, through a model with the auxiliary 2D head.
        Expected: the 2D head cannot train without 2D boxes, and skipping it would silently train
        the model without its auxiliary supervision, so the loss is refused and names the transform
        that adds the boxes.
        Check: a ValueError naming LoadAnnotations2DFromBoxes3D is raised.
        """
        model = _build_model(auxiliary_2d_head=_build_focal_head()).train()
        batch_inputs = _one_box_batch()

        outputs = model(batch_inputs)

        with self.assertRaisesRegex(ValueError, "LoadAnnotations2DFromBoxes3D"):
            model.compute_metrics(batch_inputs, outputs)

    def test_evaluation_skips_the_auxiliary_2d_head(self) -> None:
        """Test that evaluation neither runs the auxiliary 2D head nor needs 2D boxes.

        Input: a batch without 2D ground truth, through a model with the auxiliary 2D head in
        evaluation mode.
        Expected: the 2D head only supervises the image features in training, so evaluation neither
        runs it nor needs 2D boxes.
        Check: the outputs carry no auxiliary predictions and the losses no 2D term.
        """
        model = _build_model(auxiliary_2d_head=_build_focal_head()).eval()
        batch_inputs = _one_box_batch()

        with torch.no_grad():
            outputs = model(batch_inputs)
            losses = model.compute_metrics(batch_inputs, outputs)

        self.assertIsNone(outputs.detection3d().streampetr_head().auxiliary_2d)
        self.assertNotIn("loss_cls2d", losses)

    def test_the_auxiliary_2d_head_must_list_the_classes_of_the_3d_head_in_order(self) -> None:
        """Test that the auxiliary 2D head must list the classes of the 3D head in order.

        Input: an auxiliary 2D head over the classes of the 3D head in another order.
        Expected: the 2D labels are those of the projected 3D boxes and the 2D head reads the same
        annotated class masks, both by position, so the model refuses the head when it is built.
        Check: the ValueError naming auxiliary_2d_head.class_names.
        """
        with self.assertRaisesRegex(ValueError, r"auxiliary_2d_head\.class_names"):
            _build_model(auxiliary_2d_head=_build_focal_head(["traffic_cone", "car", "barrier"]))


class TestStreamPETRModelPartialAnnotations(unittest.TestCase):
    """The partially annotated classes in the losses of both heads."""

    def test_partial_annotations_mask_the_cone_barrier_terms_of_unannotated_frames(self) -> None:
        """Test that partial annotations drop the cone and barrier terms of both heads.

        Input: one training frame with one car and 2D boxes through a model with partial
        annotations and the auxiliary 2D head, scored with its traffic-cone and barrier status
        True, then False, then without the status, and once more with partial annotations removed.
        Expected: a frame annotated with traffic cones and barriers is scored exactly as without
        partial annotations. A frame annotated without them does not teach either head that they
        are absent: dropping their background terms lowers only the classification losses, of the
        matched and the denoising queries of the 3D head and of the 2D head, and the 2D heatmap
        loss, whose cone and barrier channels drop out. The status is required as soon as partial
        annotations are configured.
        Check: every loss term of the annotated frame against those without partial annotations,
        the three classification losses and the heatmap loss are lower without the cones and
        barriers, every other loss is unchanged, and the batch without the status raises a
        ValueError naming gt_traffic_cone_barrier_bbox_status.
        """
        torch.manual_seed(0)
        model = _build_model(
            auxiliary_2d_head=_build_focal_head(), partial_annotations=_cone_barrier_annotations()
        ).train()
        batch_inputs = _with_2d_boxes(_one_box_batch())
        outputs = model(batch_inputs)

        annotated = model.compute_metrics(_with_cone_barrier_status(batch_inputs, [True]), outputs)
        ignored = model.compute_metrics(_with_cone_barrier_status(batch_inputs, [False]), outputs)
        with self.assertRaisesRegex(ValueError, "gt_traffic_cone_barrier_bbox_status"):
            model.compute_metrics(batch_inputs, outputs)
        model.partial_annotations = None
        plain = model.compute_metrics(batch_inputs, outputs)

        self.assertEqual(annotated.keys(), plain.keys())
        for key, value in plain.items():
            self.assertTrue(torch.equal(annotated[key], value), key)
        self.assertLess(ignored["loss_cls"], annotated["loss_cls"])
        self.assertLess(ignored["dn_loss_cls"], annotated["dn_loss_cls"])
        self.assertLess(ignored["loss_cls2d"], annotated["loss_cls2d"])
        self.assertLess(ignored["loss_heatmap2d"], annotated["loss_heatmap2d"])
        for key in ("loss_bbox", "dn_loss_bbox", "loss_bbox2d", "loss_iou2d", "loss_centers2d"):
            self.assertTrue(torch.equal(ignored[key], annotated[key]), key)

    def test_partial_annotations_must_list_the_classes_of_the_head_in_order(self) -> None:
        """Test that partial annotations over another class order or class set are refused.

        Input: partial annotations over the head's classes in another order, or over one class
        more.
        Expected: the annotated class masks index the logits by position, so the model refuses
        them when it is built instead of leaving other classes unsupervised.
        Check: the ValueError naming both class lists.
        """
        for class_names in [
            # Only the two partially annotated classes swap, which happens to mask the same columns.
            ["car", "barrier", "traffic_cone"],
            # The car column would be masked in the unannotated frames and the traffic cone never.
            ["traffic_cone", "car", "barrier"],
            ["car", "traffic_cone", "barrier", "truck"],
        ]:
            with self.subTest(class_names=class_names):
                with self.assertRaisesRegex(
                    ValueError, r"bbox_head\.class_names in the same order"
                ):
                    _build_model(partial_annotations=_cone_barrier_annotations(class_names))
