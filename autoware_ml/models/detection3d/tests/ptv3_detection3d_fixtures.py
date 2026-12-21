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

"""Shared test fixtures for PTv3 task models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from autoware_ml.dataclasses.batch.detection3d import Detection3DGTBatch
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTBatch
from autoware_ml.dataclasses.geometry.point_clouds import PointCloudGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.geometry.bbox_3d.lidar_bbox3d import LidarBBoxes3D
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.detection3d.heads.transfusions.transfusion_head import TransFusionHead
from autoware_ml.models.detection3d.ptv3 import (
    PTv3BEVEncoder,
    PTv3BEVProjection,
    PTv3Det3DBEVNeck,
    PTv3Detection3DModel,
    PTv3Det3DFeatureFusion,
)
from autoware_ml.models.detection3d.task_modules.assigners import HungarianAssigner3D
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    ScoreThresholdConfig,
    TransFusionBBoxCoder,
)
from autoware_ml.models.detection3d.task_modules.match_costs import (
    BBoxBEVL1Cost,
    ClassificationCost,
    IoU3DCost,
)
from autoware_ml.models.segmentation3d.encoders.ptv3 import (
    LitePTEncoder,
    PointTransformerV3Encoder,
)
from autoware_ml.models.segmentation3d.encoders.voxel import (
    SweepSplitVoxelFeatureEncoder,
    VoxelFeatureEncoder,
)
from autoware_ml.models.segmentation3d.heads.ptv3 import PTv3Seg3DDecoderHead
from autoware_ml.models.segmentation3d.ptv3 import PTv3Segmentation3DModel
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.preprocessing.detection3d.point_pillar_preprocessor import PointPillarPreprocessor
from autoware_ml.types.geometry import Box3DCenterCoordinateType

POINT_CLOUD_RANGE = [0.0, 0.0, -2.0, 8.0, 8.0, 2.0]


def build_ptv3_encoder(
    in_channels: int = SweepSplitVoxelFeatureEncoder.out_channels,
    patch_sizes: Sequence[int] | None = None,
    enc_channels: Sequence[int] = (8, 16),
) -> PointTransformerV3Encoder:
    """Return a small PTv3 encoder suitable for unit tests, one stage per encoder width.

    Args:
        in_channels: Channels of the voxel features the encoder embeds.
        patch_sizes: Attention window of every level, the input level first, 4 for every
            level when None.
        enc_channels: Width of every encoder level.

    Returns:
        An encoder with one block per level.
    """
    num_stages = len(enc_channels)
    return PointTransformerV3Encoder(
        in_channels=in_channels,
        order=("z",),
        stride=(2,) * (num_stages - 1),
        enc_depths=(1,) * num_stages,
        enc_channels=tuple(enc_channels),
        enc_num_head=tuple(channels // 8 for channels in enc_channels),
        enc_patch_size=tuple(patch_sizes) if patch_sizes is not None else (4,) * num_stages,
        mlp_ratio=2.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        pre_norm=True,
        shuffle_orders=False,
        enable_rpe=False,
        enable_flash=False,
        upcast_attention=False,
        upcast_softmax=False,
    )


def build_seg3d_head(
    num_classes: int = 3,
    dec_depths: Sequence[int] = (1,),
    ignore_index: int = -1,
    class_names: Sequence[str] | None = None,
    class_sets: Mapping[str, Sequence[str]] | None = None,
    patch_sizes: Sequence[int] | None = None,
    enc_channels: Sequence[int] = (8, 16),
) -> PTv3Seg3DDecoderHead:
    """Return a small PTv3 segmentation decoder head matching the test encoder.

    Args:
        num_classes: Number of segmentation classes.
        dec_depths: Blocks of the one decoder level.
        patch_sizes: Attention window of every encoder level, the decoder levels use the leading
            ones, 4 for every level when None.
        enc_channels: Width of every encoder level, the decoder mirrors all but the deepest.
        ignore_index: Target value excluded from the loss.
        class_names: Class names in index order, needed to resolve ``class_sets``.
        class_sets: Label sets, set name to member class names.

    Returns:
        A one-level decoder head over the test encoder's channels.
    """
    return PTv3Seg3DDecoderHead(
        num_classes=num_classes,
        ignore_index=ignore_index,
        class_names=class_names,
        class_sets=class_sets,
        order=("z",),
        enc_channels=tuple(enc_channels),
        dec_depths=dec_depths,
        dec_channels=tuple(enc_channels[:-1]),
        dec_num_head=tuple(channels // 8 for channels in enc_channels[:-1]),
        dec_patch_size=(
            tuple(patch_sizes[: len(enc_channels) - 1])
            if patch_sizes is not None
            else (4,) * (len(enc_channels) - 1)
        ),
        mlp_ratio=2.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=False,
        upcast_attention=False,
        upcast_softmax=False,
        mixed_voxel_weight=0.0,
    )


def build_seg3d_model(
    point_cloud_range: Sequence[float] = POINT_CLOUD_RANGE,
    voxel_encoder_type: type[VoxelFeatureEncoder] = SweepSplitVoxelFeatureEncoder,
    patch_sizes: Sequence[int] = (4, 4),
    enc_channels: Sequence[int] = (8, 16),
    dec_depths: Sequence[int] = (1,),
) -> PTv3Segmentation3DModel:
    """Return a small PTv3 segmentation model for tests.

    Args:
        point_cloud_range: Range the export geometry is derived from.
        voxel_encoder_type: Voxel feature encoder feeding the embedding stem.
        patch_sizes: Attention window of every level, the input level first.
        enc_channels: Width of every encoder level.
        dec_depths: Blocks of every decoder level.

    Returns:
        The segmentation model on the CPU.
    """
    return PTv3Segmentation3DModel(
        log_dict_configs=LogDictConfigs(prog_bar=False),
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        encoder=build_ptv3_encoder(voxel_encoder_type.out_channels, patch_sizes, enc_channels),
        voxel_encoder=voxel_encoder_type(),
        seg3d_head=build_seg3d_head(
            dec_depths=dec_depths, patch_sizes=patch_sizes, enc_channels=enc_channels
        ),
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
        grid_size=1.0,
        point_cloud_range=list(point_cloud_range),
    )


def build_bev_encoder() -> PTv3BEVEncoder:
    """Return a lightweight BEV encoder for PTv3 detection tests."""
    return PTv3BEVEncoder(
        in_channels=16,
        hidden_channels=32,
        out_channels=64,
        dilations=(1, 2, 1),
    )


def build_bev_neck() -> PTv3Det3DBEVNeck:
    """Return a lightweight detection BEV neck matching the test encoder."""
    return PTv3Det3DBEVNeck(
        fusion=PTv3Det3DFeatureFusion(in_channels=16, skip_channels=8, out_channels=16),
        bev_projector=PTv3BEVProjection(
            in_channels=16,
            out_channels=16,
            output_shape=[8, 8],
        ),
        bev_encoder=build_bev_encoder(),
    )


CLASS_NAMES = ("car", "pedestrian")
SCORE_THRESHOLD_CONFIGS = (
    ScoreThresholdConfig(class_names=list(CLASS_NAMES), score_threshold=0.1),
)


def build_transfusion_head(
    point_cloud_range: Sequence[float] = POINT_CLOUD_RANGE,
    score_threshold_configs: Sequence[ScoreThresholdConfig] | None = SCORE_THRESHOLD_CONFIGS,
    use_velocity: bool = True,
) -> TransFusionHead:
    """Return a lightweight TransFusion head for PTv3 tests.

    Args:
        point_cloud_range: Range of the BEV canvas the head decodes on.
        score_threshold_configs: Score thresholds of the box coder, ``None`` to keep every
            proposal.
        use_velocity: Whether the head predicts the velocity of its boxes.

    Returns:
        The head on the CPU.
    """
    common_heads = {"centers": (2, 2), "heights": (1, 2), "dims": (3, 2), "rots": (2, 2)}
    if use_velocity:
        common_heads["vels"] = (2, 2)
    return TransFusionHead(
        num_proposals=8,
        auxiliary=False,
        in_channels=64,
        hidden_channel=32,
        class_names=list(CLASS_NAMES),
        num_decoder_layers=1,
        num_heads=4,
        feedforward_channels=64,
        common_heads=common_heads,
        use_velocity=use_velocity,
        bbox_coder=TransFusionBBoxCoder(
            pc_range=list(point_cloud_range[:2]),
            class_names=list(CLASS_NAMES),
            score_threshold_configs=score_threshold_configs,
            out_size_factor=1,
            voxel_size=[1.0, 1.0],
            post_center_range=[
                point_cloud_range[0] - 1.0,
                point_cloud_range[1] - 1.0,
                -5.0,
                point_cloud_range[3] + 2.0,
                point_cloud_range[4] + 2.0,
                5.0,
            ],
            code_size=10 if use_velocity else 8,
        ),
        assigner=HungarianAssigner3D(
            cls_cost=ClassificationCost(weight=0.15),
            reg_cost=BBoxBEVL1Cost(weight=0.25),
            iou_cost=IoU3DCost(weight=0.25),
            point_cloud_range=list(point_cloud_range),
        ),
        point_cloud_range=list(point_cloud_range),
        voxel_size=[1.0, 1.0, 4.0],
        out_size_factor=1,
        code_weights=[1.0] * 8 + [0.2, 0.2] * use_velocity,
        min_radius=1,
        gaussian_overlap=0.1,
        post_max_size=10,
        nms_min_radius=1.0,
        dense_heatmap_pooling_class_names=[],
    )


def build_trans_model(
    freeze_encoder: bool = False,
    point_cloud_range: Sequence[float] = POINT_CLOUD_RANGE,
    voxel_encoder_type: type[VoxelFeatureEncoder] = SweepSplitVoxelFeatureEncoder,
    patch_sizes: Sequence[int] = (4, 4),
    score_threshold_configs: Sequence[ScoreThresholdConfig] | None = SCORE_THRESHOLD_CONFIGS,
    use_velocity: bool = True,
) -> PTv3Detection3DModel:
    """Return a PTv3 + TransFusionHead detection model for tests.

    Args:
        freeze_encoder: Whether the encoder is frozen during training.
        point_cloud_range: Range of the BEV canvas and of the export geometry.
        voxel_encoder_type: Voxel feature encoder feeding the embedding stem.
        patch_sizes: Attention window of every level, the input level first.
        score_threshold_configs: Score thresholds of the box coder, ``None`` to keep every
            proposal.
        use_velocity: Whether the head predicts the velocity of its boxes.

    Returns:
        The detection model on the CPU.
    """
    return PTv3Detection3DModel(
        log_dict_configs=LogDictConfigs(prog_bar=False),
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        encoder=build_ptv3_encoder(voxel_encoder_type.out_channels, patch_sizes),
        voxel_encoder=voxel_encoder_type(),
        bev_neck=build_bev_neck(),
        bbox_head=build_transfusion_head(point_cloud_range, score_threshold_configs, use_velocity),
        freeze_encoder=freeze_encoder,
        grid_size=1.0,
        point_cloud_range=list(point_cloud_range),
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
    )


def build_points() -> torch.Tensor:
    """Return one small point cloud laid out as (x, y, z, intensity, time_lag)."""
    coord = torch.tensor(
        [
            [0.2, 0.5, 0.0],
            [1.1, 1.3, 0.2],
            [2.0, 1.5, 0.4],
            [3.2, 2.1, 0.1],
            [4.4, 3.0, 0.0],
            [5.1, 4.4, 0.3],
            [6.5, 5.0, 0.2],
            [7.0, 6.1, 0.1],
        ],
        dtype=torch.float32,
    )
    intensity = torch.linspace(0.1, 0.9, steps=coord.shape[0]).unsqueeze(1)
    time_lag = torch.zeros((coord.shape[0], 1), dtype=torch.float32)
    # The last point is a sweep return, so the segmentation excludes it from the metrics
    time_lag[-1] = 0.1
    return torch.cat([coord, intensity, time_lag], dim=1)


def build_preprocessor(
    point_cloud_range: Sequence[float] = POINT_CLOUD_RANGE,
) -> PointPillarPreprocessor:
    """Return the voxelizer the PTv3 models read their encoder inputs from."""
    return PointPillarPreprocessor(
        voxel_size=[1.0, 1.0, 1.0],
        point_cloud_range=list(point_cloud_range),
        max_num_points=32,
        max_voxels=4096,
        eval_max_voxels=4096,
    )


def build_batch(with_segmentation3d: bool = True) -> ModelGTBatch:
    """Return one single frame PTv3 batch with segmentation and box targets."""
    points = build_points()
    segment = torch.arange(points.shape[0], dtype=torch.int64) % 3
    segment[-1] = -1
    gt_boxes, gt_labels = build_targets()
    return ModelGTBatch(
        point_cloud_gt_batch=PointCloudGTBatch(
            points=points,
            batch_indices=torch.zeros(points.shape[0], dtype=torch.int32),
            batch_size=1,
            timestamp_difference_dim=4,
        ),
        detection3d_gt_batch=Detection3DGTBatch.collate_gt_samples(
            detection3d_gt_bboxes_3d=[
                LidarBBoxes3D(
                    bbox_params=torch.cat(
                        [gt_boxes[0], torch.zeros((gt_boxes[0].shape[0], 1))], dim=1
                    ),
                    bbox_labels=gt_labels[0].to(torch.int32),
                    bbox_label_names=["car"],
                    bbox_num_lidar_points=torch.tensor([8], dtype=torch.int32),
                    bbox_instance_ids=torch.tensor([0]),
                    bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
                )
            ],
            max_num_3d_gt_bboxes=4,
        ),
        segmentation3d_gt_batch=(
            Segmentation3DGTBatch(
                gt_semantic_masks=segment,
                batch_indices=torch.zeros(points.shape[0], dtype=torch.int32),
            )
            if with_segmentation3d
            else None
        ),
        image_gt_batch=None,
        padding_mask=torch.zeros(1, dtype=torch.bool),
    )


def build_inputs(
    device: torch.device | None = None, is_training: bool = True
) -> dict[str, torch.Tensor]:
    """Return one small PTv3 input batch, voxelized the way the runtime does it.

    Args:
      device: Device the batch moves to before voxelization, CPU when omitted.
      is_training: Voxel budget mode of the preprocessor.

    Returns:
      dict[str, torch.Tensor]: The model inputs of the voxelized batch.
    """
    batch = build_batch()
    if device is not None:
        batch = batch.to_device(device)
    preprocessor = DataPreprocessor(preprocessor_modules=[build_preprocessor()])
    return preprocessor(batch, is_training=is_training)


def whole_level_patch_sizes(multi_task_batch_inputs: ModelBatchInputs) -> tuple[int, ...]:
    """Return every level's voxel count of a single-sample batch, the input level first.

    Under these windows ``forward()``, whose window is a level's whole sample, attends like the
    export, whose window is the configured patch size.

    Args:
        multi_task_batch_inputs: The preprocessed single-sample batch.

    Returns:
        One voxel count per encoder level.
    """
    model = build_seg3d_model().to(multi_task_batch_inputs.voxels_data.voxels.device)
    tensors = model.serialize_points(multi_task_batch_inputs)
    pooled = (
        tensors[f"serialized_pooling_{stage}_grid_coord"]
        for stage in range(len(model.encoder.stride))
    )
    return tuple(len(coords) for coords in (tensors["grid_coord"], *pooled))


def build_targets() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return one simple detection target batch."""
    gt_boxes = [
        torch.tensor(
            [[2.5, 3.0, 0.2, 1.8, 0.9, 1.6, 0.1, 0.0, 0.0]],
            dtype=torch.float32,
        )
    ]
    gt_labels = [torch.tensor([0], dtype=torch.long)]
    return gt_boxes, gt_labels


def move_batch_to_device(
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Copy a PTv3 input batch onto one device."""
    return {name: value.to(device) for name, value in batch.items()}


def move_targets_to_device(
    gt_boxes: list[torch.Tensor],
    gt_labels: list[torch.Tensor],
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Copy detection targets onto one device."""
    return (
        [boxes.to(device) for boxes in gt_boxes],
        [labels.to(device) for labels in gt_labels],
    )


def build_litept_encoder() -> LitePTEncoder:
    """Return a small LitePT encoder exercising both gating directions.

    Stages 0 and 1 are convolution-only and stage 2 is attention-only, so the
    encoder covers a pooling stage that needs no serialization order (0) and one
    that does (1), with no base-level order at all.
    """
    return LitePTEncoder(
        in_channels=SweepSplitVoxelFeatureEncoder.out_channels,
        order=("z",),
        stride=(2, 2),
        enc_depths=(1, 1, 1),
        enc_channels=(12, 24, 24),
        enc_num_head=(1, 2, 2),
        enc_patch_size=(2, 2, 2),
        mlp_ratio=2.0,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        shuffle_orders=False,
        enable_flash=False,
        enc_conv=(True, True, False),
        enc_attn=(False, False, True),
        enc_rope_base=100.0,
    )


def build_litept_seg3d_head(num_classes: int = 3) -> PTv3Seg3DDecoderHead:
    """Return a LitePT-style decoder head: unpooling only, no decoder blocks."""
    return PTv3Seg3DDecoderHead(
        num_classes=num_classes,
        ignore_index=-1,
        order=("z",),
        enc_channels=(12, 24, 24),
        dec_depths=(0, 0),
        dec_channels=(12, 24),
        dec_num_head=(1, 2),
        dec_patch_size=(2, 2),
        mlp_ratio=2.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=False,
        upcast_attention=False,
        upcast_softmax=False,
        mixed_voxel_weight=0.0,
    )


def build_litept_seg3d_model(
    point_cloud_range: Sequence[float] = POINT_CLOUD_RANGE,
) -> PTv3Segmentation3DModel:
    """Return a LitePT segmentation model using the unchanged PTv3 task wrapper."""
    return PTv3Segmentation3DModel(
        log_dict_configs=LogDictConfigs(prog_bar=False),
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        encoder=build_litept_encoder(),
        voxel_encoder=SweepSplitVoxelFeatureEncoder(),
        seg3d_head=build_litept_seg3d_head(),
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
        grid_size=1.0,
        point_cloud_range=list(point_cloud_range),
    )


def build_point_chain() -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Features of three stages, the pooling clusters and the voxel coordinates of a sample."""
    generator = torch.Generator().manual_seed(0)
    feats = [torch.randn((12, 4), generator=generator), torch.randn((6, 8), generator=generator)]
    feats.append(torch.randn((3, 16), generator=generator))
    clusters = [torch.arange(12) // 2, torch.arange(6) // 2]
    grid_coords = [
        torch.randint(0, 8, (12, 3), generator=generator),
        torch.randint(0, 4, (6, 3), generator=generator),
    ]
    return feats, clusters, grid_coords
