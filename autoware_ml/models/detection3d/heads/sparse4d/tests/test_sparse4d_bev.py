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

"""Tests for the dense BEV branch of the Sparse4D head."""

from __future__ import annotations

import itertools
import math
import unittest

import torch

from autoware_ml.models.detection3d.heads.sparse4d.bev_aggregation import BEVKeypointAggregation
from autoware_ml.models.detection3d.heads.sparse4d.keypoint_aggregation import (
    KeypointFeatureAggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.voxel_aggregation import (
    VoxelKeypointAggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator
from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import Sparse4DHead
from autoware_ml.models.detection3d.heads.sparse4d.trackers.temporal_state import (
    TemporalStateInputs,
)
from autoware_ml.models.detection3d.ptv3 import PTv3BEVEncoder
from autoware_ml.models.multi.sparse4d.lidar_stages import PTv3StageBEVPyramid
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import POINT_CLOUD_RANGE
from autoware_ml.models.multi.sparse4d.tests.sparse4d_fixtures import (
    build_sparse4d_head,
    forward_frame,
    gt_batch,
    head_loss,
    make_anchor,
    random_stage,
)
from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import BEVLevel

BEV_CHANNELS = 16


def _pyramid(
    stage_strides: tuple[int, ...] = (1,),
    projected_strides: tuple[int, ...] = (1,),
    num_downsampled: int = 0,
    point_cloud_range: list[float] = POINT_CLOUD_RANGE,
    encoder_channels: int = BEV_CHANNELS,
) -> PTv3StageBEVPyramid:
    return PTv3StageBEVPyramid(
        point_cloud_range=point_cloud_range,
        grid_size=1.0,
        stage_strides=stage_strides,
        projected_strides=projected_strides,
        in_channels=32,
        channels=BEV_CHANNELS,
        bev_encoder=PTv3BEVEncoder(
            encoder_channels, encoder_channels, encoder_channels, dilations=[1]
        ),
        num_downsampled=num_downsampled,
    )


# Whether a head samples the voxels and the BEV maps, by its sources
SOURCES = {"voxels": (True, False), "voxels_bev": (True, True), "bev": (False, True)}


def _head(sources: str, multiscale: bool = False, **overrides: object) -> Sparse4DHead:
    """A test head sampling the named sources.

    A BEV only head reads a halved BEV level too. A multiscale head samples two stages and
    projects both with a halved BEV level on top.
    """
    sample_voxels, with_bev = SOURCES[sources]
    strides = (1, 2) if multiscale else (1,)
    return build_sparse4d_head(
        make_anchor(),
        sample_voxels=sample_voxels,
        feature_strides=strides,
        bev_pyramid=_pyramid(
            stage_strides=strides,
            projected_strides=strides,
            num_downsampled=int(multiscale or not sample_voxels),
        )
        if with_bev
        else None,
        **overrides,
    )


class TestBEVSampling(unittest.TestCase):
    def test_pyramid_projects_the_stages_and_halves_the_encoded_map(self) -> None:
        """
        Input: a pyramid that projects the stride 1 and the stride 2 stages and halves the encoded
          map once, given one stage of each stride on an 8 m grid.
        Expected: three levels of 8, 4 and 2 cells per side with cells of 1, 2 and 4 m, and the
          halved level starts 1 m before the range, centered on the cells of the stride 2 map.
        """
        pyramid = _pyramid(
            stage_strides=(1, 2),
            projected_strides=(1, 2),
            num_downsampled=1,
            point_cloud_range=[0.0, 0.0, 0.0, 8.0, 8.0, 8.0],
        ).eval()
        stages = [random_stage((8, 8, 8), 32), random_stage((4, 4, 4), 16, seed=1)]

        levels = pyramid(stages)

        self.assertEqual(
            [tuple(level.feat.shape) for level in levels],
            [(1, BEV_CHANNELS, 8, 8), (1, BEV_CHANNELS, 4, 4), (1, BEV_CHANNELS, 2, 2)],
        )
        self.assertEqual([level.cell_size for level in levels], [1.0, 2.0, 4.0])
        self.assertEqual(
            [level.grid_origin for level in levels], [(0.0, 0.0), (0.0, 0.0), (-1.0, -1.0)]
        )

    def test_pyramid_trains_under_bf16_autocast(self) -> None:
        """
        Input: a training pyramid with a halved level, given fp32 stages under bf16 autocast.
        Expected: every BEV level is bf16 and the gradient reaches the stage features.
        """
        pyramid = _pyramid(num_downsampled=1, point_cloud_range=[0.0, 0.0, 0.0, 8.0, 8.0, 8.0])
        stage = random_stage((8, 8, 8), 32)
        feat = stage.feat.clone().requires_grad_()

        with torch.autocast("cpu", dtype=torch.bfloat16):
            levels = pyramid([stage._replace(feat=feat)])
        sum(level.feat.float().sum() for level in levels).backward()

        self.assertEqual([level.feat.dtype for level in levels], [torch.bfloat16] * 2)
        self.assertTrue(feat.grad.abs().sum() > 0)

    def test_a_downsampled_level_reads_the_cell_its_convolution_centers_on(self) -> None:
        """
        Input: a halving convolution that copies the center tap, over a map with one hot cell.
        Expected: the coarse level reads the hot value at the metric center of the fine cell, which
          a stride 2 convolution with padding 1 centers its coarse cell on.
        Check: the sampled value at the fine cell center.
        """
        pyramid = _pyramid(num_downsampled=1, point_cloud_range=[0.0, 0.0, 0.0, 8.0, 8.0, 8.0])
        convolution = pyramid.downsample[0][0]
        with torch.no_grad():
            convolution.weight.zero_()
            convolution.weight[range(BEV_CHANNELS), range(BEV_CHANNELS), 1, 1] = 1.0
            fine = torch.zeros((1, BEV_CHANNELS, 8, 8))
            fine[..., 4, 2] = 1.0
            coarse = BEVLevel(
                convolution(fine), pyramid.grids[1].origin, pyramid.grids[1].cell_size
            )

        # Fine cell (x 2, y 4) of 1 m centers at (2.5, 4.5)
        value = coarse.sample(torch.tensor([[[[2.5, 4.5, 0.0]]]]))

        self.assertTrue(torch.allclose(value, torch.ones_like(value)))

    def test_pyramid_rejects_a_stride_that_is_not_a_stage(self) -> None:
        """
        Input: a pyramid that projects the stride 4 while its stages have the strides 1 and 2.
        Expected: ValueError naming the projected strides.
        """
        with self.assertRaisesRegex(ValueError, "projected_strides"):
            _pyramid(stage_strides=(1, 2), projected_strides=(4,))

    def test_pyramid_rejects_a_pyramid_that_projects_no_stage(self) -> None:
        """
        Input: a pyramid of the stride 1 that projects no stride.
        Expected: ValueError at construction, the forward would otherwise fail on the empty maps.
        """
        with self.assertRaisesRegex(ValueError, "non-empty sorted subset"):
            _pyramid(projected_strides=())

    def test_pyramid_rejects_stages_of_another_count_than_its_strides(self) -> None:
        """
        Input: a pyramid of the strides 1 and 2 given one stage.
        Expected: ValueError, the stage of a stride would be read from the wrong level.
        """
        pyramid = _pyramid(stage_strides=(1, 2), projected_strides=(2,))
        with self.assertRaisesRegex(ValueError, r"strides \[1, 2\], but got 1 stages"):
            pyramid([random_stage((8, 8, 2), 5)])

    def test_every_parameter_of_every_sampling_mode_trains(self) -> None:
        """
        Input: a head of every sampled sources, with one or two stages, trained on one box.
        Expected: every trainable parameter gets a gradient, and every block holds the voxel
          sampling of a head that samples the voxels, then the BEV sampling of a head with BEV
          maps.
        """
        for sources, multiscale in itertools.product(SOURCES, (False, True)):
            with self.subTest(sources=sources, multiscale=multiscale):
                head = _head(sources, multiscale)
                head.criterion.cls_threshold_to_reg = 1.0
                stages = [random_stage(grid.grid_dims, 48) for grid in head.level_grids]
                gt = gt_batch(
                    [torch.tensor([[4.0, 4.0, 0.0, 4.5, 1.9, 1.7, 0.4, 0.0, 0.0]])],
                    [torch.tensor([1])],
                )

                losses = head_loss(head, forward_frame(head, stages, gt_detections=gt), gt, [0])
                losses["loss"].backward()

                missing = [
                    name
                    for name, parameter in head.named_parameters()
                    if parameter.requires_grad and parameter.grad is None
                ]
                self.assertEqual(missing, [])
                sample_voxels, with_bev = SOURCES[sources]
                expected = [VoxelKeypointAggregation] * sample_voxels + [
                    BEVKeypointAggregation
                ] * with_bev
                for block in head.blocks:
                    self.assertEqual(
                        [type(part) for part in block.deformable.aggregations], expected
                    )

    def test_a_bev_head_exports_the_training_forward(self) -> None:
        """
        Input: heads sampling the voxels and the BEV maps or the BEV maps alone, of one stage or
          of two stages with a halved BEV level on top, run in training form and in export form
          for two frames of one scene, the export form fed the state it returned.
        Expected: the export form decodes both frames as the training form does and returns the
          state the instance bank caches.
        """
        pose1 = torch.eye(4, dtype=torch.float64)[None]
        pose2 = pose1.clone()
        pose2[0, :2, :2] = torch.tensor(
            [[math.cos(0.2), -math.sin(0.2)], [math.sin(0.2), math.cos(0.2)]]
        )
        pose2[0, :3, 3] = torch.tensor([1.0, 0.5, 0.0])
        for sources, multiscale in itertools.product(("voxels_bev", "bev"), (False, True)):
            with self.subTest(sources=sources, multiscale=multiscale):
                head = _head(sources, multiscale, num_temp_instances=4).eval()
                stages = [random_stage(grid.grid_dims, 48) for grid in head.level_grids]

                with torch.no_grad():
                    train1 = forward_frame(head, stages, 100.0, None, ["scene"], lidar2global=pose1)
                    export1 = head.forward_temporal_export(
                        stages, head.temporal_state_export_inputs(torch.device("cpu"))
                    )
                    train2 = forward_frame(head, stages, 100.5, None, ["scene"], lidar2global=pose2)
                    export2 = head.forward_temporal_export(
                        stages,
                        TemporalStateInputs(
                            temp_instance_feature=export1.temp_instance_feature_out,
                            temp_anchor=export1.temp_anchor_out,
                            temp_confidence=export1.temp_confidence_out,
                            temp_valid=torch.ones(1),
                            time_interval=torch.tensor([0.5]),
                            prev2current=torch.linalg.solve(pose2, pose1).to(torch.float32),
                        ),
                    )

                for train, export in ((train1, export1), (train2, export2)):
                    for exported, trained in (
                        (export.classification, train.classification),
                        (export.prediction, train.prediction),
                        (export.quality, train.quality),
                    ):
                        torch.testing.assert_close(exported, trained[:, -1], atol=1e-5, rtol=0)
                bank = head.instance_bank
                torch.testing.assert_close(
                    export2.temp_instance_feature_out, bank._cached_feature, atol=1e-5, rtol=0
                )
                torch.testing.assert_close(
                    export2.temp_anchor_out, bank._cached_anchor, atol=1e-4, rtol=0
                )
                torch.testing.assert_close(
                    export2.temp_confidence_out, bank._cached_confidence, atol=1e-5, rtol=0
                )
                self.assertTrue(torch.equal(export2.temp_query_index_out, bank._cached_query_index))

    def test_a_bev_only_head_rejects_voxels_outside_its_grid(self) -> None:
        """
        Input: a BEV only head and a stage whose first voxel lies one cell past the grid in x.
        Expected: ValueError, as the sparse lookup raises it. Without the check the voxel would
          land in the first cell of the next row of the BEV map.
        """
        head = _head("bev")
        stage = random_stage(head.level_grids[0].grid_dims, 6)
        grid_coord = stage.grid_coord.clone()
        grid_coord[0, 0] = head.level_grids[0].grid_dims[0]

        with self.assertRaisesRegex(ValueError, "lie outside the grid"):
            head.keypoint_sources([stage._replace(grid_coord=grid_coord)])

    def test_head_rejects_bev_settings_that_do_not_go_together(self) -> None:
        """
        Input: a head that samples neither the voxels nor BEV maps, and a head whose BEV pyramid
          projects stages of other strides than the head samples.
        Expected: ValueError for each, naming the mismatch.
        """
        cases = {
            "sparse voxels, BEV maps or both": {"sample_voxels": False},
            "BEV pyramid projects stages of": {
                "bev_pyramid": _pyramid(stage_strides=(1, 2), projected_strides=(1,))
            },
        }
        for match, overrides in cases.items():
            with self.subTest(match), self.assertRaisesRegex(ValueError, match):
                build_sparse4d_head(make_anchor(), **overrides)

    def test_a_block_samples_at_least_one_source(self) -> None:
        """
        Input: a keypoint feature aggregation without any feature source.
        Expected: ValueError, the block would have no features to output.
        """
        with self.assertRaisesRegex(ValueError, "at least one feature source"):
            KeypointFeatureAggregation(
                kps_generator=SparseBox3DKeyPointsGenerator(
                    embed_dims=32, fix_scale=((0.0, 0.0, 0.0),), num_learnable_pts=0
                ),
                aggregations=[],
            )

    def test_bev_branch_rejects_settings_and_inputs_it_was_not_built_for(self) -> None:
        """
        Input: a BEV branch whose channels do not split into its groups, and a branch of two
          levels called with no levels.
        Expected: ValueError for both.
        """
        with self.assertRaisesRegex(ValueError, "not divisible by num_groups 3"):
            BEVKeypointAggregation(
                embed_dims=32, channels=BEV_CHANNELS, num_groups=3, num_levels=1, num_points=1
            )
        branch = BEVKeypointAggregation(
            embed_dims=32, channels=BEV_CHANNELS, num_groups=4, num_levels=2, num_points=1
        )
        with self.assertRaisesRegex(ValueError, "2 levels"):
            branch(torch.zeros(1, 1, 32), torch.zeros(1, 1, 1, 3), [])
