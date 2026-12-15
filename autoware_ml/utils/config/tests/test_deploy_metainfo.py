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

"""Composition tests for the per-module deploy metainfo blocks."""

from __future__ import annotations

import unittest

from omegaconf import OmegaConf

from autoware_ml.utils.config.tests.config_roots import compose_task
from autoware_ml.models.segmentation3d.ptv3_base import PTv3BaseModel
from autoware_ml.utils.deploy import merge_module_onnx_cfg

PTV3_CONFIGS = (
    "tasks/multi/ptv3/t4dataset/voxel012_b8_100e_t4dataset_122m",
    "tasks/multi/litept/t4dataset/voxel012_b8_100e_t4dataset_122m",
    "tasks/segmentation3d/ptv3/t4dataset/voxel012_b16_50e_t4dataset_122m",
    "tasks/segmentation3d/litept/t4dataset/voxel012_b16_50e_t4dataset_122m",
    "tasks/detection3d/ptv3/t4dataset/voxel012_b8_30e_t4dataset_122m",
    "tasks/multi/ptv3/nuscenes/voxel005_b16_100e_nuscenes_51m",
    "tasks/segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m",
    "tasks/detection3d/ptv3/nuscenes/voxel005_b16_30e_nuscenes_51m",
)
SPARSE4D_CONFIGS = ("tasks/multi/sparse4d/t4dataset/voxel012_b8_24e_t4dataset_122m",)
# Every config exporting the PTv3 encoder, with the name its model gives the encoder graph
ENCODER_CONFIGS = (
    *((name, "ptv3_encoder") for name in PTV3_CONFIGS),
    *((name, "lidar_encoder") for name in SPARSE4D_CONFIGS),
)
HEAD_GRAPHS = ("ptv3_seg3d_head", "ptv3_det3d_head", "seg3d_head", "det3d_head")


class TestEncoderDeployMetainfo(unittest.TestCase):
    """Metainfo of the PTv3 encoder graph, under the name every model gives it."""

    CONFIGS = ENCODER_CONFIGS

    def test_serialization_orders_match_export_order(self) -> None:
        """Input: every encoder config. Expected: the orders the exported graph is built with."""
        for config_name, encoder_graph in self.CONFIGS:
            with self.subTest(config=config_name):
                cfg = compose_task(config_name)
                module_cfg = merge_module_onnx_cfg(cfg.deploy.onnx, encoder_graph)
                self.assertEqual(
                    list(module_cfg.metainfo.serialization_orders),
                    list(PTv3BaseModel.EXPORT_ORDER),
                )

    def test_stamps_the_attention_windows(self) -> None:
        """Input: every encoder config. Expected: one attention window per level, as configured.

        `patch_order` is built from the per-level attention window on both sides of the
        deployment boundary, so the artifact records the windows it was exported with.
        """
        for config_name, encoder_graph in self.CONFIGS:
            with self.subTest(config=config_name):
                cfg = compose_task(config_name)
                module_cfg = merge_module_onnx_cfg(cfg.deploy.onnx, encoder_graph)
                patch_sizes = OmegaConf.to_container(module_cfg.metainfo.patch_sizes, resolve=True)
                self.assertEqual(patch_sizes, list(cfg.model.encoder.enc_patch_size))
                self.assertEqual(len(patch_sizes), len(cfg.model.encoder.stride) + 1)
                self.assertTrue(all(isinstance(size, int) and size > 0 for size in patch_sizes))


class TestModuleDeployMetainfo(unittest.TestCase):
    """Metainfo of every exported module."""

    CONFIGS = tuple(name for name, _ in ENCODER_CONFIGS)

    def test_interpolations_resolve(self) -> None:
        """Input: every module of every config. Expected: the metainfo resolves at composition.

        A broken interpolation must fail here, not at deploy time.
        """
        for config_name in self.CONFIGS:
            cfg = compose_task(config_name)
            for module_name in cfg.deploy.onnx.modules:
                with self.subTest(config=config_name, module=module_name):
                    module_cfg = merge_module_onnx_cfg(cfg.deploy.onnx, module_name)
                    metainfo = OmegaConf.to_container(module_cfg.metainfo, resolve=True)
                    self.assertTrue(metainfo)
                    if module_name in HEAD_GRAPHS:
                        self.assertGreater(len(metainfo["class_names"]), 0)


class TestTransFusionDeployMetainfo(unittest.TestCase):
    """Metainfo and precision of the PTv3 TransFusion detection head graph."""

    CONFIGS = tuple(name for name in PTV3_CONFIGS if "segmentation3d" not in name)

    def test_has_twist_follows_use_velocity(self) -> None:
        """Input: every TransFusion config. Expected: has_twist is derived from the head."""
        for config_name in self.CONFIGS:
            with self.subTest(config=config_name):
                cfg = compose_task(config_name)
                module_cfg = merge_module_onnx_cfg(cfg.deploy.onnx, "ptv3_det3d_head")
                self.assertIsInstance(module_cfg.metainfo.has_twist, bool)
                self.assertEqual(module_cfg.metainfo.has_twist, cfg.model.bbox_head.use_velocity)

    def test_exports_fused_bf16_attention(self) -> None:
        """Input: every TransFusion config. Expected: the bf16 flag pairs with fp16."""
        for config_name in self.CONFIGS:
            with self.subTest(config=config_name):
                cfg = compose_task(config_name)
                module_cfg = merge_module_onnx_cfg(cfg.deploy.onnx, "ptv3_det3d_head")
                self.assertTrue(cfg.model.bbox_head.use_bf16_cross_attention)
                self.assertEqual(module_cfg.precision, "fp16")


class TestSparse4DDeployMetainfo(unittest.TestCase):
    """Metainfo and precision of the Sparse4D detection head graph."""

    CONFIGS = SPARSE4D_CONFIGS

    def test_exports_the_training_dtypes(self) -> None:
        """
        Input: every Sparse4D config.
        Expected: the fusion and the head compute in bf16, the graph keeps the fp32 default, so
        the export carries the dtypes of training.
        """
        for config_name in self.CONFIGS:
            with self.subTest(config=config_name):
                cfg = compose_task(config_name)
                module_cfg = merge_module_onnx_cfg(cfg.deploy.onnx, "det3d_head")
                self.assertEqual(cfg.model.det_fusion.compute_dtype, "bfloat16")
                self.assertEqual(cfg.model.bbox_head.compute_dtype, "bfloat16")
                self.assertEqual(module_cfg.precision, "fp32")

    def test_shared_track_settings_reach_every_reader(self) -> None:
        """Input: every Sparse4D config. Expected: one track_birth_score and min_observed_points.

        The head, its metainfo and the tracking suites read the root values, so a deployment
        starts tracks at the score the model was trained and scored with.
        """
        for config_name in self.CONFIGS:
            with self.subTest(config=config_name):
                cfg = compose_task(config_name)
                module_cfg = merge_module_onnx_cfg(cfg.deploy.onnx, "det3d_head")
                self.assertEqual(module_cfg.metainfo.track_birth_score, cfg.track_birth_score)
                self.assertEqual(cfg.model.bbox_head.track_birth_score, cfg.track_birth_score)
                self.assertEqual(cfg.model.bbox_head.min_observed_points, cfg.min_observed_points)
                self.assertTrue(cfg.tracking_metric_suites)
                for suite in cfg.tracking_metric_suites:
                    self.assertEqual(suite.score_threshold, cfg.track_birth_score)
                    self.assertEqual(suite.min_observed_points, cfg.min_observed_points)
