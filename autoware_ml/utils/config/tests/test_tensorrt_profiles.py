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

"""Tests of the TensorRT profiles and verification rules the bundled T4 configs declare."""

from __future__ import annotations

import unittest

import hydra
from omegaconf import DictConfig, OmegaConf

from autoware_ml.deployment.graphs import DeploymentGraph
from autoware_ml.deployment.verification.export_verification import VerificationConfig
from autoware_ml.utils.config.tests.config_roots import compose_task

T4_PTV3_CONFIGS = (
    "tasks/segmentation3d/ptv3/t4dataset/voxel012_b16_50e_t4dataset_122m",
    "tasks/detection3d/ptv3/t4dataset/voxel012_b8_30e_t4dataset_122m",
    "tasks/multi/ptv3/t4dataset/voxel012_b8_100e_t4dataset_122m",
    "tasks/segmentation3d/litept/t4dataset/voxel012_b16_50e_t4dataset_122m",
    "tasks/multi/litept/t4dataset/voxel012_b8_100e_t4dataset_122m",
)
BEVFUSION_T4_LIDAR_CONFIG = (
    "tasks/detection3d/bevfusion/t4dataset/bevfusion_lidar/"
    "lidar_voxel0170_second_secfpn_b16_30e_t4dataset_120m"
)


class TestPTv3TensorRTProfiles(unittest.TestCase):
    """The ``deploy.tensorrt.axis_ranges`` and ``deploy.verification.outputs`` of the PTv3 and
    LitePT T4 experiments.
    """

    experiments: list[tuple[str, DictConfig, tuple[DeploymentGraph, ...]]]

    @classmethod
    def setUpClass(cls) -> None:
        """Compose every experiment and declare its graphs once for all tests."""
        cls.experiments = []
        for config_name in T4_PTV3_CONFIGS:
            cfg = compose_task(config_name)
            data_preprocessor = hydra.utils.instantiate(cfg.data_preprocessor)
            model = hydra.utils.instantiate(cfg.model, data_preprocessor=data_preprocessor)
            cls.experiments.append((config_name, cfg, tuple(model.deployment_graphs())))

    def test_every_dynamic_axis_of_every_graph_has_a_range(self) -> None:
        """Test that the configured ranges cover every dynamic axis the graphs declare.

        Input: the composed config and the declared graphs of every PTv3 and LitePT T4
            experiment.
        Expected: ``deploy.tensorrt.axis_ranges`` gives a ``(min, opt, max)`` to the name of
            every dynamic axis of every graph input.
        Check: the axis names in ``onnx_dynamic_axes`` against the instantiated ranges.
        """
        for config_name, cfg, graphs in self.experiments:
            ranges = hydra.utils.instantiate(cfg.deploy.tensorrt.axis_ranges)
            for graph in graphs:
                with self.subTest(config=config_name, graph=graph.name):
                    declared = {
                        axis
                        for name in graph.input_names
                        for axis in graph.onnx_dynamic_axes.get(name, {}).values()
                    }

                    self.assertEqual(declared - set(ranges), set())

    def test_the_voxel_counts_shrink_from_level_to_level(self) -> None:
        """Test that the voxel counts are one consistent table of the encoder's levels.

        Input: the ``voxel_counts`` and the attention windows of every experiment.
        Expected: one count per level in each row; ``min <= opt <= max`` on every level; no
            level holds more voxels than the one above, nor fewer than an eighth of its
            minimum.
        Check: the three rows, level by level.
        """
        for config_name, cfg, _ in self.experiments:
            counts = cfg.deploy.tensorrt.axis_ranges.voxel_counts
            levels = len(cfg.model.encoder.enc_patch_size)
            with self.subTest(config=config_name):
                self.assertEqual([len(counts[row]) for row in ("min", "opt", "max")], [levels] * 3)
                for level in range(levels):
                    self.assertLessEqual(counts.min[level], counts.opt[level])
                    self.assertLessEqual(counts.opt[level], counts.max[level])
                for level in range(1, levels):
                    self.assertLessEqual(counts.opt[level], counts.opt[level - 1])
                    self.assertLessEqual(counts.max[level], counts.max[level - 1])
                    self.assertGreaterEqual(counts.min[level] * 8, counts.min[level - 1])

    def test_every_output_rule_names_a_declared_graph_output(self) -> None:
        """Test that the verification rules parse and name outputs the graphs declare.

        Input: the composed config and the declared graphs of every PTv3 and LitePT T4
            experiment.
        Expected: ``deploy.verification`` parses, and each of its rules names a declared
            graph and one of that graph's outputs.
        Check: the rule's graph and output names against the declared ones.
        """
        for config_name, cfg, graphs in self.experiments:
            outputs = {graph.name: set(graph.output_names) for graph in graphs}
            rules = VerificationConfig.from_deploy_cfg(cfg.deploy).outputs
            for graph_name, graph_rules in rules.items():
                with self.subTest(config=config_name, graph=graph_name):
                    self.assertIn(graph_name, outputs)
                    self.assertLessEqual(set(graph_rules), outputs[graph_name])


class TestBEVFusionLidarTensorRTProfile(unittest.TestCase):
    """The ``bevfusion_lidar`` profile and verification rules of the T4 lidar base on the
    0.17 m grid.
    """

    def test_every_dynamic_axis_spans_one_voxel_to_the_evaluation_budget(self) -> None:
        """Test that every dynamic axis of the graph has a range, up to the voxel budget.

        Input: the composed config and the declared graphs of the T4 lidar experiment.
        Expected: each graph's ``axis_ranges`` names exactly the dynamic axes of its inputs,
            from 1 with half of ``eval_max_voxels`` as the optimum to ``eval_max_voxels``.
        Check: the axis names against ``onnx_dynamic_axes`` and the resolved ranges.
        """
        cfg = compose_task(BEVFUSION_T4_LIDAR_CONFIG)
        data_preprocessor = hydra.utils.instantiate(cfg.data_preprocessor)
        model = hydra.utils.instantiate(cfg.model, data_preprocessor=data_preprocessor)
        budget = cfg.eval_max_voxels

        for graph in model.deployment_graphs():
            with self.subTest(graph=graph.name):
                declared = {
                    axis
                    for name in graph.input_names
                    for axis in graph.onnx_dynamic_axes.get(name, {}).values()
                }
                ranges = OmegaConf.to_container(
                    cfg.deploy.tensorrt.modules[graph.name].axis_ranges, resolve=True
                )

                self.assertEqual(ranges, dict.fromkeys(declared, [1, budget // 2, budget]))

    def test_the_verification_names_the_outputs_of_the_graph(self) -> None:
        """Test that the verification section parses and names outputs ``bevfusion_lidar`` has.

        Input: ``deploy.verification`` of the composed T4 lidar experiment.
        Expected: a pairing and output rules for ``bevfusion_lidar`` only; the pairing takes
            ``bbox_pred``, ``score`` and ``label_pred``, and the rules name some of them.
        Check: the graph names, the paired outputs and the names of the rules.
        """
        composed = compose_task(BEVFUSION_T4_LIDAR_CONFIG)
        section = OmegaConf.to_container(composed.deploy.verification, resolve=True)
        cfg = VerificationConfig.model_validate(section)
        outputs = {"bbox_pred", "score", "label_pred"}
        self.assertEqual(list(cfg.proposals), ["bevfusion_lidar"])
        self.assertEqual(set(cfg.proposals["bevfusion_lidar"].paired_outputs), outputs)
        self.assertEqual(list(cfg.outputs), ["bevfusion_lidar"])
        self.assertLessEqual(set(cfg.outputs["bevfusion_lidar"]), outputs)


if __name__ == "__main__":
    unittest.main()
