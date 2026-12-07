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

"""The TensorRT profiles and verification rules of the PTv3 and BEVFusion T4 bases."""

from __future__ import annotations

from collections.abc import Sequence
import re
import unittest

import hydra
from omegaconf import DictConfig, OmegaConf

from autoware_ml.deployment.graphs import DeploymentGraph
from autoware_ml.deployment.verification.export_verification import VerificationConfig
from autoware_ml.models.segmentation3d.ptv3_base import export_patch_sizes
from autoware_ml.utils.config.tests.config_roots import compose_task

# TODO(vividf): Add the LitePT T4 experiments once their encoder graph declares the inputs its
# export keeps (21 of these 29) and has a profile of them. The segmentation head profile then
# needs entries of its own for the level 1 serialization inputs it reads from the encoder profile.
T4_PTV3_CONFIGS = (
    "tasks/segmentation3d/ptv3/t4dataset/voxel012_b16_50e_t4dataset_122m",
    "tasks/detection3d/ptv3/t4dataset/voxel012_b8_30e_t4dataset_122m",
    "tasks/multi/ptv3/t4dataset/voxel012_b8_100e_t4dataset_122m",
)
# ptv3.param.yaml of the autoware_ptv3 node: encoder.voxels_num, the [min, opt, max] of the
# voxels, and encoder.pooled_voxels_num_max, the max of every pooled level.
NODE_VOXELS_NUM = (16000, 178000, 354000)
NODE_POOLED_VOXELS_NUM_MAX = (214000, 100000, 40000, 17000)
# The axis kinds of a pooling that count the voxels of its output level.
_POOLED_AXIS_KINDS = ("out_voxels", "out_voxels_plus_one", "padded_voxels")

BEVFUSION_T4_LIDAR_CONFIG = (
    "tasks/detection3d/bevfusion/t4dataset/bevfusion_lidar/"
    "lidar_voxel0170_second_secfpn_b16_30e_t4dataset_120m"
)


class TestPTv3TensorRTProfiles(unittest.TestCase):
    """The ``deploy.tensorrt.modules`` and ``deploy.verification.outputs`` tables of the PTv3
    T4 experiments.
    """

    experiments: list[tuple[str, DictConfig, tuple[DeploymentGraph, ...], list[int]]]

    @classmethod
    def setUpClass(cls) -> None:
        """Compose every experiment and declare its graphs once for all tests."""
        cls.experiments = []
        for config_name in T4_PTV3_CONFIGS:
            cfg = compose_task(config_name)
            data_preprocessor = hydra.utils.instantiate(cfg.data_preprocessor)
            model = hydra.utils.instantiate(cfg.model, data_preprocessor=data_preprocessor)
            cls.experiments.append(
                (config_name, cfg, tuple(model.deployment_graphs()), export_patch_sizes(model))
            )

    def test_every_graph_has_a_profile_of_exactly_its_dynamic_inputs(self) -> None:
        """Test that the profile of each graph names the graph's dynamic inputs, no others.

        Input: the composed config and the declared graphs of every PTv3 T4 experiment.
        Expected: ``deploy.tensorrt.modules.<graph>.input_shapes`` lists every input of the
            graph with a dynamic axis and nothing else.
        Check: the profile's input names against the inputs in ``onnx_dynamic_axes``.
        """
        for config_name, cfg, graphs, _ in self.experiments:
            for graph in graphs:
                with self.subTest(config=config_name, graph=graph.name):
                    dynamic_inputs = {
                        name for name in graph.input_names if graph.onnx_dynamic_axes.get(name)
                    }
                    profile = self._profile(cfg, graph)

                    self.assertEqual(set(profile), dynamic_inputs)

    def test_every_dynamic_axis_takes_the_range_of_the_node_rule(self) -> None:
        """Test that each dynamic axis takes the range the autoware_ptv3 node gives its level.

        Input: the composed config, the declared graphs and the attention windows of every
            PTv3 T4 experiment, and the node's two voxel-count parameters.
        Expected: on every dynamic axis of every input, the three shapes hold the
            ``(min, opt, max)`` the node's rule derives for the axis name.
        Check: the three values of each dynamic axis against ``_axis_range``.
        """
        for config_name, cfg, graphs, patch_sizes in self.experiments:
            for graph in graphs:
                profile = self._profile(cfg, graph)
                for name, shapes in profile.items():
                    for dim, axis in graph.onnx_dynamic_axes[name].items():
                        with self.subTest(config=config_name, graph=graph.name, input=name):
                            self.assertEqual(
                                (
                                    shapes.min_shape[dim],
                                    shapes.opt_shape[dim],
                                    shapes.max_shape[dim],
                                ),
                                self._axis_range(axis, patch_sizes),
                            )

    def test_every_static_dimension_is_the_same_in_the_three_shapes(self) -> None:
        """Test that the three shapes of an input differ on its dynamic axes only.

        Input: the composed config and the declared graphs of every PTv3 T4 experiment.
        Expected: the minimum, optimum and maximum shapes of every input have one rank and
            the same size on every axis that is not dynamic.
        Check: the three shapes with their dynamic axes masked.
        """
        for config_name, cfg, graphs, _ in self.experiments:
            for graph in graphs:
                for name, shapes in self._profile(cfg, graph).items():
                    dynamic = graph.onnx_dynamic_axes[name]
                    static = [
                        [None if dim in dynamic else size for dim, size in enumerate(shape)]
                        for shape in (shapes.min_shape, shapes.opt_shape, shapes.max_shape)
                    ]
                    with self.subTest(config=config_name, graph=graph.name, input=name):
                        self.assertEqual(static[0], static[1])
                        self.assertEqual(static[0], static[2])

    def test_every_feature_input_is_as_wide_as_its_encoder_level(self) -> None:
        """Test that a ``point_feat_<L>`` input has the channel count of encoder level ``L``.

        Input: the composed config and the declared graphs of every PTv3 T4 experiment.
        Expected: the second axis of every ``point_feat_<L>`` shape is
            ``model.encoder.enc_channels[L]``.
        Check: the optimum shape's width of each feature input.
        """
        for config_name, cfg, graphs, _ in self.experiments:
            for graph in graphs:
                for name, shapes in self._profile(cfg, graph).items():
                    feature = re.fullmatch(r"point_feat_(\d+)", name)
                    if feature is None:
                        continue
                    with self.subTest(config=config_name, graph=graph.name, input=name):
                        self.assertEqual(
                            shapes.opt_shape[1],
                            cfg.model.encoder.enc_channels[int(feature.group(1))],
                        )

    @staticmethod
    def _level_range(level: int) -> tuple[int, int, int]:
        """Return the voxel-count range of one level, as the node's ``stage_profile_counts``.

        The node also bounds a level by its grid cells, which are more than the configured
        maximum on every level of the 12 cm grid.

        Args:
            level: The level, 0 for the voxels and ``L + 1`` for the output of pooling ``L``.

        Returns:
            The ``(min, opt, max)`` voxel counts of the level.
        """
        maximum = NODE_VOXELS_NUM[2] if level == 0 else NODE_POOLED_VOXELS_NUM_MAX[level - 1]
        minimum = min(NODE_VOXELS_NUM[0] if level == 0 else 1, maximum)
        optimum = max(minimum, min(NODE_VOXELS_NUM[1] >> level, maximum))
        return minimum, optimum, maximum

    @staticmethod
    def _axis_range(axis: str, patch_sizes: Sequence[int]) -> tuple[int, int, int]:
        """Return the range of a dynamic axis from the range of the level its name refers to.

        Args:
            axis: The axis name: ``num_voxels`` and ``padded_voxels`` for level 0, and
                ``serialized_pooling_<L>_<kind>`` for pooling ``L``, whose ``in_voxels`` are
                level ``L`` and whose ``out_voxels``, ``out_voxels_plus_one`` (a CSR offset
                array) and ``padded_voxels`` are level ``L + 1``.
            patch_sizes: The attention window of every level; a padded axis rounds the count
                up to whole windows.

        Returns:
            The ``(min, opt, max)`` of the axis.
        """
        pooling = re.fullmatch(r"serialized_pooling_(\d+)_(\w+)", axis)
        kind = pooling.group(2) if pooling else axis
        if pooling is None and kind in ("num_voxels", "padded_voxels"):
            level = 0
        elif pooling is not None and kind == "in_voxels":
            level = int(pooling.group(1))
        elif pooling is not None and kind in _POOLED_AXIS_KINDS:
            level = int(pooling.group(1)) + 1
        else:
            raise ValueError(f"No range is known for the dynamic axis {axis!r}.")
        counts = TestPTv3TensorRTProfiles._level_range(level)
        if kind == "padded_voxels":
            window = patch_sizes[level]
            return tuple(-(-count // window) * window for count in counts)
        if kind == "out_voxels_plus_one":
            return tuple(count + 1 for count in counts)
        return counts

    def test_every_output_rule_names_a_declared_graph_output(self) -> None:
        """Test that the verification rules parse and name outputs the graphs declare.

        Input: the composed config and the declared graphs of every PTv3 T4 experiment.
        Expected: ``deploy.verification`` parses, and each of its rules names a declared
            graph and one of that graph's outputs.
        Check: the rule's graph and output names against the declared ones.
        """
        for config_name, cfg, graphs, _ in self.experiments:
            outputs = {graph.name: set(graph.output_names) for graph in graphs}
            rules = VerificationConfig.from_deploy_cfg(cfg.deploy).outputs
            for graph_name, graph_rules in rules.items():
                with self.subTest(config=config_name, graph=graph_name):
                    self.assertIn(graph_name, outputs)
                    self.assertLessEqual(set(graph_rules), outputs[graph_name])

    def _profile(self, cfg: DictConfig, graph: DeploymentGraph) -> DictConfig:
        """Return the TensorRT profile of a graph, failing the test when the config has none.

        Args:
            cfg: The composed experiment config.
            graph: A graph the experiment's model declares.

        Returns:
            ``deploy.tensorrt.modules.<graph>.input_shapes``.
        """
        modules = cfg.deploy.tensorrt.get("modules") or {}
        self.assertIn(graph.name, modules, f"{graph.name} has no TensorRT profile")
        return modules[graph.name].input_shapes


class TestBEVFusionLidarTensorRTProfile(unittest.TestCase):
    """The ``bevfusion_lidar`` profile and verification rules of the T4 lidar base on the
    0.17 m grid.
    """

    cfg: DictConfig
    graphs: tuple[DeploymentGraph, ...]

    @classmethod
    def setUpClass(cls) -> None:
        """Compose the T4 lidar experiment and declare its graphs once for all tests."""
        cls.cfg = compose_task(BEVFUSION_T4_LIDAR_CONFIG)
        data_preprocessor = hydra.utils.instantiate(cls.cfg.data_preprocessor)
        model = hydra.utils.instantiate(cls.cfg.model, data_preprocessor=data_preprocessor)
        cls.graphs = tuple(model.deployment_graphs())

    def test_every_graph_has_a_profile_of_exactly_its_dynamic_inputs(self) -> None:
        """Test that the profile of each graph names the graph's dynamic inputs, no others.

        Input: the composed config and the declared graphs of the T4 lidar experiment.
        Expected: ``deploy.tensorrt.modules`` holds one profile per graph, listing every
            input of the graph with a dynamic axis and nothing else.
        Check: the module names against the graph names, and each profile's input names
            against the inputs in ``onnx_dynamic_axes``.
        """
        modules = self.cfg.deploy.tensorrt.modules

        self.assertEqual(set(modules), {graph.name for graph in self.graphs})
        for graph in self.graphs:
            with self.subTest(graph=graph.name):
                self.assertEqual(
                    set(modules[graph.name].input_shapes),
                    {name for name in graph.input_names if graph.onnx_dynamic_axes.get(name)},
                )

    def test_every_dynamic_axis_spans_one_voxel_to_the_evaluation_budget(self) -> None:
        """Test that the inputs share one range on their dynamic axes, up to the voxel budget.

        Input: the resolved profile, the declared graphs and the ``eval_max_voxels`` of the
            T4 lidar experiment.
        Expected: every dynamic axis of every input has min 1, half the budget as opt and the
            budget as max; the three shapes of an input are the same on its other axes.
        Check: the three values of each dynamic axis, and the three shapes with their
            dynamic axes masked.
        """
        budget = self.cfg.eval_max_voxels
        for graph in self.graphs:
            profile = self.cfg.deploy.tensorrt.modules[graph.name].input_shapes
            for name, shapes in OmegaConf.to_container(profile, resolve=True).items():
                dynamic = graph.onnx_dynamic_axes[name]
                triple = (shapes["min_shape"], shapes["opt_shape"], shapes["max_shape"])
                with self.subTest(graph=graph.name, input=name):
                    for dim in dynamic:
                        self.assertEqual(
                            tuple(shape[dim] for shape in triple), (1, budget // 2, budget)
                        )
                    static = [
                        [None if dim in dynamic else size for dim, size in enumerate(shape)]
                        for shape in triple
                    ]
                    self.assertEqual(static[0], static[1])
                    self.assertEqual(static[0], static[2])

    def test_the_verification_names_the_outputs_of_the_graph(self) -> None:
        """Test that the verification section parses and names outputs ``bevfusion_lidar`` has.

        Input: ``deploy.verification`` of the T4 lidar base merged over the T4 range base.
        Expected: a pairing and output rules for ``bevfusion_lidar`` only; the pairing takes
            ``bbox_pred``, ``score`` and ``label_pred``, and the rules name some of them.
        Check: the graph names, the paired outputs and the names of the rules.
        """
        section = OmegaConf.to_container(self.cfg.deploy.verification, resolve=True)
        cfg = VerificationConfig.model_validate(section)
        outputs = {"bbox_pred", "score", "label_pred"}
        self.assertEqual(list(cfg.proposals), ["bevfusion_lidar"])
        self.assertEqual(set(cfg.proposals["bevfusion_lidar"].paired_outputs), outputs)
        self.assertEqual(list(cfg.outputs), ["bevfusion_lidar"])
        self.assertLessEqual(set(cfg.outputs["bevfusion_lidar"]), outputs)


if __name__ == "__main__":
    unittest.main()
