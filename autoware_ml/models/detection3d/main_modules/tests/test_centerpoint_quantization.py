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

"""Tests for quantizing CenterPoint."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import onnx
import torch
from jaxtyping import Float32
from modelopt.torch.quantization.nn import TensorQuantizer

from autoware_ml.models.detection3d.backbones.second import SECONDBackbone
from autoware_ml.models.detection3d.encoders.pillars.pillar_feature_net import PillarFeatureNet
from autoware_ml.models.detection3d.encoders.pillars.point_pillar_scatter import PointPillarsScatter
from autoware_ml.models.detection3d.heads.centerhead import CenterHead
from autoware_ml.models.detection3d.main_modules.centerpoint import CenterPointDetection3DModel
from autoware_ml.models.detection3d.necks.second_fpn import SECONDFPN
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.quantization.config import QuantizationConfig
from autoware_ml.quantization.core.calibration import Calibrator
from autoware_ml.quantization.core.quantizer_state import (
    disable_quantizers_in,
    validate_quantizer_amax,
)
from autoware_ml.quantization.plan import PreparedTree, prepare_quantized_tree

_BevFeatures = Float32[torch.Tensor, "batch_size 32 16 16"]


class TestCenterPointQuantization(unittest.TestCase):
    """CenterPoint's rules build a reproducible quantized tree that exports with Q/DQ."""

    def setUp(self) -> None:
        """Build a PTQ config that skips the pillar feature net."""
        self.config = QuantizationConfig.from_dict(
            {
                "enabled": True,
                "calibration": "max",
                "skip_quantize": ["pts_voxel_encoder"],
                "ptq": {"calibrate_samples": 4},
            }
        )

    def build_model(self) -> CenterPointDetection3DModel:
        """Build a small CenterPoint on a 16x16 pillar grid, with seeded weights.

        Returns:
            The model on the CPU, in eval mode.
        """
        torch.manual_seed(0)
        point_cloud_range = [0.0, 0.0, -2.0, 8.0, 8.0, 2.0]
        voxel_size = [0.5, 0.5, 4.0]
        return CenterPointDetection3DModel(
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
            pts_voxel_encoder=PillarFeatureNet(
                in_channels=5,
                feat_channels=[32, 32],
                voxel_size=voxel_size,
                point_cloud_range=point_cloud_range,
            ),
            pts_middle_encoder=PointPillarsScatter(in_channels=32, output_shape=[16, 16]),
            pts_backbone=SECONDBackbone(
                in_channels=32,
                out_channels=[64, 128, 256],
                layer_nums=[1, 1, 1],
                layer_strides=[2, 2, 2],
            ),
            pts_neck=SECONDFPN(
                in_channels=[64, 128, 256],
                out_channels=[128, 128, 128],
                upsample_strides=[1, 2, 4],
            ),
            bbox_head=CenterHead(
                in_channels=384,
                class_names=["car", "pedestrian", "cyclist"],
                shared_channels=64,
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size,
                out_size_factor=2,
                min_radius=1,
                score_threshold=0.1,
                post_max_size=10,
                nms_min_radius=1.0,
                use_velocity=True,
            ),
            log_dict_configs=LogDictConfigs(prog_bar=False),
        ).eval()

    def prepared(self) -> tuple[CenterPointDetection3DModel, PreparedTree]:
        """Build a model and prepare its quantized tree.

        Returns:
            The prepared model and what the preparation did.
        """
        model = self.build_model()
        return model, prepare_quantized_tree(model, self.config)

    @staticmethod
    def run_dense_layers(model: CenterPointDetection3DModel, features: _BevFeatures) -> None:
        """Run the backbone, the neck and the head on BEV features.

        Args:
            model: The model being calibrated.
            features: The scattered BEV features.
        """
        model.bbox_head(model.pts_neck(model.pts_backbone(features)))

    def test_rules_name_the_four_submodules(self) -> None:
        """Test that the model declares its backbone, neck, head and pillar feature net.

        Input: the model's quantization rules.
        Expected: the four submodules, each of which the model has.
        Check: the declared names and that each resolves to a submodule.
        """
        model = self.build_model()
        rules = model.build_quantization_rules()
        self.assertEqual(
            set(rules.quantize_submodules),
            {"pts_backbone", "pts_neck", "bbox_head", "pts_voxel_encoder"},
        )
        for name in rules.quantize_submodules:
            model.get_submodule(name)

    def test_two_builds_give_the_same_tree_and_record(self) -> None:
        """Test that preparing two fresh models gives interchangeable trees.

        Input: two models prepared with the same config.
        Expected: the same placement record, and the ``state_dict`` of one loads strictly
            into the other.
        Check: equality of the decisions and the strict load.
        """
        first, first_prepared = self.prepared()
        second, second_prepared = self.prepared()
        self.assertEqual(
            first_prepared.placement_record.decisions, second_prepared.placement_record.decisions
        )
        self.assertGreater(len(first_prepared.placement_record), 0)
        incompatible = second.load_state_dict(first.state_dict(), strict=True)
        self.assertFalse(incompatible.missing_keys)
        self.assertFalse(incompatible.unexpected_keys)

    def test_prepare_folds_bn_and_quantizes_only_the_declared_layers(self) -> None:
        """Test that BN is folded and quantizers appear outside the skipped subtree only.

        Input: a prepared model with the pillar feature net skipped.
        Expected: no BN statistics left in the backbone, whose convolutions gain a bias; the
            backbone, the neck and the head carry quantizers, the pillar feature net none.
        Check: the ``state_dict`` keys before and after, and the quantizer names.
        """
        before = set(self.build_model().state_dict())
        model, _ = self.prepared()
        after = set(model.state_dict())
        self.assertTrue(any("running_mean" in key for key in before))
        self.assertFalse(
            any(key.startswith("pts_backbone") and "running_mean" in key for key in after)
        )
        self.assertTrue(
            any(key.startswith("pts_backbone") and key.endswith("conv.bias") for key in after)
        )
        quantizers = [n for n, m in model.named_modules() if isinstance(m, TensorQuantizer)]
        self.assertFalse(any(n.startswith("pts_voxel_encoder") for n in quantizers))
        for submodule in ("pts_backbone", "pts_neck", "bbox_head"):
            self.assertTrue(any(n.startswith(submodule) for n in quantizers), submodule)

    def test_the_calibrated_head_graph_exports_with_qdq(self) -> None:
        """Test that the deployment graph of a calibrated model carries the quantizers.

        Input: a prepared model, max-calibrated on random BEV features, whose
            backbone-neck-head graph is exported with the TorchScript exporter.
        Expected: an ONNX graph with as many ``QuantizeLinear`` as ``DequantizeLinear`` nodes,
            at least one of each.
        Check: the node counts of the exported graph.
        """
        model, prepared = self.prepared()
        features = torch.randn(2, 32, 16, 16)
        Calibrator(model).calibrate(
            [features],
            num_batches=1,
            calibration=self.config.calibration,
            forward_fn=self.run_dense_layers,
        )
        disable_quantizers_in(model, prepared.skip_names)
        validate_quantizer_amax(model)
        head_graph = model.deployment_graphs()[1]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "head.onnx"
        torch.onnx.export(
            head_graph.module,
            features,
            str(path),
            input_names=list(head_graph.input_names),
            output_names=list(head_graph.output_names),
            opset_version=17,
            dynamo=False,
        )
        ops = [node.op_type for node in onnx.load(str(path)).graph.node]
        self.assertGreater(ops.count("QuantizeLinear"), 0)
        self.assertEqual(ops.count("QuantizeLinear"), ops.count("DequantizeLinear"))
