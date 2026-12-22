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

"""Unit tests for CenterPoint detection model."""

import unittest

from jaxtyping import Float32
import torch

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.batch.detection3d import (
    Detection3DGTBatch,
)
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.deployment.tests.deployment_assertions import (
    assert_deployment_reproduces_forward,
    assert_specs_export_onnx_with_the_declared_io,
)
from autoware_ml.models.detection3d.main_modules.centerpoint import (
    CenterPointBackboneNeckHeadExportModule,
    CenterPointDetection3DModel,
    CenterPointVoxelEncoderExportModule,
)
from autoware_ml.models.detection3d.backbones.second import SECONDBackbone
from autoware_ml.models.detection3d.encoders.pillars.pillar_feature_net import PillarFeatureNet
from autoware_ml.models.detection3d.encoders.pillars.point_pillar_scatter import PointPillarsScatter
from autoware_ml.models.detection3d.heads.centerhead import CenterHead
from autoware_ml.models.detection3d.necks.second_fpn import SECONDFPN
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.preprocessing.detection3d.point_pillar_preprocessor import PointPillarPreprocessor
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.ops.voxelization.voxelization import VoxelsData


class TestCenterPointDetection3DModel(unittest.TestCase):
    """Unit tests for the CenterPointDetection3DModel class."""

    def setUp(self) -> None:
        """Set up the common inputs for the tests."""
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.batch_size = 2
        self.class_names = ["car", "pedestrian", "cyclist"]
        self.num_classes = len(self.class_names)
        torch.manual_seed(0)
        self.data_preprocessor = DataPreprocessor(
            preprocessor_modules=[
                PointPillarPreprocessor(
                    voxel_size=[0.5, 0.5, 4.0],
                    point_cloud_range=[0.0, 0.0, -2.0, 8.0, 8.0, 2.0],
                    max_num_points=16,
                    max_voxels=16,
                    eval_max_voxels=16,
                )
            ]
        )
        self.pillar_feature_net = PillarFeatureNet(
            in_channels=5,
            feat_channels=[32, 32],
            voxel_size=[0.5, 0.5, 4.0],
            point_cloud_range=[0.0, 0.0, -2.0, 8.0, 8.0, 2.0],
        )
        self.middle_encoder = PointPillarsScatter(in_channels=32, output_shape=[16, 16])
        self.backbone = SECONDBackbone(
            in_channels=32,
            out_channels=[64, 128, 256],
            layer_nums=[1, 1, 1],
            layer_strides=[2, 2, 2],
        )
        self.neck = SECONDFPN(
            in_channels=[64, 128, 256],
            out_channels=[128, 128, 128],
            upsample_strides=[1, 2, 4],
        )
        self.bbox_head = self._build_bbox_head(use_velocity=True)
        self.log_dict_configs = LogDictConfigs(
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        self.centerpoint = self._build_centerpoint(self.bbox_head)

    def _build_bbox_head(self, use_velocity: bool) -> CenterHead:
        """Build the CenterPoint dense head on the 8x8 neck grid, with or without velocity."""
        return CenterHead(
            in_channels=384,
            class_names=self.class_names,
            shared_channels=64,
            point_cloud_range=[0.0, 0.0, -2.0, 8.0, 8.0, 2.0],
            voxel_size=[0.5, 0.5, 4.0],
            out_size_factor=2,
            min_radius=1,
            score_threshold=0.1,
            post_max_size=10,
            nms_min_radius=1.0,
            use_velocity=use_velocity,
        )

    def _build_centerpoint(self, bbox_head: CenterHead) -> CenterPointDetection3DModel:
        """Build the detector around the shared encoders, backbone and neck with the given head."""
        return CenterPointDetection3DModel(
            data_preprocessor=self.data_preprocessor,
            pts_voxel_encoder=self.pillar_feature_net,
            pts_middle_encoder=self.middle_encoder,
            pts_backbone=self.backbone,
            pts_neck=self.neck,
            bbox_head=bbox_head,
            log_dict_configs=self.log_dict_configs,
        ).to(self.device)

    def test_centerpoint_weights_mean_std(self) -> None:
        """
        Test that the CenterPointDetection3DModel weights are initialized
        with means of 0.0 and std < 0.1.
        """
        weights = []
        biases = []
        for name, param in self.centerpoint.named_parameters():
            if "weight" in name:
                weights.append(param.data)
            if "bias" in name:
                biases.append(param.data)

        weights = torch.cat([w.flatten() for w in weights])
        biases = torch.cat([b.flatten() for b in biases])
        weight_mean = weights.mean().item()
        weight_std = weights.std().item()
        bias_mean = biases.mean().item()
        bias_std = biases.std().item()

        expected_weight_mean = 0.0
        # Biases should be almost similar since the bias for the heatmap head is initialized
        # to a negative value and the rest are initialized to zero.
        expected_bias_mean = -0.008480
        expected_bias_std = 0.08971667289733887
        self.assertAlmostEqual(weight_mean, expected_weight_mean, places=2)
        self.assertLess(weight_std, 0.1)
        self.assertAlmostEqual(bias_mean, expected_bias_mean, places=2)
        self.assertAlmostEqual(bias_std, expected_bias_std, places=2)

    def _build_multi_task_batch_inputs(self) -> ModelBatchInputs:
        """
        Build a ModelBatchInputs batch with voxelized lidar inputs and detection ground truth
        that the CenterPointDetection3DModel can be run end to end on.
        """
        num_pillars = 12
        voxels_data = VoxelsData(
            voxels=torch.randn((num_pillars, 5, 5), dtype=torch.float32, device=self.device),
            # (x, y, z) voxel coordinates inside the 16x16 scatter canvas
            coords=torch.randint(0, 8, (num_pillars, 3), dtype=torch.int32, device=self.device),
            num_points=torch.randint(1, 5, (num_pillars,), dtype=torch.int32, device=self.device),
            batch_indices=torch.tensor(
                [0] * (num_pillars // 2) + [1] * (num_pillars // 2),
                dtype=torch.int32,
                device=self.device,
            ),
            point_voxel_indices=torch.zeros((0,), dtype=torch.int64),
            num_dropped_voxels=torch.zeros((), dtype=torch.int64),
        )
        # (batch_size, max_num_bboxes, num_Box3DFieldIndex)
        gt_bboxes_3d = torch.tensor(
            [
                [[2.0, 3.0, 0.2, 4.0, 1.6, 1.5, 0.25, 0.5, -0.1, -0.2]],
                [[5.0, 6.0, 0.1, 2.0, 1.0, 1.2, -0.5, 0.2, 0.3, 0.0]],
            ],
            dtype=torch.float32,
            device=self.device,
        )
        detection3d_gt_batch = Detection3DGTBatch(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=torch.tensor([[0], [1]], dtype=torch.int32, device=self.device),
            gt_valid_bboxes=torch.tensor([1, 1], dtype=torch.int32, device=self.device),
            gt_bboxes_num_points=torch.tensor(
                [[100], [200]], dtype=torch.int32, device=self.device
            ),
            gt_bboxes_instance_ids=torch.tensor([[0], [1]], dtype=torch.int64, device=self.device),
        )
        return ModelBatchInputs(
            multi_task_gt_batch=ModelGTBatch(
                point_cloud_gt_batch=None,
                detection3d_gt_batch=detection3d_gt_batch,
                image_gt_batch=None,
                padding_mask=torch.zeros(2, dtype=torch.bool, device=self.device),
                segmentation3d_gt_batch=None,
            ),
            voxels_data=voxels_data,
            image_data=None,
            range_view_data=None,
        )

    @staticmethod
    def _head_tensors(
        outputs: ModelOutputs,
    ) -> dict[str, Float32[torch.Tensor, "batch_size channels height width"]]:
        """Return forward()'s head maps under the names the deployed graph gives them.

        Args:
            outputs: The outputs of ``forward()``.

        Returns:
            The head maps by output name, ``vel`` only when the head has a velocity branch.
        """
        head_outputs = outputs.detection3d().center_head()
        return {
            name: getattr(head_outputs, name)
            for name in ["heatmap", "reg", "height", "dim", "rot", "vel"]
            if getattr(head_outputs, name) is not None
        }

    def test_centerpoint_forward_compute_metrics_and_decode_run(self) -> None:
        """
        Test that the model runs end to end over voxelized inputs, producing head outputs of the
        expected shape, a differentiable loss, and one decoded prediction entry per sample.
        """
        multi_task_batch_inputs = self._build_multi_task_batch_inputs()

        multi_task_outputs = self.centerpoint(multi_task_batch_inputs)
        metrics = self.centerpoint.compute_metrics(multi_task_batch_inputs, multi_task_outputs)
        multi_task_predictions = self.centerpoint.decode_outputs(
            multi_task_batch_inputs, multi_task_outputs
        )

        self.assertIsNotNone(multi_task_outputs.detection3d_head_outputs)
        assert multi_task_outputs.detection3d_head_outputs is not None
        center_head_outputs = multi_task_outputs.detection3d_head_outputs.center_head_outputs
        assert center_head_outputs is not None
        # The 16x16 canvas is downsampled by the backbone and fused back to 8x8 by the neck
        self.assertEqual(
            center_head_outputs.heatmap.shape,
            (self.batch_size, self.num_classes, 8, 8),
        )

        self.assertIn("loss", metrics)
        self.assertIn("loss_heatmap", metrics)
        self.assertIn("loss_bbox", metrics)
        self.assertTrue(torch.isfinite(metrics["loss"]).all())

        predictions = multi_task_predictions.detection3d_predictions
        assert predictions is not None
        self.assertEqual(len(predictions), self.batch_size)
        for sample_predictions in predictions:
            # use_velocity=True on the shared head, so decoded boxes carry 9 parameters
            self.assertEqual(sample_predictions.bboxes_3d.shape[1], 9)
            self.assertEqual(
                sample_predictions.scores_3d.shape[0], sample_predictions.bboxes_3d.shape[0]
            )
            self.assertEqual(
                sample_predictions.labels_3d.shape[0], sample_predictions.bboxes_3d.shape[0]
            )

    def test_build_export_specs_splits_pillar_encoder_and_backbone_neck_head(self) -> None:
        """
        Test that deployment export follows the CenterPoint split: decorated pillar features feed
        the PFN module and dense BEV features feed the backbone/neck/head module, with the runtime
        input and output names and the velocity branch appended last.
        """
        self.centerpoint.eval()
        multi_task_batch_inputs = self._build_multi_task_batch_inputs()
        voxels_data = multi_task_batch_inputs.voxels_data
        assert voxels_data is not None
        num_pillars, max_num_points = voxels_data.voxels.shape[:2]
        # [x, y, z, i, t, cluster-offset xyz, voxel-center-offset xyz]
        num_decorated_channels = 11

        specs = self.centerpoint.build_export_specs(multi_task_batch_inputs)

        self.assertEqual(
            list(specs), ["pts_voxel_encoder_centerpoint", "pts_backbone_neck_head_centerpoint"]
        )

        voxel_spec = specs["pts_voxel_encoder_centerpoint"]
        self.assertIsInstance(voxel_spec.module, CenterPointVoxelEncoderExportModule)
        self.assertEqual(voxel_spec.input_names, ["input_features"])
        self.assertEqual(voxel_spec.output_names, ["pillar_features"])
        self.assertEqual(
            voxel_spec.dynamic_axes,
            {
                "input_features": {0: "num_voxels", 1: "num_max_points"},
                "pillar_features": {0: "num_voxels"},
            },
        )
        (input_features,) = voxel_spec.args
        self.assertEqual(
            input_features.shape, (num_pillars, max_num_points, num_decorated_channels)
        )
        with torch.no_grad():
            pillar_features = voxel_spec.module(*voxel_spec.args)
        # The singleton point dimension is kept for the runtime pillar-feature ABI.
        self.assertEqual(pillar_features.shape, (num_pillars, 1, 32))

        head_spec = specs["pts_backbone_neck_head_centerpoint"]
        self.assertIsInstance(head_spec.module, CenterPointBackboneNeckHeadExportModule)
        self.assertEqual(head_spec.input_names, ["spatial_features"])
        self.assertEqual(head_spec.output_names, ["heatmap", "reg", "height", "dim", "rot", "vel"])
        expected_axes = {"spatial_features": {0: "batch_size", 2: "H", 3: "W"}}
        expected_axes.update(
            {
                name: {0: "batch_size", 2: "out_height", 3: "out_width"}
                for name in ["heatmap", "reg", "height", "dim", "rot", "vel"]
            }
        )
        self.assertEqual(head_spec.dynamic_axes, expected_axes)
        (spatial_features,) = head_spec.args
        self.assertEqual(spatial_features.shape, (self.batch_size, 32, 16, 16))
        with torch.no_grad():
            outputs = head_spec.module(*head_spec.args)
        self.assertEqual([output.shape[1] for output in outputs], [self.num_classes, 2, 1, 3, 2, 2])
        for output in outputs:
            self.assertEqual(output.shape[0], self.batch_size)
            self.assertEqual(output.shape[2:], (8, 8))

    def test_build_export_specs_follow_head_velocity_configuration(self) -> None:
        """Test that a head built without velocity exports no ``vel`` output."""
        centerpoint = self._build_centerpoint(self._build_bbox_head(use_velocity=False)).eval()

        specs = centerpoint.build_export_specs(self._build_multi_task_batch_inputs())

        head_spec = specs["pts_backbone_neck_head_centerpoint"]
        self.assertEqual(head_spec.output_names, ["heatmap", "reg", "height", "dim", "rot"])
        with torch.no_grad():
            outputs = head_spec.module(*head_spec.args)
        self.assertEqual([output.shape[1] for output in outputs], [self.num_classes, 2, 1, 3, 2])

    def test_build_export_specs_requires_voxels_data(self) -> None:
        """Test that export spec construction rejects a batch without voxel data."""
        self.centerpoint.eval()
        multi_task_batch_inputs = self._build_multi_task_batch_inputs()
        multi_task_batch_inputs = ModelBatchInputs(
            multi_task_gt_batch=multi_task_batch_inputs.multi_task_gt_batch,
            voxels_data=None,
            image_data=None,
            range_view_data=None,
        )

        with self.assertRaisesRegex(ValueError, "voxels_data"):
            self.centerpoint.build_export_specs(multi_task_batch_inputs)

    def test_build_export_specs_requires_eval_mode(self) -> None:
        """Test that export spec construction rejects a model in training mode."""
        self.centerpoint.train()

        with self.assertRaisesRegex(RuntimeError, "eval mode"):
            self.centerpoint.build_export_specs(self._build_multi_task_batch_inputs())

    def test_exported_graphs_keep_the_runtime_names_and_the_model_in_eval_mode(self) -> None:
        """Test that the exported graphs carry the runtime names and leave the model in eval mode.

        Input: the default model in eval mode and one batch.
        Expected: the graphs take the runtime's ``input_features`` and ``spatial_features``, each
            ONNX carries its graph's input and output names and dynamic axes, and no submodule
            trains after the export.
        Check: the graphs' input names, assert_specs_export_onnx_with_the_declared_io(), and
            the training flag of every submodule.
        """
        self.centerpoint.eval()
        self.assertEqual(
            [graph.input_names for graph in self.centerpoint.deployment_graphs()],
            [("input_features",), ("spatial_features",)],
        )
        assert_specs_export_onnx_with_the_declared_io(
            self.centerpoint, self._build_multi_task_batch_inputs()
        )
        self.assertEqual(
            [name for name, module in self.centerpoint.named_modules() if module.training], []
        )

    def test_deployment_reproduces_forward_and_names_the_deployed_modules(self) -> None:
        """Test that the deployment reproduces forward() and carries the deployed names.

        Input: the default model and a batch with voxels and ground truth.
        Expected: two graphs named after the runtime modules; the deployed head maps equal
            forward()'s up to CUDA kernel-selection noise.
        Check: the graph names, assert_deployment_reproduces_forward(), the output names in
            order.
        """
        self.centerpoint.eval()
        multi_task_batch_inputs = self._build_multi_task_batch_inputs()
        self.assertEqual(
            [graph.name for graph in self.centerpoint.deployment_graphs()],
            ["pts_voxel_encoder_centerpoint", "pts_backbone_neck_head_centerpoint"],
        )
        names = ["heatmap", "reg", "height", "dim", "rot", "vel"]

        # Two forward() calls differ by up to 1.3e-4 on a shared GPU.
        check = assert_deployment_reproduces_forward(
            self.centerpoint,
            multi_task_batch_inputs,
            self.device,
            self._head_tensors,
            rtol=1e-3,
            atol=1e-3,
        )
        self.assertEqual(list(check.deployment_outputs), names)

    def test_deployment_reproduces_forward_without_the_velocity_branch(self) -> None:
        """Test that a head without velocity reproduces forward() with five model outputs.

        Input: a model whose head has no velocity branch.
        Expected: the deployment matches forward() and emits heatmap, reg, height, dim, rot.
        Check: assert_deployment_reproduces_forward() and the output names in order.
        """
        centerpoint = self._build_centerpoint(self._build_bbox_head(use_velocity=False)).eval()
        check = assert_deployment_reproduces_forward(
            centerpoint,
            self._build_multi_task_batch_inputs(),
            self.device,
            self._head_tensors,
            rtol=1e-3,
            atol=1e-3,
        )
        self.assertEqual(list(check.deployment_outputs), ["heatmap", "reg", "height", "dim", "rot"])

    def test_deployed_predictions_equal_the_predictions_of_forward(self) -> None:
        """Test that the deployed head maps are decoded as forward()'s outputs are.

        Input: forward()'s own head maps under their deployed names, with and without the
            velocity branch, so the two decodings start from identical tensors.
        Expected: ``decode_deployed_outputs()`` gives the predictions ``decode_outputs()``
            gives: the same boxes, scores and labels per sample.
        Check: the number of samples, that every sample holds boxes, and every tensor of every
            sample, exactly.
        """
        multi_task_batch_inputs = self._build_multi_task_batch_inputs()
        for use_velocity in (True, False):
            with self.subTest(use_velocity=use_velocity):
                centerpoint = self._build_centerpoint(self._build_bbox_head(use_velocity)).eval()
                with torch.no_grad():
                    forward_outputs = centerpoint(multi_task_batch_inputs)
                    reference = centerpoint.decode_outputs(multi_task_batch_inputs, forward_outputs)
                    deployed = centerpoint.decode_deployed_outputs(
                        multi_task_batch_inputs, self._head_tensors(forward_outputs)
                    )
                samples = deployed.detection3d_predictions
                self.assertEqual(len(samples), self.batch_size)
                for sample, expected in zip(
                    samples, reference.detection3d_predictions, strict=True
                ):
                    self.assertGreater(len(sample.scores_3d), 0)
                    for name in ("bboxes_3d", "scores_3d", "labels_3d"):
                        torch.testing.assert_close(
                            getattr(sample, name), getattr(expected, name), rtol=0, atol=0
                        )

    def test_deployed_predictions_of_a_velocity_head_need_the_velocity_map(self) -> None:
        """Test that a head with a velocity branch does not decode deployed maps without ``vel``.

        Input: forward()'s head maps of a head with a velocity branch, without ``vel``.
        Expected: KeyError naming ``vel``, instead of boxes decoded without velocity.
        Check: the error.
        """
        multi_task_batch_inputs = self._build_multi_task_batch_inputs()
        centerpoint = self._build_centerpoint(self._build_bbox_head(use_velocity=True)).eval()
        with torch.no_grad():
            head_tensors = self._head_tensors(centerpoint(multi_task_batch_inputs))
        del head_tensors["vel"]
        with self.assertRaisesRegex(KeyError, "vel"):
            centerpoint.decode_deployed_outputs(multi_task_batch_inputs, head_tensors)

    def test_deployment_keeps_a_canvas_for_a_sample_without_voxels(self) -> None:
        """Test that the deployment keeps a canvas for a sample without voxels.

        Input: a batch whose last sample has no voxels, and a single-sample batch without
            voxels.
        Expected: the deployment matches forward() in both cases, so the canvas is sized by
            the batch, not by the voxel batch indices.
        Check: assert_deployment_reproduces_forward() per case.
        """
        self.centerpoint.eval()
        batch_inputs = self._build_multi_task_batch_inputs()
        voxels_data = batch_inputs.voxels_data
        gt_batch = batch_inputs.multi_task_gt_batch
        gt_boxes = gt_batch.detection3d_gt_batch
        self.assertIsNotNone(voxels_data)
        self.assertIsNotNone(gt_boxes)
        first_sample_boxes = Detection3DGTBatch(
            gt_bboxes_3d=gt_boxes.gt_bboxes_3d[:1],
            gt_labels_3d=gt_boxes.gt_labels_3d[:1],
            gt_valid_bboxes=gt_boxes.gt_valid_bboxes[:1],
            gt_bboxes_num_points=gt_boxes.gt_bboxes_num_points[:1],
            gt_bboxes_instance_ids=gt_boxes.gt_bboxes_instance_ids[:1],
        )
        cases = {
            "last sample": ModelBatchInputs(
                multi_task_gt_batch=gt_batch,
                voxels_data=voxels_data._replace(
                    batch_indices=torch.zeros_like(voxels_data.batch_indices)
                ),
                image_data=None,
                range_view_data=None,
            ),
            "only sample": ModelBatchInputs(
                multi_task_gt_batch=gt_batch._replace(
                    detection3d_gt_batch=first_sample_boxes,
                    padding_mask=gt_batch.padding_mask[:1],
                ),
                voxels_data=voxels_data._replace(
                    voxels=voxels_data.voxels[:0],
                    coords=voxels_data.coords[:0],
                    num_points=voxels_data.num_points[:0],
                    batch_indices=voxels_data.batch_indices[:0],
                ),
                image_data=None,
                range_view_data=None,
            ),
        }
        for case, inputs in cases.items():
            with self.subTest(case=case):
                assert_deployment_reproduces_forward(
                    self.centerpoint, inputs, self.device, self._head_tensors, rtol=1e-3, atol=1e-3
                )


if __name__ == "__main__":
    unittest.main()
