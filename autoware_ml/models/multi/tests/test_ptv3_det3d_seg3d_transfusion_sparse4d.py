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

"""Tests for the PTv3 segmentation model with a TransFusion and a Sparse4D head."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.models.detection3d.ptv3 import PTv3Det3DFeaturePyramid
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    POINT_CLOUD_RANGE,
    build_bev_neck,
    build_ptv3_encoder,
    build_seg3d_head,
    build_transfusion_head,
)
from autoware_ml.models.detection3d.tests.sparse4d_fixtures import (
    build_sparse4d_head,
    make_anchor_recipe,
)
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.multi.ptv3_det3d_seg3d import PTv3Det3DSeg3DModel
from autoware_ml.models.multi.ptv3_det3d_seg3d_transfusion_sparse4d import (
    EvaluatedDetectionHead,
    PTv3Det3DSeg3DTransFusionSparse4DModel,
)
from autoware_ml.models.multi.tests.test_ptv3_det3d_seg3d_sparse4d import (
    frame_inputs,
    requires_cuda_spconv,
)
from autoware_ml.models.segmentation3d.encoders.voxel import SweepSplitVoxelFeatureEncoder
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor


def _build_model(
    evaluated_detection_head: EvaluatedDetectionHead = EvaluatedDetectionHead.SPARSE4D,
    sparse4d_encoder_gradient_scale: float = 1.0,
    **head_overrides: object,
) -> PTv3Det3DSeg3DTransFusionSparse4DModel:
    """Build a small three-head model on the shared test encoder."""
    return PTv3Det3DSeg3DTransFusionSparse4DModel(
        encoder=build_ptv3_encoder(),
        voxel_encoder=SweepSplitVoxelFeatureEncoder(),
        seg3d_head=build_seg3d_head(),
        bev_neck=build_bev_neck(),
        bbox_head=build_transfusion_head(),
        det_fusion=PTv3Det3DFeaturePyramid(stage_channels=(8, 16), out_channels=32),
        sparse4d_head=build_sparse4d_head(
            make_anchor_recipe(), **{"num_temp_instances": 4, **head_overrides}
        ),
        evaluated_detection_head=evaluated_detection_head,
        sparse4d_encoder_gradient_scale=sparse4d_encoder_gradient_scale,
        log_dict_configs=LogDictConfigs(prog_bar=False),
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        grid_size=1.0,
        point_cloud_range=POINT_CLOUD_RANGE,
    )


class TestPTv3Det3DSeg3DTransFusionSparse4D(unittest.TestCase):
    def test_the_two_head_weights_load_into_the_three_head_model(self) -> None:
        """
        Input: the state of a segmentation and TransFusion model of the same encoder.
        Expected: every tensor of it loads under its own name; only the Sparse4D branch is
            missing.
        Check: the missing and unexpected keys of a non-strict load.
        """
        two_heads = PTv3Det3DSeg3DModel(
            encoder=build_ptv3_encoder(),
            voxel_encoder=SweepSplitVoxelFeatureEncoder(),
            seg3d_head=build_seg3d_head(),
            bev_neck=build_bev_neck(),
            bbox_head=build_transfusion_head(),
            log_dict_configs=LogDictConfigs(prog_bar=False),
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
            grid_size=1.0,
            point_cloud_range=POINT_CLOUD_RANGE,
        )
        model = _build_model()

        result = model.load_state_dict(two_heads.state_dict(), strict=False)

        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(result.missing_keys)
        self.assertTrue(
            all(key.startswith(("det_fusion.", "sparse4d_head.")) for key in result.missing_keys)
        )

    def test_the_sparse4d_branch_is_an_optimizer_group_of_its_own(self) -> None:
        """
        Input: the three-head model.
        Expected: the TransFusion branch keeps the group name of the two-head model and the
            Sparse4D branch forms its own group; every trainable parameter is in one group.
        Check: the group names and the parameter partition.
        """
        model = _build_model()

        groups = model.build_optimizer_groups()

        self.assertEqual(
            set(groups),
            {"encoder_default", "encoder_block", "seg3d_head", "det3d_branch", "sparse4d_branch"},
        )
        grouped = [id(parameter) for params in groups.values() for parameter in params]
        trainable = [id(p) for p in model.parameters() if p.requires_grad]
        self.assertEqual(sorted(grouped), sorted(trainable))
        sparse4d = {
            id(p)
            for module in (model.sparse4d_head, model.det_fusion)
            for p in module.parameters()
            if p.requires_grad
        }
        self.assertEqual({id(p) for p in groups["sparse4d_branch"]}, sparse4d)

    def test_the_evaluated_head_is_read_from_its_name(self) -> None:
        self.assertIs(
            _build_model("transfusion").evaluated_detection_head,  # type: ignore[arg-type]
            EvaluatedDetectionHead.TRANSFUSION,
        )

    @requires_cuda_spconv
    def test_the_model_trains_both_heads_on_a_stream_under_autocast(self) -> None:
        """
        Input: two frames of one scene under bf16 autocast.
        Expected: finite losses of the three heads, the Sparse4D outputs in float32, every
            parameter reached by a gradient, the second frame reading the cached instances.
        Check: the losses, the output dtype, the gradients and the instance bank.
        """
        device = torch.device("cuda")
        model = _build_model(dn_query_budget=8).to(device)

        for frame_index in range(2):
            model.zero_grad()
            batch = frame_inputs(device, 100.0 + 0.1 * frame_index)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(batch)
                metrics = model.compute_metrics(batch, outputs)
            metrics["loss"].backward()

            for name in ("loss", "weighted_det3d_loss", "weighted_sparse4d_loss", "seg3d_loss"):
                self.assertTrue(torch.isfinite(metrics[name]), name)
            self.assertEqual(outputs.sparse4d().classification[-1].dtype, torch.float32)
            missing = [
                name
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and parameter.grad is None
            ]
            self.assertEqual(missing, [])

        self.assertEqual(model.sparse4d_head.instance_bank._slot_valid.tolist(), [True])

    def test_a_negative_encoder_gradient_scale_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            _build_model(sparse4d_encoder_gradient_scale=-1.0)

    @requires_cuda_spconv
    def test_the_encoder_gradient_scale_scales_only_what_reaches_the_encoder(self) -> None:
        """
        Input: the Sparse4D loss of one frame backpropagated with encoder gradient scales 1
            and 0.25, from the same weights.
        Expected: the encoder gradient shrinks by the scale, the Sparse4D head gradient stays.
        Check: gradient norms of an encoder parameter and of the head.
        """
        device = torch.device("cuda")
        torch.manual_seed(0)
        reference = _build_model(dn_query_budget=8).to(device)
        norms = {}
        for scale in (1.0, 0.25):
            torch.manual_seed(0)
            model = _build_model(dn_query_budget=8, sparse4d_encoder_gradient_scale=scale)
            model = model.to(device)
            model.load_state_dict(reference.state_dict())
            batch = frame_inputs(device, 100.0)
            outputs = model(batch)
            model.compute_metrics(batch, outputs)["weighted_sparse4d_loss"].backward()
            encoder = torch.cat(
                [p.grad.flatten() for p in model.encoder.parameters() if p.grad is not None]
            )
            head = torch.cat(
                [p.grad.flatten() for p in model.sparse4d_head.parameters() if p.grad is not None]
            )
            norms[scale] = (float(encoder.norm()), float(head.norm()))

        self.assertGreater(norms[1.0][0], 0.0)
        self.assertAlmostEqual(norms[0.25][0] / norms[1.0][0], 0.25, places=3)
        self.assertAlmostEqual(norms[0.25][1] / norms[1.0][1], 1.0, places=3)

    @requires_cuda_spconv
    def test_the_metric_names_do_not_depend_on_the_boxes_of_the_batch(self) -> None:
        """
        Input: one frame with boxes, then the same frame flagged as lane padding (no supervised
            box in the batch), in eval mode.
        Expected: the same metric names both times, the TransFusion terms zero the second time,
            so every rank logs the same keys and the epoch-end sync reductions match.
        """
        device = torch.device("cuda")
        model = _build_model().to(device).eval()
        batch = frame_inputs(device, 100.0)
        with torch.no_grad():
            supervised = model.compute_metrics(batch, model(batch))
            gt = batch.multi_task_gt_batch
            padded = batch.replace(
                multi_task_gt_batch=gt._replace(padding_mask=torch.ones_like(gt.padding_mask))
            )
            model.reset_streams()
            unsupervised = model.compute_metrics(padded, model(padded))

        self.assertEqual(sorted(supervised), sorted(unsupervised))
        self.assertTrue(
            all(float(v) == 0.0 for k, v in unsupervised.items() if k.startswith("det3d_"))
        )

    @requires_cuda_spconv
    def test_eval_output_scores_the_chosen_head(self) -> None:
        """
        Input: one frame evaluated with each choice of the evaluated head.
        Expected: an eval output with detection and segmentation data either way.
        Check: both task entries are set.
        """
        device = torch.device("cuda")
        for head in EvaluatedDetectionHead:
            with self.subTest(head=head):
                model = _build_model(head).to(device).eval()
                batch = frame_inputs(device, 100.0)
                with torch.no_grad():
                    outputs = model(batch)
                    eval_output = model.build_eval_output(batch, outputs)
                self.assertIsNotNone(eval_output.detection3d)
                self.assertIsNotNone(eval_output.segmentation3d)


if __name__ == "__main__":
    unittest.main()
