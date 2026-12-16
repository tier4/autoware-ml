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

"""Tests for the Sparse4D query detection head."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    Sparse4DHeadOutputs,
)
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth import (
    EncodedGroundTruth,
    encode_ground_truth,
    pad_ground_truth,
)
from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import (
    Sparse4DHead,
    Sparse4DTargets,
)
from autoware_ml.models.detection3d.heads.sparse4d.temporal_state import TemporalStateInputs
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    denormalize_boxes3d,
)
from autoware_ml.models.sparse4d.tests.sparse4d_fixtures import (
    build_sparse4d_head,
    forward_frame,
    gt_batch,
    head_loss,
    make_anchor,
    random_stage,
)


POINT_CLOUD_RANGE = [-51.2, -51.2, -3.0, 51.2, 51.2, 5.0]


NUM_ANCHOR = 16


FEATURE_STRIDE = 2


# ceil(round(102.4 / 1.0) / 2), the same for y, and ceil(8 / 2) for z
STAGE_DIMS = (51, 51, 4)


CAR = torch.tensor([[5.0, -2.0, 0.5, 4.5, 1.9, 1.7, 0.4, 0.0, 0.0]])


def _build_head(**overrides: object) -> Sparse4DHead:
    """Build a small three class Sparse4D head over the 102.4 m test range."""
    kwargs: dict[str, object] = {
        "num_classes": 3,
        "num_anchor": NUM_ANCHOR,
        "point_cloud_range": POINT_CLOUD_RANGE,
        "feature_strides": (FEATURE_STRIDE,),
        "num_temp_instances": 8,
        **overrides,
    }
    return build_sparse4d_head(make_anchor(NUM_ANCHOR, -40.0, 40.0), **kwargs)


def _stage(batch_size: int = 1) -> list:
    """One random stage covering the pooled grid of the test head."""
    return [random_stage(STAGE_DIMS, 128, batch_size=batch_size)]


def _query_on_box(class_index: int) -> tuple[torch.Tensor, list[EncodedGroundTruth], torch.Tensor]:
    """A box of the class and the predictions of one sample, query 3 on the box."""
    ground_truth = encode_ground_truth(
        [CAR], [torch.tensor([class_index])], torch.device("cpu"), torch.float32
    )[0]
    pred_anchor = torch.randn(1, NUM_ANCHOR, NORMALIZED_BOX3D_DIM) * 20.0
    pred_anchor[0, 3] = ground_truth.anchor[0]
    cls_logits = torch.full((1, NUM_ANCHOR, 3), -6.0)
    cls_logits[0, 3, class_index] = 6.0
    return cls_logits, [ground_truth], pred_anchor


def _decode(head: Sparse4DHead, outputs: Sparse4DHeadOutputs) -> list:
    """Decode raw Sparse4D outputs through the head interface every detection head shares."""
    return head.decode_outputs(
        Detection3DHeadOutputs(
            center_head_outputs=None, transfusion_head_outputs=None, sparse4d_head_outputs=outputs
        )
    ).detection3d_predictions


def _pose(yaw: float, translation: tuple[float, float, float]) -> torch.Tensor:
    """Build a rigid (1, 4, 4) lidar-to-global pose."""
    pose = torch.eye(4, dtype=torch.float64)
    pose[0, 0] = np.cos(yaw)
    pose[0, 1] = -np.sin(yaw)
    pose[1, 0] = np.sin(yaw)
    pose[1, 1] = np.cos(yaw)
    pose[:3, 3] = torch.tensor(translation, dtype=torch.float64)
    return pose[None]


class TestSparse4DHead(unittest.TestCase):
    def test_assignment_matches_exact_prediction(self) -> None:
        """
        Input: one car box of class 1 with instance id 7 and a query 3 that predicts it exactly.
        Expected: query 3 is the only matched query, it gets the class and the box targets of the
          box at the regression weights, and the other queries get no box weight.
        """
        head = _build_head()
        cls_logits, ground_truth, pred_anchor = _query_on_box(1)

        targets = head._assign_targets(
            cls_logits,
            pred_anchor,
            pad_ground_truth(ground_truth, [torch.tensor([7])], torch.device("cpu")),
            None,
        )
        self.assertEqual(targets.num_pos, 1)
        self.assertEqual(targets.assigned_instance[0, 3], 7)
        self.assertEqual(targets.cls_targets[0, 3, 1], 1.0)
        self.assertTrue(torch.allclose(targets.box_targets[0, 3], ground_truth[0].anchor[0]))
        self.assertTrue(torch.allclose(targets.box_weights[0, 3], head.reg_weights))
        self.assertEqual(targets.box_weights[0, :3].sum(), 0)
        self.assertEqual(targets.matched[0].tolist(), [index == 3 for index in range(NUM_ANCHOR)])

    def test_a_diverged_prediction_stops_the_matching(self) -> None:
        """
        Input: the predictions of one sample with a NaN anchor.
        Expected: the matching raises instead of assigning the queries.
        """
        head = _build_head()
        cls_logits, ground_truth, pred_anchor = _query_on_box(0)
        pred_anchor[0, 3, 0] = float("nan")

        with self.assertRaisesRegex(ValueError, "not finite"):
            head._assign_targets(
                cls_logits,
                pred_anchor,
                pad_ground_truth(ground_truth, [torch.tensor([7])], torch.device("cpu")),
                None,
            )

    def test_a_non_finite_velocity_is_refused(self) -> None:
        """
        Input: a box whose velocity is NaN, inf or -inf, the record of an unannotated velocity
          before BBoxesPhysicalFilter sets it to zero.
        Expected: the encoding raises and names the filter, instead of training on the value.
        """
        for value in (float("nan"), float("inf"), float("-inf")):
            boxes = CAR.clone()
            boxes[0, 7] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "BBoxesPhysicalFilter"),
            ):
                encode_ground_truth(
                    [boxes], [torch.tensor([0])], torch.device("cpu"), torch.float32
                )

    def test_a_box_without_a_positive_size_is_rejected(self) -> None:
        """
        Input: a box with a zero length and a box with a negative width.
        Expected: the encoding raises at the box, the log of its size is not finite, instead of
          failing later in the matching.
        """
        for index, size in ((3, 0.0), (4, -1.0)):
            boxes = CAR.clone()
            boxes[0, index] = size
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "finite center, size"):
                encode_ground_truth(
                    [boxes], [torch.tensor([0])], torch.device("cpu"), torch.float32
                )

    def test_unknown_box_center_is_rejected(self) -> None:
        """
        Input: a box whose center is NaN.
        Expected: the encoding raises and names the finite center.
        """
        gt_boxes = torch.tensor([[float("nan"), -2.0, 0.5, 4.5, 1.9, 1.7, 0.4, 0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "finite center"):
            encode_ground_truth(
                [gt_boxes], [torch.tensor([0])], torch.device("cpu"), torch.float32
            )[0]

    def test_loss_is_finite_without_ground_truth(self) -> None:
        """
        Input: a head and a two lane frame batch without any box.
        Expected: the outputs have the shape of every query, every layer reports its four loss
          terms, the total and the box loss are finite and zero, and the loss backpropagates.
        """
        head = _build_head()
        gt = gt_batch([torch.zeros((0, 9)), torch.zeros((0, 9))], [torch.zeros(0)] * 2)
        outputs = forward_frame(head, _stage(batch_size=2), gt_detections=gt)
        losses = head_loss(head, outputs, gt, [0, 1])
        self.assertEqual(outputs.classification.shape, (2, head.num_decoder, NUM_ANCHOR, 3))
        self.assertEqual(
            outputs.prediction.shape, (2, head.num_decoder, NUM_ANCHOR, NORMALIZED_BOX3D_DIM)
        )
        self.assertEqual(outputs.quality.shape, (2, head.num_decoder, NUM_ANCHOR, 2))
        layer_keys = [key for key in losses if key.startswith("layer_")]
        self.assertEqual(len(layer_keys), 4 * head.num_decoder)
        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertEqual(float(losses["layer_-1_loss_bbox"]), 0.0)
        losses["loss"].backward()

    def test_every_parameter_gets_a_gradient_before_any_query_is_confident(self) -> None:
        """
        Input: a head whose threshold leaves every query unconfident, and one car box.
        Expected: every trainable parameter gets a gradient, as DDP needs before any query passes
          cls_threshold_to_reg, and the instance feature of the bank gets none.
        """
        head = _build_head()
        head.cls_threshold_to_reg = 1.0
        gt = gt_batch([CAR], [torch.tensor([1])])

        losses = head_loss(head, forward_frame(head, _stage(), gt_detections=gt), gt, [0])
        losses["loss"].backward()

        missing = [
            name
            for name, parameter in head.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        self.assertEqual(missing, [])
        self.assertFalse(head.instance_bank.instance_feature.requires_grad)

    def test_quality_losses_follow_the_matched_box(self) -> None:
        """
        Input: a matched query 5 m off its box center with a centerness logit of 1, then facing
          its box or away from it with a yawness logit of 2.
        Expected: the centerness loss is the cross entropy against exp(-5), the yawness loss is
          small for the query facing its box and large for the one facing away.
        """
        head = _build_head()
        targets_anchor = torch.zeros((1, NUM_ANCHOR, NORMALIZED_BOX3D_DIM))
        targets_anchor[0, :, 7] = 1.0
        targets = Sparse4DTargets(
            cls_targets=torch.zeros((1, NUM_ANCHOR, 3)),
            box_targets=targets_anchor,
            box_weights=torch.zeros((1, NUM_ANCHOR, NORMALIZED_BOX3D_DIM)),
            matched=torch.zeros((1, NUM_ANCHOR), dtype=torch.bool),
            assigned_instance=torch.full((1, NUM_ANCHOR), -1),
            num_pos=1,
        )
        reg_mask = torch.zeros((1, NUM_ANCHOR), dtype=torch.bool)
        reg_mask[0, 3] = True
        quality = torch.zeros((1, NUM_ANCHOR, 2))
        quality[0, 3] = torch.tensor([1.0, 2.0])
        yawness = []
        for cos_yaw in (1.0, -1.0):
            pred_anchor = targets_anchor.clone()
            pred_anchor[0, 3, :2] = torch.tensor([3.0, 4.0])
            pred_anchor[0, 3, 7] = cos_yaw
            losses = head._quality_losses(quality, pred_anchor, targets, reg_mask, 1.0)
            expected = F.binary_cross_entropy_with_logits(
                torch.tensor(1.0), torch.tensor(math.exp(-5.0))
            )
            torch.testing.assert_close(losses.centerness, expected)
            yawness.append(float(losses.yawness))

        self.assertLess(yawness[0], yawness[1])

    def test_a_matched_query_below_the_threshold_gets_no_regression(self) -> None:
        """
        Input: one car box whose query is matched, with a threshold no class score reaches.
        Expected: the matched query still counts as a positive and gets its classification loss,
          but no box loss.
        """
        head = _build_head()
        head.cls_threshold_to_reg = 1.0
        gt = gt_batch([CAR], [torch.tensor([1])])

        losses = head_loss(head, forward_frame(head, _stage(), gt_detections=gt), gt, [0])

        self.assertEqual(float(losses["layer_-1_loss_bbox"]), 0.0)
        self.assertGreater(float(losses["layer_-1_loss_cls"]), 0.0)
        self.assertEqual(float(losses["num_pos"]), 1.0)

    def test_an_unannotated_class_gets_no_background_target(self) -> None:
        """
        Input: one car box in a sample whose cones, class 2, are not annotated.
        Expected: the unmatched queries are pushed off the annotated classes but not off the cone,
        the matched query is supervised on every class, and without the mask the cone is background.
        """
        head = _build_head()
        gt = gt_batch([CAR], [torch.tensor([0])])
        outputs = forward_frame(head, _stage(), gt_detections=gt)
        targets = head.assign(outputs, [CAR], [torch.tensor([0])], [torch.tensor([0])], [0])
        matched = targets[-1].matched[0]

        def cone_gradient(mask: torch.Tensor | None) -> torch.Tensor:
            loss = head.loss_from_targets(outputs, targets, [0], mask)["layer_-1_loss_cls"]
            return torch.autograd.grad(loss, outputs.classification, retain_graph=True)[0][0, -1]

        gradient = cone_gradient(torch.tensor([[True, True, False]]))
        self.assertTrue((gradient[~matched, 2] == 0).all())
        self.assertTrue((gradient[~matched, :2] != 0).all())
        self.assertTrue((gradient[matched] != 0).all())
        self.assertTrue((cone_gradient(None)[~matched, 2] != 0).all())

    def test_decode_gives_the_top_boxes_with_their_tracks(self) -> None:
        """
        Input: an eval mode head with 16 queries and a random frame.
        Expected: decoding gives num_output distinct boxes with their scores, labels below the
          class count, positive sizes, and track ids of the queries.
        """
        head = _build_head().eval()
        with torch.no_grad():
            outputs = forward_frame(head, _stage())
        predictions = _decode(head, outputs)
        # One box per query
        self.assertEqual(torch.unique(predictions[0].bboxes_3d, dim=0).shape[0], head.num_output)
        self.assertEqual(predictions[0].bboxes_3d.shape, (head.num_output, 9))
        self.assertEqual(predictions[0].scores_3d.shape, (head.num_output,))
        self.assertEqual(predictions[0].instance_ids.shape, (head.num_output,))
        self.assertLess(predictions[0].labels_3d.max(), head.num_classes)
        self.assertTrue((predictions[0].bboxes_3d[:, 3:6] > 0).all())
        self.assertTrue(torch.isin(predictions[0].instance_ids, outputs.instance_ids[0]).all())

    def test_decode_gives_one_box_per_query_of_its_best_class(self) -> None:
        """
        Input: query 5 with a high logit for class 2 and a lower one for class 0, all others low.
        Expected: one box of query 5, class 2, scored by its class probability times centerness,
          and no box of class 0 for it.
        """
        head = _build_head().eval()
        with torch.no_grad():
            outputs = forward_frame(head, _stage())
        classification = torch.full_like(outputs.classification, -10.0)
        classification[0, -1, 5, 2] = 2.0
        classification[0, -1, 5, 0] = 1.0
        quality = torch.zeros_like(outputs.quality)
        quality[0, -1, 5, 0] = 1.0
        outputs = type(outputs)(
            classification=classification,
            prediction=outputs.prediction,
            quality=quality,
            instance_ids=outputs.instance_ids,
            instance_feature=outputs.instance_feature,
            denoising=None,
        )

        prediction = _decode(head, outputs)[0]
        box = denormalize_boxes3d(outputs.prediction[0, -1, 5])
        expected = torch.sigmoid(torch.tensor(2.0)) * torch.sigmoid(torch.tensor(1.0))

        self.assertEqual(prediction.labels_3d[0].item(), 2)
        self.assertTrue(torch.allclose(prediction.scores_3d[0], expected))
        self.assertTrue(torch.allclose(prediction.bboxes_3d[0], box))
        self.assertEqual(int(torch.isclose(prediction.bboxes_3d, box).all(dim=1).sum()), 1)
        self.assertEqual(prediction.instance_ids[0], outputs.instance_ids[0, 5])

    def test_temporal_head_runs_two_frames_and_backprops(self) -> None:
        """
        Input: two frames of one scene, the second moved by a pose, with a box of instance 3.
        Expected: both losses are finite and backpropagate, and the bank keeps the lane continuous.
        """
        head = _build_head()
        pose = _pose(yaw=0.1, translation=(1.0, 0.0, 0.0))
        gt = gt_batch([CAR], [torch.tensor([1])], [torch.tensor([3])])

        for frame_index in range(2):
            outputs = forward_frame(
                head, _stage(), 100.0 + 0.1 * frame_index, gt, ["scene"], lidar2global=pose
            )
            losses = head_loss(head, outputs, gt, [0])
            self.assertTrue(torch.isfinite(losses["loss"]))
            losses["loss"].backward()

        self.assertEqual(head.instance_bank.lane_continues.tolist(), [True])

    def test_the_slots_carry_the_track_ids_of_the_queries_they_cache(self) -> None:
        """
        Input: two frames of one scene with a box of instance 3, the head giving every query a
          track in the first frame.
        Expected: the leading slots of the second frame carry the track ids of the queries the
          bank cached from the first frame.
        """
        head = _build_head()
        gt = gt_batch([CAR], [torch.tensor([1])], [torch.tensor([3])])
        first = forward_frame(head, _stage(), 100.0, gt, ["scene"])
        cached = head.instance_bank._cached_query_index

        second = forward_frame(head, _stage(), 100.1, gt, ["scene"])

        self.assertTrue(torch.all(first.instance_ids >= 0))
        self.assertEqual(
            second.instance_ids[:, : head.instance_bank.num_temp_instances].tolist(),
            first.instance_ids.gather(1, cached).tolist(),
        )

    def test_the_slots_follow_an_assignment_only_once_it_is_committed(self) -> None:
        """
        Input: a temporal head, one frame with a box of instance 3, its assignment and loss
          computed twice.
        Expected: assign and loss leave the stream state alone, follow_assignment gives the
          instance to the query it was assigned to.
        """
        head = _build_head()
        gt = gt_batch([CAR], [torch.tensor([1])], [torch.tensor([3])])
        outputs = forward_frame(head, _stage(), gt_detections=gt)
        before = head.tracker._query_owner.clone()

        targets = head.assign(outputs, [CAR], [torch.tensor([1])], [torch.tensor([3])], [0])
        head_loss(head, outputs, gt, [0])
        unchanged = torch.equal(head.tracker._query_owner, before)
        head.follow_assignment(outputs, targets, [0])

        self.assertTrue(unchanged)
        self.assertEqual(int((head.tracker._query_owner == 3).sum()), 1)

    def test_a_step_without_a_supervised_frame_reports_every_loss_term(self) -> None:
        """
        Input: a temporal training step with denoising, its losses over its frame and over no frame.
        Expected: the same terms in the same order, zero over no frame and still in the graph, so
          every rank logs the same keys whatever frames it trains on.
        """
        head = _build_head(dn_query_budget=8)
        gt = gt_batch([CAR], [torch.tensor([1])], [torch.tensor([3])])
        outputs = forward_frame(head, _stage(), gt_detections=gt)

        supervised = head_loss(head, outputs, gt, [0])
        unsupervised = head_loss(head, outputs.select_samples(torch.tensor([False])), gt, [])

        self.assertEqual(list(unsupervised), list(supervised))
        self.assertTrue(
            all(value.item() == 0.0 for key, value in unsupervised.items() if "loss" in key)
        )
        unsupervised["loss"].backward()
        self.assertIsNotNone(head.instance_bank.anchor.anchors.grad)

    def test_reset_forgets_the_cached_instances_and_the_tracks(self) -> None:
        """
        Input: a temporal head after one frame, reset as a new loop starts.
        Expected: no cached instance, no observed instance and no track stays, so the next frame
          starts a stream whatever its scene and time.
        """
        head = _build_head()
        forward_frame(
            head, _stage(), gt_detections=gt_batch([CAR], [torch.tensor([1])], [torch.tensor([3])])
        )
        self.assertIsNotNone(head.instance_bank._cached_anchor)
        self.assertGreater(head.tracker._next_track_id, 0)

        head.reset()

        self.assertIsNone(head.instance_bank._cached_anchor)
        self.assertEqual(head.tracker._observed, [])
        self.assertEqual(head.tracker._next_track_id, 0)
        with self.assertRaisesRegex(ValueError, "detection ground truth"):
            head.tracker.observed_masks()

    def test_temporal_export_matches_training_across_two_frames(self) -> None:
        """
        Input: two frames of one scene run by the training forward and by the export forward, which
          carries the state of the first frame into the second at its graph boundary.
        Expected: the last layer outputs of both frames and the state the export returns match
          the training head and its instance bank, and the query indices of the state match.
        """
        head = _build_head().eval()
        stages = _stage()
        pose1 = _pose(yaw=0.3, translation=(5.0, 2.0, 0.0))
        pose2 = _pose(yaw=-0.2, translation=(6.0, 2.5, 0.0))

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

        bank = head.instance_bank
        for train_outputs, export_outputs in ((train1, export1), (train2, export2)):
            torch.testing.assert_close(
                export_outputs.classification,
                train_outputs.classification[:, -1],
                atol=1e-5,
                rtol=0,
            )
            torch.testing.assert_close(
                export_outputs.prediction, train_outputs.prediction[:, -1], atol=1e-5, rtol=0
            )
            torch.testing.assert_close(
                export_outputs.quality, train_outputs.quality[:, -1], atol=1e-5, rtol=0
            )
        torch.testing.assert_close(
            export2.temp_instance_feature_out, bank._cached_feature, atol=1e-5, rtol=0
        )
        torch.testing.assert_close(export2.temp_anchor_out, bank._cached_anchor, atol=1e-4, rtol=0)
        torch.testing.assert_close(
            export2.temp_confidence_out, bank._cached_confidence, atol=1e-5, rtol=0
        )
        self.assertTrue(torch.equal(export2.temp_query_index_out, bank._cached_query_index))

    def test_instance_features_compute_in_the_compute_dtype_and_outputs_stay_fp32(self) -> None:
        """
        Input: a denoising head in bfloat16 and in float32, one training frame with a car box and
          one export frame.
        Expected: the FFN of every block reads the instance features in the compute dtype, and
          every output of the training and the export forward, the denoising queries and the
          next state included, is float32.
        """
        gt = gt_batch([CAR], [torch.tensor([1])])
        for name, dtype in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
            head = _build_head(compute_dtype=name, dn_query_budget=4)
            ffn_dtypes: list[torch.dtype] = []
            for ffn in head.ffn:
                ffn.register_forward_hook(
                    lambda _module, inputs, _output: ffn_dtypes.append(inputs[0].dtype)
                )
            outputs = forward_frame(head, _stage(), gt_detections=gt)
            with torch.no_grad():
                export = head.forward_temporal_export(
                    _stage(), head.temporal_state_export_inputs(torch.device("cpu"))
                )
            output_dtypes = {
                "classification": outputs.classification.dtype,
                "prediction": outputs.prediction.dtype,
                "quality": outputs.quality.dtype,
                "instance_feature": outputs.instance_feature.dtype,
                "dn_classification": outputs.denoising.classification.dtype,
                "dn_prediction": outputs.denoising.prediction.dtype,
                **{field: getattr(export, field).dtype for field in export._fields},
            }
            output_dtypes.pop("temp_query_index_out")
            with self.subTest(compute_dtype=name):
                self.assertEqual(ffn_dtypes, [dtype] * 2 * head.num_decoder)
                self.assertEqual(set(output_dtypes.values()), {torch.float32}, output_dtypes)

    def test_every_sampled_stage_reaches_the_queries(self) -> None:
        """
        Input: a head sampling two stages whose features require gradients, one frame.
        Expected: every stage gets a gradient, and the outputs do not depend on the graph recorded
          for the gradient.
        """
        head = build_sparse4d_head(make_anchor(), feature_strides=(1, 2)).eval()
        stages = [
            random_stage(grid.grid_dims, 64 // (index + 1), seed=index, requires_grad=True)
            for index, grid in enumerate(head.level_grids)
        ]

        outputs = forward_frame(head, stages)
        outputs.classification.sum().backward()
        head.reset()
        with torch.no_grad():
            plain = forward_frame(head, stages)

        self.assertTrue(all(stage.feat.grad.abs().sum() > 0 for stage in stages))
        torch.testing.assert_close(
            plain.classification, outputs.classification.detach(), atol=1e-6, rtol=0
        )

    def test_the_head_refuses_settings_that_do_not_go_together(self) -> None:
        """
        Input: one invalid setting at a time, from the decoder count to the denoising noise.
        Expected: each setting raises a ValueError that names it.
        """
        cases = [
            ({"num_decoder": 1}, "num_decoder must be at least 2"),
            ({"num_temp_instances": 8}, "num_temp_instances must be in"),
            ({"num_temp_instances": 0}, "num_temp_instances must be in"),
            ({"min_observed_points": -1}, "min_observed_points must be non-negative"),
            ({"fix_scale": ((0.0, 0.0),)}, "fix_scale must be"),
            ({"feature_strides": (0,)}, "feature_stride must be positive"),
            ({"point_cloud_range": [0.0, 0.0, 0.0, 8.0, 8.0]}, "6 values"),
            ({"num_groups": 3}, "not divisible by num_groups"),
            ({"reg_weights": (1.0,) * 9}, "reg_weights and match_reg_weights need"),
            ({"dn_query_budget": -1}, "dn_query_budget must be non-negative"),
            (
                {"dn_query_budget": 8, "dn_noise_center": 1.0, "dn_noise_center_neg": 0.5},
                "dn_noise_center < dn_noise_center_neg",
            ),
            ({"dn_noise_size": -0.1}, "half ranges must be non-negative"),
        ]
        for overrides, match in cases:
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, match):
                build_sparse4d_head(make_anchor(), **overrides)

    def test_the_head_refuses_calls_it_cannot_serve(self) -> None:
        """
        Input: a denoising head asked for its continuity before any frame, a training step and an
          assignment without boxes, and a class mask of the wrong shape.
        Expected: each call raises the error that names what it lacks.
        """
        head = build_sparse4d_head(make_anchor(), dn_query_budget=8)
        stages = [random_stage((8, 8, 4), 6)]
        with self.subTest("continuity before a frame"), self.assertRaises(RuntimeError):
            head.instance_bank.lane_continues
        with (
            self.subTest("denoising without boxes"),
            self.assertRaisesRegex(ValueError, "Denoising training steps need"),
        ):
            forward_frame(head, stages)
        head.eval()
        outputs = forward_frame(head, stages)
        with (
            self.subTest("assignment of a frame without boxes"),
            self.assertRaisesRegex(ValueError, "detection ground truth"),
        ):
            head.assign(outputs, [CAR], [torch.tensor([0])], [torch.tensor([0])], [0])
        gt = gt_batch([CAR], [torch.tensor([0])])
        outputs = forward_frame(head, stages, 100.1, gt)
        with (
            self.subTest("annotation masks of another shape"),
            self.assertRaisesRegex(ValueError, "gt_annotated_class_masks must have shape"),
        ):
            head_loss(head, outputs, gt, [0], torch.ones((1, 3), dtype=torch.bool))
