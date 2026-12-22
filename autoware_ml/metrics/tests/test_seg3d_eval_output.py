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

"""Tests for the segmentation eval-output builders and the default ``build_eval_output``."""

import unittest

import torch
from pydantic import ValidationError

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTBatch
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.dataclasses.models.segmentation3d.predictions import Segmentation3DPredictions
from autoware_ml.metrics.eval_mixin import MetricEvalMixin
from autoware_ml.metrics.segmentation3d.eval_output import (
    segmentation3d_eval_output,
    segmentation3d_frames_eval_output,
)
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_detection3d_gt_batch,
    build_point_cloud_batch,
)


def _batch_inputs(
    num_frames: int, key_frames: tuple[bool, bool] = (True, True)
) -> ModelBatchInputs:
    """Model inputs carrying the frame metadata and the boxes of every frame."""
    batch_inputs = build_batch_inputs(
        detection=build_detection3d_gt_batch(
            [torch.zeros((1, 9)), torch.zeros((0, 9))][:num_frames],
            [torch.tensor([0]), torch.zeros((0,), dtype=torch.long)][:num_frames],
        )
    )
    frame_meta = FrameMetaBatch(
        ego2globals=torch.eye(4).repeat(num_frames, 1, 1),
        scene_tokens=["scene-a", "scene-b"][:num_frames],
        timestamps=torch.zeros(num_frames, dtype=torch.float64),
        lanelet_map_paths=["/maps/a.osm", None][:num_frames],
        key_frames=list(key_frames[:num_frames]),
    )
    gt_batch = batch_inputs.multi_task_gt_batch._replace(frame_meta_batch=frame_meta)
    return batch_inputs.replace(multi_task_gt_batch=gt_batch)


class TestSegmentation3DEvalOutput(unittest.TestCase):
    """The point predictions of a batch are paired with the labels of the points they are for."""

    def setUp(self) -> None:
        """Build two frames of three and two points, each point labelled with its own index."""
        points = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        point_cloud = build_point_cloud_batch([points[:3], points[3:]])
        labels = Segmentation3DGTBatch(
            gt_semantic_masks=torch.arange(5), batch_indices=point_cloud.batch_indices
        )
        self.points = points
        self.batch_inputs = build_batch_inputs(point_cloud=point_cloud, segmentation=labels)

    @staticmethod
    def _predictions_of_every_point() -> ModelPredictions:
        """Build predictions for the five points of the batch.

        Returns:
            Predictions of class 0 with equal probabilities for every point.
        """
        return ModelPredictions(
            segmentation3d_predictions=Segmentation3DPredictions(
                pred_labels=torch.zeros(5, dtype=torch.int64),
                pred_probs=torch.full((5, 2), 0.5),
                point_mask=torch.ones(5, dtype=torch.bool),
            )
        )

    def test_pairs_the_predicted_points_with_their_labels_per_frame(self) -> None:
        """Test that only the points the mask selects are scored, in their own frame.

        Input: predictions for points 0, 2 and 4 of a batch of two frames (points 0-2 and 3-4).
        Expected: the first frame holds points 0 and 2, the second point 4, each with its
            coordinates, its label and its predicted row.
        Check: the targets, coordinates, predictions and scores of both frames.
        """
        predictions = Segmentation3DPredictions(
            pred_labels=torch.tensor([1, 0, 1]),
            pred_probs=torch.tensor([[0.2, 0.8], [0.9, 0.1], [0.25, 0.75]]),
            point_mask=torch.tensor([True, False, True, False, True]),
        )

        first, second = segmentation3d_eval_output(
            ModelPredictions(segmentation3d_predictions=predictions), self.batch_inputs
        ).frames

        self.assertEqual(first.target.tolist(), [0, 2])
        self.assertEqual(second.target.tolist(), [4])
        self.assertTrue(torch.equal(first.coord, self.points[[0, 2], :3]))
        self.assertTrue(torch.equal(second.coord, self.points[[4], :3]))
        self.assertEqual(first.pred.tolist(), [1, 0])
        self.assertEqual(second.pred.tolist(), [1])
        self.assertIsNotNone(second.scores)
        self.assertEqual(second.scores.tolist(), [[0.25, 0.75]])

    def test_a_frame_without_predicted_points_keeps_its_entry(self) -> None:
        """Test that every sample of the batch gives one frame, also without predicted points.

        Input: predictions for the points of the second frame only, of the first frame only,
            and for no point at all.
        Expected: two frames each time, the ones without a prediction with no points.
        Check: the number of points of each frame.
        """
        for mask, num_points in (
            ([False, False, False, True, True], [0, 2]),
            ([True, True, False, False, False], [2, 0]),
            ([False] * 5, [0, 0]),
        ):
            with self.subTest(mask=mask):
                num_predictions = sum(mask)
                predictions = Segmentation3DPredictions(
                    pred_labels=torch.zeros(num_predictions, dtype=torch.int64),
                    pred_probs=torch.full((num_predictions, 2), 0.5),
                    point_mask=torch.tensor(mask),
                )

                frames = segmentation3d_eval_output(
                    ModelPredictions(segmentation3d_predictions=predictions), self.batch_inputs
                ).frames

                self.assertEqual([frame.pred.shape[0] for frame in frames], num_points)

    def test_refuses_a_batch_without_labels(self) -> None:
        """Test that predictions cannot be scored on a batch that carries no labels.

        Input: predictions and a batch with points but no segmentation ground truth.
        Expected: ValueError naming the points and their labels.
        Check: the error message.
        """
        unlabelled = build_batch_inputs(point_cloud=build_point_cloud_batch([self.points]))

        with self.assertRaisesRegex(
            ValueError, "requires the points of the batch and their labels"
        ):
            segmentation3d_eval_output(self._predictions_of_every_point(), unlabelled)

    def test_refuses_a_batch_without_points(self) -> None:
        """Test that predictions cannot be scored on a batch that carries no point cloud.

        Input: predictions and a batch with labels but no point cloud.
        Expected: ValueError naming the points and their labels.
        Check: the error message.
        """
        labels = self.batch_inputs.multi_task_gt_batch.segmentation3d_gt_batch
        without_points = build_batch_inputs(segmentation=labels)

        with self.assertRaisesRegex(
            ValueError, "requires the points of the batch and their labels"
        ):
            segmentation3d_eval_output(self._predictions_of_every_point(), without_points)

    def test_refuses_predictions_without_segmentation(self) -> None:
        """Test that predictions of another task cannot be paired with the point labels.

        Input: predictions that carry no 3D segmentation and a labelled batch.
        Expected: ValueError naming the 3D segmentation predictions.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "requires 3D segmentation predictions"):
            segmentation3d_eval_output(ModelPredictions(), self.batch_inputs)


class _PredictingModel(MetricEvalMixin):
    """A model whose raw outputs are its decoded predictions."""

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelPredictions
    ) -> ModelPredictions:
        """Give the outputs back.

        Args:
            multi_task_batch_inputs: Batch of the outputs, unused.
            outputs: The predictions of the batch.

        Returns:
            The predictions as they are.
        """
        del multi_task_batch_inputs
        return outputs


class TestDefaultBuildEvalOutput(unittest.TestCase):
    """The default eval output pairs the tasks the predictions carry."""

    def test_pairs_the_segmentation_predictions_and_leaves_detection_unset(self) -> None:
        """Test that a model that only segments gets segmentation frames and no detection frames.

        Input: segmentation predictions for the four points of a one-frame labelled batch.
        Expected: one segmentation frame of four points, and no detection output.
        Check: the detection output is None and the frame holds four predictions.
        """
        points = torch.zeros((4, 4))
        point_cloud = build_point_cloud_batch([points])
        labels = Segmentation3DGTBatch(
            gt_semantic_masks=torch.zeros(4, dtype=torch.int64),
            batch_indices=point_cloud.batch_indices,
        )
        predictions = ModelPredictions(
            segmentation3d_predictions=Segmentation3DPredictions(
                pred_labels=torch.zeros(4, dtype=torch.int64),
                pred_probs=torch.full((4, 2), 0.5),
                point_mask=torch.ones(4, dtype=torch.bool),
            )
        )

        eval_output = _PredictingModel().build_eval_output(
            build_batch_inputs(point_cloud=point_cloud, segmentation=labels), predictions
        )

        self.assertIsNone(eval_output.detection3d)
        self.assertIsNotNone(eval_output.segmentation3d)
        (frame,) = eval_output.segmentation3d.frames
        self.assertEqual(frame.pred.shape[0], 4)

    def test_predictions_of_neither_task_give_an_empty_output(self) -> None:
        """Test that predictions without detection and segmentation pair nothing.

        Input: empty predictions and a batch without ground truth.
        Expected: an eval output with both tasks unset.
        Check: both parts are None.
        """
        eval_output = _PredictingModel().build_eval_output(build_batch_inputs(), ModelPredictions())

        self.assertIsNone(eval_output.detection3d)
        self.assertIsNone(eval_output.segmentation3d)


class TestSegmentation3DFramesEvalOutput(unittest.TestCase):
    """Batch-concatenated point tensors become one typed frame per sample."""

    def test_splits_the_points_and_attaches_the_frame_meta_and_boxes(self) -> None:
        """
        Input: four points, two per frame, with the metadata and the boxes of two frames.
        Expected: two frames holding their own points, each with its scene token and map path,
        the first with one box and the second with none.
        Check: the frame count, the labels, the metadata and the box shapes of both frames.
        """
        coord = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        pred = torch.tensor([0, 1, 1, 0])
        target = torch.tensor([0, 1, 0, 0])
        scores = torch.full((4, 2), 0.5)
        frame_ids = torch.tensor([0, 0, 1, 1])

        output = segmentation3d_frames_eval_output(
            coord, pred, target, scores, frame_ids, 2, _batch_inputs(num_frames=2)
        )

        self.assertEqual(len(output.frames), 2)
        first, second = output.frames
        self.assertEqual(first.pred.tolist(), [0, 1])
        self.assertEqual(second.target.tolist(), [0, 0])
        assert first.frame_meta is not None and second.frame_meta is not None
        self.assertEqual(first.frame_meta.scene_token, "scene-a")
        self.assertEqual(second.frame_meta.scene_token, "scene-b")
        self.assertEqual(first.frame_meta.lanelet_map_path, "/maps/a.osm")
        self.assertIsNone(second.frame_meta.lanelet_map_path)
        assert first.gt_boxes is not None and second.gt_box_labels is not None
        self.assertEqual(first.gt_boxes.shape, (1, 9))
        self.assertEqual(second.gt_box_labels.shape, (0,))
        self.assertTrue(output.check_all_frame_meta)
        self.assertTrue(output.check_all_scores)
        self.assertTrue(output.check_all_gt_boxes)

    def test_flags_the_frames_between_key_frames(self) -> None:
        """
        Input: a key frame and a frame between key frames.
        Expected: the frame between key frames is flagged for the suites to leave out.
        Check: the key frame and scored flags of both frames.
        """
        labels = torch.zeros(2, dtype=torch.long)

        output = segmentation3d_frames_eval_output(
            torch.zeros((2, 3)),
            labels,
            labels,
            torch.full((2, 2), 0.5),
            torch.tensor([0, 1]),
            2,
            _batch_inputs(num_frames=2, key_frames=(True, False)),
        )

        self.assertEqual([frame.key_frame for frame in output.frames], [True, False])
        self.assertEqual([frame.scored for frame in output.frames], [True, False])

    def test_flags_the_frames_padding_a_streaming_lane(self) -> None:
        """
        Input: two key frames, the second padding a streaming lane.
        Expected: the padding frame is flagged for the suites to leave out.
        Check: the padding and scored flags of both frames.
        """
        labels = torch.zeros(2, dtype=torch.long)
        batch_inputs = _batch_inputs(num_frames=2)
        gt_batch = batch_inputs.multi_task_gt_batch._replace(
            padding_mask=torch.tensor([False, True])
        )

        output = segmentation3d_frames_eval_output(
            torch.zeros((2, 3)),
            labels,
            labels,
            torch.full((2, 2), 0.5),
            torch.tensor([0, 1]),
            2,
            batch_inputs.replace(multi_task_gt_batch=gt_batch),
        )

        self.assertEqual([frame.is_padding for frame in output.frames], [False, True])
        self.assertEqual([frame.scored for frame in output.frames], [True, False])

    def test_rejects_frame_meta_that_does_not_align_with_the_frames(self) -> None:
        """
        Input: two frames of points with the metadata of a single frame.
        Expected: the builder refuses the batch, or points would get another frame's context.
        Check: ValueError naming the ego pose entries.
        """
        coord = torch.zeros((2, 3))
        labels = torch.zeros(2, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "ego2global"):
            segmentation3d_frames_eval_output(
                coord,
                labels,
                labels,
                torch.full((2, 2), 0.5),
                torch.tensor([0, 1]),
                2,
                _batch_inputs(num_frames=1),
            )

    def test_half_precision_scores_are_refused(self) -> None:
        """Test that the frame refuses scores a half precision softmax computed.

        Input: the points of one frame, with bf16 scores.
        Expected: ValidationError naming ``scores``.
        Check: the fields the error is about.
        """
        with self.assertRaises(ValidationError) as caught:
            segmentation3d_frames_eval_output(
                coord=torch.zeros((2, 3)),
                pred_labels=torch.tensor([0, 1]),
                target_labels=torch.tensor([0, 1]),
                scores=torch.full((2, 2), 0.5, dtype=torch.bfloat16),
                frame_ids=torch.tensor([0, 0]),
                num_frames=1,
                batch_inputs=_batch_inputs(num_frames=1),
            )

        fields = {error["loc"][0] for error in caught.exception.errors()}
        self.assertEqual(fields, {"scores"})


if __name__ == "__main__":
    unittest.main()
