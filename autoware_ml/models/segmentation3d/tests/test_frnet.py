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

"""Tests for FRNet-specific training behavior."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTBatch
from autoware_ml.dataclasses.geometry.point_clouds import PointCloudGTBatch
from autoware_ml.dataclasses.geometry.range_view import RangeViewData
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.segmentation3d.head_outputs import Segmentation3DHeadOutputs
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.segmentation3d.frnet import FRNet, _FRNetExportModule
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_point_cloud_batch,
)
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.preprocessing.segmentation3d.frustum_range import FrustumRangePreprocessor


class _IdentityEncoder(torch.nn.Module):
    """Return passthrough encoder tensors for FRNet tests."""

    def forward(
        self,
        points: torch.Tensor,
        inverse_map: torch.Tensor,
        voxel_coors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Echo inputs as a one-level pyramid."""
        del inverse_map
        return voxel_coors, points, [points]


class _IdentityBackbone(torch.nn.Module):
    """Forward the encoder pyramid through unchanged for FRNet tests."""

    def __init__(self) -> None:
        super().__init__()
        self.last_sample_count: int | None = None

    def forward(
        self,
        point_feats_pyramid: list[torch.Tensor],
        voxel_feats: torch.Tensor,
        voxel_coors: torch.Tensor,
        point_coors: torch.Tensor,
        inverse_map: torch.Tensor,
        sample_count: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Record the sample count and echo the encoder pyramid as backbone output."""
        del voxel_coors, point_coors, inverse_map
        self.last_sample_count = sample_count
        return [voxel_feats], list(point_feats_pyramid)


class _DecodeHead(torch.nn.Module):
    """Provide the classifier interface expected by :class:`FRNet`."""

    def __init__(self, num_classes: int) -> None:
        """Initialize the decode-head test double.

        Args:
            num_classes: Number of semantic classes.
        """
        super().__init__()
        self.classifier = torch.nn.Linear(4, num_classes)
        self.ignore_index = num_classes - 1

    def forward(
        self,
        point_coors: torch.Tensor,
        point_feats_encoder: list[torch.Tensor],
        voxel_feats_backbone: list[torch.Tensor],
        point_feats_backbone: list[torch.Tensor],
    ) -> torch.Tensor:
        """Return a deterministic point logits tensor for tests."""
        del point_coors, point_feats_encoder, voxel_feats_backbone
        return self.classifier(point_feats_backbone[0])

    def loss(self, point_logits: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute a simple cross-entropy test loss."""
        return {"loss_ce": torch.nn.functional.cross_entropy(point_logits, target)}

    def predict(self, point_logits: torch.Tensor) -> torch.Tensor:
        """Return point-wise argmax predictions."""
        return point_logits.argmax(dim=1)


def _make_frnet(num_classes: int = 3, data_preprocessor: DataPreprocessor | None = None) -> FRNet:
    """Return a minimal FRNet using identity encoder/backbone."""
    return FRNet(
        log_dict_configs=LogDictConfigs(prog_bar=False),
        voxel_encoder=_IdentityEncoder(),
        backbone=_IdentityBackbone(),
        decode_head=_DecodeHead(num_classes=num_classes),
        optimizer=torch.optim.AdamW,
        data_preprocessor=(
            data_preprocessor
            if data_preprocessor is not None
            else DataPreprocessor(preprocessor_modules=[])
        ),
    )


def _make_batch(
    num_points: int = 5, num_classes: int = 3, num_samples: int = 1
) -> ModelBatchInputs:
    """Return minimal preprocessed model inputs compatible with the test model.

    The points are split evenly over the samples, and the range view cell of every point
    carries the index of its sample.
    """
    points = torch.rand(num_points, 4)
    sample_indices = torch.arange(num_points, dtype=torch.long) * num_samples // num_points
    coors = torch.stack(
        [
            sample_indices,
            torch.arange(num_points, dtype=torch.long) % 2,
            torch.arange(num_points, dtype=torch.long) % 2,
        ],
        dim=1,
    )
    voxel_coors, inverse_map = torch.unique(coors, return_inverse=True, dim=0)
    point_cloud = build_point_cloud_batch(
        [points[sample_indices == index] for index in range(num_samples)]
    )
    labels = Segmentation3DGTBatch(
        gt_semantic_masks=torch.randint(0, num_classes - 1, (num_points,)),
        batch_indices=point_cloud.batch_indices,
    )
    return build_batch_inputs(point_cloud=point_cloud, segmentation=labels).replace(
        range_view_data=RangeViewData(
            coors=coors,
            voxel_coors=voxel_coors,
            inverse_map=inverse_map,
            semantic_labels=torch.zeros(num_samples, 2, 2, dtype=torch.long),
        )
    )


def test_frnet_training_step_returns_scalar_loss_with_grad() -> None:
    """training_step should return a differentiable scalar loss tensor and log it."""
    model = _make_frnet()
    model.log_dict = MagicMock()
    batch = _make_batch()

    loss = model.training_step(batch, batch_idx=0)

    assert loss.shape == torch.Size([])
    assert loss.requires_grad
    assert model.backbone.last_sample_count == 1
    model.log_dict.assert_called_once()
    logged_values = model.log_dict.call_args.args[0]
    assert "train/loss" in logged_values
    assert logged_values["train/loss"] is loss


def test_frnet_get_log_batch_size_uses_sample_count() -> None:
    model = _make_frnet(num_classes=4)
    batch = _make_batch(num_points=8, num_classes=4)

    assert model.get_log_batch_size(batch) == 1


def test_frnet_forward_uses_explicit_sample_count() -> None:
    model = _make_frnet(num_classes=4)
    batch = _make_batch(num_points=4, num_classes=4, num_samples=2)

    outputs = model(batch)

    point_logits = outputs.segmentation3d().logits
    assert point_logits.shape == (4, 4)
    # _IdentityBackbone returns a single-level pyramid
    assert len(outputs.segmentation3d().auxiliary_features) == 1
    assert model.backbone.last_sample_count == 2


def test_frnet_with_preprocessing_runs_shared_step_end_to_end() -> None:
    """A real preprocessor handed to the model should feed FRNet."""
    preprocessor = FrustumRangePreprocessor(
        height=2,
        width=4,
        fov_up=10.0,
        fov_down=-10.0,
        ignore_index=2,
        num_classes=3,
    )
    model = _make_frnet(
        num_classes=3,
        data_preprocessor=DataPreprocessor(preprocessor_modules=[preprocessor]),
    )
    model.log_dict = MagicMock()

    raw_batch = ModelGTBatch(
        point_cloud_gt_batch=PointCloudGTBatch(
            points=torch.tensor(
                [[1.0, 0.0, 0.0, 0.1], [2.0, 0.0, 0.0, 0.2], [1.0, 1.0, 0.0, 0.3]],
                dtype=torch.float32,
            ),
            batch_indices=torch.zeros(3, dtype=torch.int32),
            batch_size=1,
            timestamp_difference_dim=-1,
        ),
        detection3d_gt_batch=None,
        segmentation3d_gt_batch=Segmentation3DGTBatch(
            gt_semantic_masks=torch.tensor([0, 1, 0], dtype=torch.int64),
            batch_indices=torch.zeros(3, dtype=torch.int32),
        ),
        image_gt_batch=None,
        padding_mask=torch.zeros(1, dtype=torch.bool),
    )

    preprocessed = model.on_after_batch_transfer(raw_batch, dataloader_idx=0)
    loss = model.training_step(preprocessed, batch_idx=0)

    assert loss.requires_grad
    assert model.backbone.last_sample_count == 1
    assert "train/loss" in model.log_dict.call_args.args[0]


class TestFRNetEvalOutput(unittest.TestCase):
    """The metrics read the float32 probabilities of FRNet's points."""

    def test_half_precision_logits_give_float32_probabilities(self) -> None:
        """Test that the metrics read exact probabilities when the model ran under bf16 autocast.

        Input: bf16 logits of three classes for the 64 points of a batch.
        Expected: float32 scores that sum to one, and the class of the largest logit as the label.
        Check: the dtype and the row sums of the scores, and the predicted labels.
        """
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn((64, 3), generator=generator).to(torch.bfloat16)
        outputs = ModelOutputs(segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=logits))

        model = _make_frnet()
        batch = _make_batch(num_points=64)
        predictions = model.decode_outputs(batch, outputs)

        (frame,) = model.build_eval_output(batch, predictions).segmentation3d.frames

        self.assertEqual(frame.scores.dtype, torch.float32)
        torch.testing.assert_close(frame.scores.sum(dim=1), torch.ones(64), rtol=0.0, atol=1e-6)
        self.assertEqual(frame.pred.tolist(), logits.argmax(dim=1).tolist())


def test_frnet_export_spec_declares_the_point_axes() -> None:
    """
    Input: a batch of five points over two range-view cells.
    Expected: the spec names the four inputs and the probability output, and declares one row
        per point on the point tensors and one per unique cell on ``voxel_coors``.
    Check: the export spec of ``build_export_specs``.
    """
    model = _make_frnet()
    batch = _make_batch(num_points=5)

    spec = model.build_export_specs(batch)["end_to_end"]

    assert isinstance(spec.module, _FRNetExportModule)
    assert spec.input_names == ["points", "coors", "voxel_coors", "inverse_map"]
    assert spec.output_names == ["pred_probs"]
    assert spec.dynamic_axes == {
        "points": {0: "num_points"},
        "coors": {0: "num_points"},
        "inverse_map": {0: "num_points"},
        "voxel_coors": {0: "num_unique_coors"},
        "pred_probs": {0: "num_points"},
    }
    assert [tuple(arg.shape) for arg in spec.args] == [(5, 4), (5, 3), (2, 3), (5,)]


class TestFRNetDecodeOutputs(unittest.TestCase):
    """Unit tests for the point-level predictions of FRNet."""

    def test_predictions_cover_every_point_of_the_batch(self) -> None:
        """Test that FRNet predicts for every point, which the point mask states.

        Input: the logits of four points.
        Expected: four labels and a mask selecting all four points.
        Check: the labels and the mask.
        """
        logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0], [5.0, 0.0, 0.0]])
        outputs = ModelOutputs(segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=logits))

        predictions = _make_frnet().decode_outputs(_make_batch(num_points=4), outputs)

        segmentation = predictions.segmentation3d_predictions
        self.assertEqual(segmentation.pred_labels.tolist(), [0, 1, 2, 0])
        self.assertEqual(segmentation.point_mask.tolist(), [True] * 4)

    def test_logits_of_fewer_points_than_the_batch_are_refused(self) -> None:
        """Test that the mask covers the points of the batch, not the rows of the logits.

        Input: the logits of three points and a batch of four points.
        Expected: ValueError naming the four points of the mask and the three predictions.
        Check: the error message.
        """
        outputs = ModelOutputs(
            segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=torch.zeros((3, 3)))
        )

        with self.assertRaisesRegex(
            ValueError, "point_mask selects 4 points, pred_labels describe 3"
        ):
            _make_frnet().decode_outputs(_make_batch(num_points=4), outputs)

    def test_the_label_is_the_first_class_when_the_probabilities_tie(self) -> None:
        """Test that the label is the argmax of the probabilities, as an exported head computes it.

        Input: one point whose second logit is larger by less than float32 resolves after softmax.
        Expected: label 0, the first of the two classes with equal probabilities, in the
            predictions and in the eval output the metrics read.
        Check: the two probabilities, and the label in both.
        """
        logits = torch.tensor([[0.0, 1e-9, -5.0]])
        outputs = ModelOutputs(segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=logits))

        model = _make_frnet()
        batch = _make_batch(num_points=1)
        predictions = model.decode_outputs(batch, outputs)
        (frame,) = model.build_eval_output(batch, predictions).segmentation3d.frames

        segmentation = predictions.segmentation3d_predictions
        self.assertEqual(segmentation.pred_probs[0, 0], segmentation.pred_probs[0, 1])
        self.assertEqual(segmentation.pred_labels.tolist(), [0])
        self.assertEqual(frame.pred.tolist(), [0])
