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

"""Unit tests for the 3D detection head output dataclasses."""

from __future__ import annotations

import unittest

from jaxtyping import Shaped
from pydantic import ValidationError
import torch

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    CenterHeadOutputs,
    Detection3DHeadOutputs,
    Sparse4DDenoisingOutputs,
    Sparse4DHeadOutputs,
    StreamPETRDenoisingOutputs,
    StreamPETRHeadOutputs,
    TransFusionHeadOutputs,
    TransFusionSeparateHeadOutputs,
)


class TestTransFusionSeparateHeadOutputs(unittest.TestCase):
    """Unit tests for the per-proposal TransFusion regression outputs."""

    def setUp(self) -> None:
        """Set up the proposal layout."""
        self.batch_size, self.num_classes, self.num_proposals = 2, 3, 4

    def _build_tensors(self) -> dict[str, Shaped[torch.Tensor, "*shape"]]:
        """Build a fresh, complete set of per-proposal output tensors, velocity included."""
        return {
            "heatmap": torch.zeros(self.batch_size, self.num_classes, self.num_proposals),
            "center": torch.zeros(self.batch_size, 2, self.num_proposals),
            "height": torch.zeros(self.batch_size, 1, self.num_proposals),
            "dim": torch.zeros(self.batch_size, 3, self.num_proposals),
            "rot": torch.zeros(self.batch_size, 2, self.num_proposals),
            "vel": torch.zeros(self.batch_size, 2, self.num_proposals),
        }

    def test_export_tensors_follow_the_requested_order(self) -> None:
        """Test that the head outputs come out in the order the export names them."""
        tensors = self._build_tensors()
        separate = TransFusionSeparateHeadOutputs.model_validate(tensors)
        outputs = TransFusionHeadOutputs(
            dense_heatmap=torch.zeros(self.batch_size, self.num_classes, 8, 8),
            query_heatmap_score=torch.zeros(self.batch_size, self.num_classes, self.num_proposals),
            query_labels=torch.zeros(self.batch_size, self.num_proposals, dtype=torch.int64),
            separate_head_outputs=separate,
        )

        exported = outputs.export_tensors(["query_labels", "vel", "heatmap", "dense_heatmap"])

        self.assertIs(exported[0], outputs.query_labels)
        self.assertIs(exported[1], tensors["vel"])
        self.assertIs(exported[2], tensors["heatmap"])
        self.assertIs(exported[3], outputs.dense_heatmap)

    def test_export_tensors_reject_an_unset_or_unknown_output(self) -> None:
        """Test that an export naming a missing velocity or an unknown tensor is rejected."""
        tensors = self._build_tensors()
        tensors["vel"] = None
        outputs = TransFusionHeadOutputs(
            dense_heatmap=torch.zeros(self.batch_size, self.num_classes, 8, 8),
            query_heatmap_score=torch.zeros(self.batch_size, self.num_classes, self.num_proposals),
            query_labels=torch.zeros(self.batch_size, self.num_proposals, dtype=torch.int64),
            separate_head_outputs=TransFusionSeparateHeadOutputs.model_validate(tensors),
        )

        for name in ("vel", "query_pos"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                outputs.export_tensors(["heatmap", name])

    def test_every_regression_branch_is_required(self) -> None:
        """Test that outputs missing a mandatory branch are rejected."""
        tensors = self._build_tensors()
        del tensors["rot"]

        with self.assertRaises(ValidationError):
            TransFusionSeparateHeadOutputs.model_validate(tensors)

    def test_channel_counts_are_enforced(self) -> None:
        """Test that each regression branch must carry its fixed number of channels."""
        for name, wrong_channels in (("center", 3), ("height", 2), ("dim", 2), ("rot", 1)):
            with self.subTest(branch=name):
                tensors = self._build_tensors()
                tensors[name] = torch.zeros(self.batch_size, wrong_channels, self.num_proposals)
                with self.assertRaises(ValidationError):
                    TransFusionSeparateHeadOutputs.model_validate(tensors)

    def test_batch_and_proposal_counts_must_match(self) -> None:
        """Test that a branch covering another batch or proposal count is rejected."""
        for name, shape in (
            ("heatmap", (self.batch_size + 1, self.num_classes, self.num_proposals)),
            ("dim", (self.batch_size, 3, self.num_proposals + 1)),
            ("vel", (self.batch_size, 2, self.num_proposals + 1)),
        ):
            with self.subTest(branch=name):
                tensors = self._build_tensors()
                tensors[name] = torch.zeros(shape)
                with self.assertRaises(ValidationError):
                    TransFusionSeparateHeadOutputs.model_validate(tensors)


class TestTransFusionHeadOutputs(unittest.TestCase):
    """Unit tests for the full TransFusion head output."""

    def setUp(self) -> None:
        """Set up a small BEV grid, proposal layout and separate head outputs."""
        self.batch_size, self.num_classes, self.num_proposals = 1, 3, 4
        self.height, self.width = 8, 8
        self.separate_head_outputs = TransFusionSeparateHeadOutputs(
            heatmap=torch.zeros(self.batch_size, self.num_classes, self.num_proposals),
            center=torch.zeros(self.batch_size, 2, self.num_proposals),
            height=torch.zeros(self.batch_size, 1, self.num_proposals),
            dim=torch.zeros(self.batch_size, 3, self.num_proposals),
            rot=torch.zeros(self.batch_size, 2, self.num_proposals),
            vel=None,
        )
        self.dense_heatmap = torch.zeros(self.batch_size, self.num_classes, self.height, self.width)
        self.query_heatmap_score = torch.zeros(
            self.batch_size, self.num_classes, self.num_proposals
        )
        self.query_labels = torch.zeros(self.batch_size, self.num_proposals, dtype=torch.int64)

    def test_nests_the_separate_head_outputs(self) -> None:
        """Test that dense heatmap, query scores, labels and per-proposal outputs are carried."""
        outputs = TransFusionHeadOutputs(
            dense_heatmap=self.dense_heatmap,
            query_heatmap_score=self.query_heatmap_score,
            query_labels=self.query_labels,
            separate_head_outputs=self.separate_head_outputs,
        )

        self.assertIs(outputs.separate_head_outputs, self.separate_head_outputs)
        self.assertEqual(
            tuple(outputs.dense_heatmap.shape),
            (self.batch_size, self.num_classes, self.height, self.width),
        )

    def _export_tensors(self) -> dict[str, Shaped[torch.Tensor, "*shape"]]:
        """Build the tensors of an export with a velocity branch, by name.

        Returns:
            The dense, the query and the six per-proposal tensors.
        """
        return {
            "dense_heatmap": self.dense_heatmap,
            "query_heatmap_score": self.query_heatmap_score,
            "query_labels": self.query_labels,
            "heatmap": self.separate_head_outputs.heatmap,
            "center": self.separate_head_outputs.center,
            "height": self.separate_head_outputs.height,
            "dim": self.separate_head_outputs.dim,
            "rot": self.separate_head_outputs.rot,
            "vel": torch.ones(self.batch_size, 2, self.num_proposals),
        }

    def test_from_export_tensors_is_the_inverse_of_export_tensors(self) -> None:
        """Test that the exported tensors build the outputs they were exported from.

        Input: the nine tensors of an export with a velocity branch, with and without ``vel``
            among the exported names.
        Expected: every named tensor lands in its own field; ``vel`` is unset when the names
            leave it out, although the mapping still holds it.
        Check: ``export_tensors()`` of the built outputs returns the very tensors, and the
            ``vel`` field.
        """
        tensors = self._export_tensors()
        names = list(tensors)
        outputs = TransFusionHeadOutputs.from_export_tensors(tensors, names)
        for name, exported in zip(names, outputs.export_tensors(names)):
            self.assertIs(exported, tensors[name], name)
        self.assertIs(outputs.separate_head_outputs.vel, tensors["vel"])

        without_velocity = TransFusionHeadOutputs.from_export_tensors(
            tensors, [name for name in names if name != "vel"]
        )
        self.assertIsNone(without_velocity.separate_head_outputs.vel)

    def test_from_export_tensors_needs_every_named_tensor(self) -> None:
        """Test that a named output the tensors do not hold is refused.

        Input: the exported names of a velocity head, and tensors without ``vel``.
        Expected: KeyError for ``vel``, instead of outputs without velocity.
        Check: the key of the error.
        """
        tensors = self._export_tensors()
        names = list(tensors)
        del tensors["vel"]
        with self.assertRaises(KeyError) as raised:
            TransFusionHeadOutputs.from_export_tensors(tensors, names)
        self.assertEqual(raised.exception.args, ("vel",))

    def test_from_export_tensors_needs_every_branch_but_velocity_among_the_names(self) -> None:
        """Test that only the velocity branch may be left out of the exported names.

        Input: the exported tensors, and the names without ``rot``.
        Expected: ValidationError about ``rot``, which the head outputs require.
        Check: the error message.
        """
        tensors = self._export_tensors()
        with self.assertRaisesRegex(ValidationError, "rot"):
            TransFusionHeadOutputs.from_export_tensors(
                tensors, [name for name in tensors if name != "rot"]
            )

    def test_batch_class_and_query_counts_must_match(self) -> None:
        """Test that the dense, query and per-proposal outputs must agree on shared dims."""
        for name, bad_value in (
            (
                "dense_heatmap",
                torch.zeros(self.batch_size + 1, self.num_classes, self.height, self.width),
            ),
            (
                "query_heatmap_score",
                torch.zeros(self.batch_size, self.num_classes + 1, self.num_proposals),
            ),
            (
                "query_labels",
                torch.zeros(self.batch_size, self.num_proposals + 1, dtype=torch.int64),
            ),
            (
                "separate_head_outputs",
                TransFusionSeparateHeadOutputs(
                    heatmap=torch.zeros(self.batch_size, self.num_classes + 1, self.num_proposals),
                    center=torch.zeros(self.batch_size, 2, self.num_proposals),
                    height=torch.zeros(self.batch_size, 1, self.num_proposals),
                    dim=torch.zeros(self.batch_size, 3, self.num_proposals),
                    rot=torch.zeros(self.batch_size, 2, self.num_proposals),
                    vel=None,
                ),
            ),
        ):
            with self.subTest(field=name):
                fields = {
                    "dense_heatmap": self.dense_heatmap,
                    "query_heatmap_score": self.query_heatmap_score,
                    "query_labels": self.query_labels,
                    "separate_head_outputs": self.separate_head_outputs,
                }
                fields[name] = bad_value
                with self.assertRaises(ValidationError):
                    TransFusionHeadOutputs.model_validate(fields)

    def test_auxiliary_layers_may_widen_the_separate_head(self) -> None:
        """Test that the separate head may carry more proposals than there are queries."""
        num_layers = 3
        separate_head_outputs = TransFusionSeparateHeadOutputs(
            heatmap=torch.zeros(self.batch_size, self.num_classes, num_layers * self.num_proposals),
            center=torch.zeros(self.batch_size, 2, num_layers * self.num_proposals),
            height=torch.zeros(self.batch_size, 1, num_layers * self.num_proposals),
            dim=torch.zeros(self.batch_size, 3, num_layers * self.num_proposals),
            rot=torch.zeros(self.batch_size, 2, num_layers * self.num_proposals),
            vel=None,
        )

        outputs = TransFusionHeadOutputs(
            dense_heatmap=self.dense_heatmap,
            query_heatmap_score=self.query_heatmap_score,
            query_labels=self.query_labels,
            separate_head_outputs=separate_head_outputs,
        )

        self.assertEqual(
            outputs.separate_head_outputs.heatmap.shape[-1], num_layers * self.num_proposals
        )

    def test_query_labels_must_be_int64(self) -> None:
        """Test that query labels in another integer dtype are rejected."""
        with self.assertRaises(ValidationError):
            TransFusionHeadOutputs(
                dense_heatmap=self.dense_heatmap,
                query_heatmap_score=self.query_heatmap_score,
                query_labels=self.query_labels.to(torch.int32),
                separate_head_outputs=self.separate_head_outputs,
            )

    def test_separate_head_outputs_must_be_the_dataclass(self) -> None:
        """Test that a plain mapping is not coerced into ``TransFusionSeparateHeadOutputs``."""
        with self.assertRaises(ValidationError):
            TransFusionHeadOutputs(
                dense_heatmap=self.dense_heatmap,
                query_heatmap_score=self.query_heatmap_score,
                query_labels=self.query_labels,
                separate_head_outputs={  # type: ignore[arg-type]
                    "heatmap": self.separate_head_outputs.heatmap
                },
            )


class TestCenterHeadOutputs(unittest.TestCase):
    """Unit tests for the dense CenterHead output."""

    def _build_tensors(self) -> dict[str, torch.Tensor | None]:
        """Build a fresh, complete set of dense head tensors on a 4x4 grid, velocity included."""
        return {
            "heatmap": torch.zeros(2, 3, 4, 4),
            "reg": torch.zeros(2, 2, 4, 4),
            "height": torch.zeros(2, 1, 4, 4),
            "dim": torch.zeros(2, 3, 4, 4),
            "rot": torch.zeros(2, 2, 4, 4),
            "vel": torch.zeros(2, 2, 4, 4),
        }

    def test_velocity_is_optional(self) -> None:
        """Test that the head can be built with or without a velocity map."""
        with_velocity = CenterHeadOutputs.model_validate(self._build_tensors())
        tensors = self._build_tensors()
        tensors["vel"] = None
        without_velocity = CenterHeadOutputs.model_validate(tensors)

        assert with_velocity.vel is not None
        self.assertEqual(tuple(with_velocity.vel.shape), (2, 2, 4, 4))
        self.assertIsNone(without_velocity.vel)

    def test_channel_counts_are_enforced(self) -> None:
        """Test that each dense branch must carry its fixed number of channels."""
        for name, wrong_channels in (
            ("reg", 3),
            ("height", 2),
            ("dim", 2),
            ("rot", 1),
            ("vel", 3),
        ):
            with self.subTest(branch=name):
                tensors = self._build_tensors()
                tensors[name] = torch.zeros(2, wrong_channels, 4, 4)
                with self.assertRaises(ValidationError):
                    CenterHeadOutputs.model_validate(tensors)

    def test_batch_and_grid_must_match(self) -> None:
        """Test that a branch on another batch or BEV grid is rejected."""
        for name, shape in (
            ("heatmap", (3, 3, 4, 4)),
            ("rot", (2, 2, 5, 4)),
            ("vel", (2, 2, 4, 5)),
        ):
            with self.subTest(branch=name):
                tensors = self._build_tensors()
                tensors[name] = torch.zeros(shape)
                with self.assertRaises(ValidationError):
                    CenterHeadOutputs.model_validate(tensors)

    def test_rank_and_dtype_are_enforced(self) -> None:
        """Test that a 3-D or integer heatmap is rejected."""
        wrong_rank = self._build_tensors()
        wrong_rank["heatmap"] = torch.zeros(3, 4, 4)
        wrong_dtype = self._build_tensors()
        wrong_dtype["heatmap"] = torch.zeros(2, 3, 4, 4, dtype=torch.int64)

        with self.assertRaises(ValidationError):
            CenterHeadOutputs.model_validate(wrong_rank)
        with self.assertRaises(ValidationError):
            CenterHeadOutputs.model_validate(wrong_dtype)

    def test_export_tensors_follow_the_requested_order(self) -> None:
        """Test that the dense outputs come out in the order the export names them."""
        tensors = self._build_tensors()
        outputs = CenterHeadOutputs.model_validate(tensors)

        exported = outputs.export_tensors(["heatmap", "reg", "height", "dim", "rot", "vel"])

        for name, tensor in zip(("heatmap", "reg", "height", "dim", "rot", "vel"), exported):
            self.assertIs(tensor, tensors[name])

    def test_is_frozen(self) -> None:
        """Test that the outputs cannot be mutated after construction."""
        outputs = CenterHeadOutputs.model_validate(self._build_tensors())

        with self.assertRaises(ValidationError):
            outputs.vel = None  # type: ignore[misc]


def build_streampetr_denoising(
    num_layers: int = 2, batch_size: int = 1, num_slots: int = 4
) -> StreamPETRDenoisingOutputs:
    """Build denoising outputs whose slots are all drawn from a ground truth box."""
    return StreamPETRDenoisingOutputs(
        cls_scores=torch.zeros(num_layers, batch_size, num_slots, 3),
        bbox_preds=torch.zeros(num_layers, batch_size, num_slots, 10),
        known_labels=torch.zeros(batch_size, num_slots, dtype=torch.int64),
        known_boxes=torch.zeros(batch_size, num_slots, 9),
        valid_masks=torch.ones(batch_size, num_slots, dtype=torch.bool),
    )


class TestStreamPETRHeadOutputs(unittest.TestCase):
    """Unit tests for the StreamPETR query head outputs."""

    def test_holds_the_decoder_outputs_and_the_denoising_queries(self) -> None:
        """
        Input: logits and boxes of two decoder layers, one sample and five queries, with
        denoising outputs.
        Expected: the outputs keep the predictions of every layer and the denoising queries as
        given.
        Check: read the box shape back and compare the denoising outputs by identity.
        """
        denoising = build_streampetr_denoising()
        outputs = StreamPETRHeadOutputs(
            all_cls_scores=torch.zeros(2, 1, 5, 3),
            all_bbox_preds=torch.zeros(2, 1, 5, 10),
            denoising=denoising,
        )

        self.assertEqual(tuple(outputs.all_bbox_preds.shape), (2, 1, 5, 10))
        self.assertIs(outputs.denoising, denoising)

    def test_layers_samples_and_queries_must_match(self) -> None:
        """
        Input: logits of five queries next to boxes of six.
        Expected: logits and boxes that describe different queries cannot be decoded together,
        so the outputs are rejected at construction.
        Check: a ValidationError is raised.
        """
        with self.assertRaises(ValidationError):
            StreamPETRHeadOutputs(
                all_cls_scores=torch.zeros(2, 1, 5, 3),
                all_bbox_preds=torch.zeros(2, 1, 6, 10),
                denoising=None,
            )

    def test_box_code_size_is_enforced(self) -> None:
        """
        Input: boxes of nine channels.
        Expected: the head regresses ten channels per box,
        ``[cx, cy, cz, log l, log w, log h, sin, cos, vx, vy]``, so any other layout is
        rejected.
        Check: a ValidationError is raised.
        """
        with self.assertRaises(ValidationError):
            StreamPETRHeadOutputs(
                all_cls_scores=torch.zeros(2, 1, 5, 3),
                all_bbox_preds=torch.zeros(2, 1, 5, 9),
                denoising=None,
            )

    def test_denoising_queries_must_share_the_layers_and_classes(self) -> None:
        """
        Input: detection queries of three decoder layers next to denoising queries of two.
        Expected: the denoising queries run through the same decoder as the detection queries,
        so outputs of another depth are rejected.
        Check: a ValidationError is raised.
        """
        with self.assertRaises(ValidationError):
            StreamPETRHeadOutputs(
                all_cls_scores=torch.zeros(3, 1, 5, 3),
                all_bbox_preds=torch.zeros(3, 1, 5, 10),
                denoising=build_streampetr_denoising(num_layers=2),
            )

    def test_denoising_targets_must_cover_the_slots_of_the_predictions(self) -> None:
        """Test that the labels, the boxes and the valid mask must describe every denoising slot.

        Input: predictions of one sample and four denoising slots, with the labels, the boxes
        or the valid mask of three slots only.
        Expected: the loss indexes the predictions with them, so each one is rejected.
        Check: a ValidationError that names the field.
        """
        fields = {
            "known_labels": torch.zeros(1, 3, dtype=torch.int64),
            "known_boxes": torch.zeros(1, 3, 9),
            "valid_masks": torch.ones(1, 3, dtype=torch.bool),
        }
        for name, value in fields.items():
            arguments = {
                "cls_scores": torch.zeros(2, 1, 4, 3),
                "bbox_preds": torch.zeros(2, 1, 4, 10),
                "known_labels": torch.zeros(1, 4, dtype=torch.int64),
                "known_boxes": torch.zeros(1, 4, 9),
                "valid_masks": torch.ones(1, 4, dtype=torch.bool),
            }
            arguments[name] = value
            with self.subTest(field=name), self.assertRaisesRegex(ValidationError, name):
                StreamPETRDenoisingOutputs.model_validate(arguments)


def build_sparse4d_denoising(batch_size: int = 3, num_layers: int = 2) -> Sparse4DDenoisingOutputs:
    """Build Sparse4D denoising outputs of four queries whose values name their sample."""
    sample = torch.arange(batch_size, dtype=torch.float32)
    return Sparse4DDenoisingOutputs(
        classification=sample.view(-1, 1, 1, 1).expand(batch_size, num_layers, 4, 2).clone(),
        prediction=sample.view(-1, 1, 1, 1).expand(batch_size, num_layers, 4, 10).clone(),
        cls_targets=sample.view(-1, 1, 1).expand(batch_size, 4, 2).clone(),
        box_targets=sample.view(-1, 1, 1).expand(batch_size, 4, 10).clone(),
        cls_weights=sample.view(-1, 1).expand(batch_size, 4).clone(),
    )


def build_sparse4d_outputs(**overrides: object) -> Sparse4DHeadOutputs:
    """Build Sparse4D outputs of three samples, two layers and seven queries named by sample."""
    sample = torch.arange(3, dtype=torch.float32)
    fields: dict[str, object] = {
        "classification": sample.view(-1, 1, 1, 1).expand(3, 2, 7, 2).clone(),
        "prediction": sample.view(-1, 1, 1, 1).expand(3, 2, 7, 10).clone(),
        "quality": sample.view(-1, 1, 1, 1).expand(3, 2, 7, 2).clone(),
        "instance_ids": sample.long().view(-1, 1).expand(3, 7).clone(),
        "instance_feature": sample.view(-1, 1, 1).expand(3, 7, 32).clone(),
        "denoising": build_sparse4d_denoising(),
        "observed": [torch.full((index + 1,), True) for index in range(3)],
    }
    fields.update(overrides)
    return Sparse4DHeadOutputs(**fields)


class TestSparse4DHeadOutputs(unittest.TestCase):
    """Unit tests for the Sparse4D head outputs."""

    def test_select_samples_keeps_the_selected_sample_in_every_field(self) -> None:
        """
        Input: outputs of three samples with denoising queries and the mask [False, True, False].
        Expected: every field, the denoising queries and the observed boxes included, keeps sample
          1 only, and outputs without denoising queries keep none.
        """
        mask = torch.tensor([False, True, False])
        for denoising in (build_sparse4d_denoising(), None):
            with self.subTest(denoising=denoising is not None):
                selected = build_sparse4d_outputs(denoising=denoising).select_samples(mask)
                tensors = [
                    selected.classification,
                    selected.prediction,
                    selected.quality,
                    selected.instance_ids,
                    selected.instance_feature,
                ]
                if denoising is not None:
                    tensors += [
                        selected.denoising.classification,
                        selected.denoising.prediction,
                        selected.denoising.cls_targets,
                        selected.denoising.box_targets,
                        selected.denoising.cls_weights,
                    ]
                else:
                    self.assertIsNone(selected.denoising)
                for tensor in tensors:
                    self.assertEqual(tensor.shape[0], 1)
                    self.assertTrue((tensor == 1).all())
                self.assertEqual([masks.shape[0] for masks in selected.observed], [2])

    def test_every_output_must_cover_the_batch_layers_and_queries(self) -> None:
        """
        Input: outputs of three samples, two layers and seven queries, with one output of another
          batch, layer or query count at a time.
        Expected: each mismatch raises a ValidationError that names the output.
        """
        cases = {
            "prediction": {"prediction": torch.zeros(3, 2, 6, 10)},
            "quality": {"quality": torch.zeros(3, 1, 7, 2)},
            "instance_ids": {"instance_ids": torch.zeros(3, 6, dtype=torch.int64)},
            "instance_feature": {"instance_feature": torch.zeros(3, 6, 32)},
            "denoising": {"denoising": build_sparse4d_denoising(batch_size=2)},
            "observed": {"observed": [torch.ones(1, dtype=torch.bool)]},
        }
        for name, overrides in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValidationError, name):
                build_sparse4d_outputs(**overrides)

    def test_denoising_targets_must_describe_the_denoising_queries(self) -> None:
        """
        Input: denoising outputs whose box targets cover five queries against four.
        Expected: a ValidationError names box_targets.
        """
        with self.assertRaisesRegex(ValidationError, "box_targets"):
            Sparse4DDenoisingOutputs(
                classification=torch.zeros(1, 2, 4, 2),
                prediction=torch.zeros(1, 2, 4, 10),
                cls_targets=torch.zeros(1, 4, 2),
                box_targets=torch.zeros(1, 5, 10),
                cls_weights=torch.zeros(1, 4),
            )


class TestDetection3DHeadOutputs(unittest.TestCase):
    """Unit tests for the head-agnostic 3D detection output wrapper."""

    def setUp(self) -> None:
        """Set up one valid output per head family."""
        self.center_head_outputs = CenterHeadOutputs(
            heatmap=torch.zeros(1, 2, 4, 4),
            reg=torch.zeros(1, 2, 4, 4),
            height=torch.zeros(1, 1, 4, 4),
            dim=torch.zeros(1, 3, 4, 4),
            rot=torch.zeros(1, 2, 4, 4),
            vel=None,
        )
        self.transfusion_head_outputs = TransFusionHeadOutputs(
            dense_heatmap=torch.zeros(1, 2, 4, 4),
            query_heatmap_score=torch.zeros(1, 2, 3),
            query_labels=torch.zeros(1, 3, dtype=torch.int64),
            separate_head_outputs=TransFusionSeparateHeadOutputs(
                heatmap=torch.zeros(1, 2, 3),
                center=torch.zeros(1, 2, 3),
                height=torch.zeros(1, 1, 3),
                dim=torch.zeros(1, 3, 3),
                rot=torch.zeros(1, 2, 3),
                vel=None,
            ),
        )

    def test_holds_one_head_family_at_a_time(self) -> None:
        """Test that the wrapper exposes the head that produced the outputs and leaves the other."""
        center_outputs = Detection3DHeadOutputs(
            center_head_outputs=self.center_head_outputs, transfusion_head_outputs=None
        )
        transfusion_outputs = Detection3DHeadOutputs(
            center_head_outputs=None, transfusion_head_outputs=self.transfusion_head_outputs
        )

        self.assertIs(center_outputs.center_head_outputs, self.center_head_outputs)
        self.assertIsNone(center_outputs.transfusion_head_outputs)
        self.assertIs(transfusion_outputs.transfusion_head_outputs, self.transfusion_head_outputs)
        self.assertIsNone(transfusion_outputs.center_head_outputs)

    def test_rejects_no_head_outputs(self) -> None:
        """
        Input: a wrapper with no head outputs set.
        Expected: exactly one head family produces the outputs, so an empty wrapper is rejected,
        and the error names every head field, the StreamPETR and Sparse4D ones included.
        Check: a ValidationError listing the four head fields and the empty set is raised.
        """
        with self.assertRaisesRegex(
            ValidationError,
            "Exactly one of center_head_outputs, transfusion_head_outputs, "
            r"streampetr_head_outputs, sparse4d_head_outputs must be set, got \[\]",
        ):
            Detection3DHeadOutputs(center_head_outputs=None, transfusion_head_outputs=None)

    def test_rejects_both_head_outputs(self) -> None:
        """Test that a wrapper carrying outputs from both head families is rejected."""
        with self.assertRaises(ValidationError):
            Detection3DHeadOutputs(
                center_head_outputs=self.center_head_outputs,
                transfusion_head_outputs=self.transfusion_head_outputs,
            )

    def test_holds_streampetr_outputs_and_names_them_to_other_readers(self) -> None:
        """
        Input: a wrapper holding StreamPETR outputs, and one holding CenterHead outputs.
        Expected: the StreamPETR reader returns the outputs as given, and reading another head
        family names the field that is set and the one requested.
        Check: compare by identity, and match the ValueError of the TransFusion reader on the
        StreamPETR outputs and of the StreamPETR reader on the CenterHead outputs.
        """
        streampetr_head_outputs = StreamPETRHeadOutputs(
            all_cls_scores=torch.zeros(2, 1, 5, 3),
            all_bbox_preds=torch.zeros(2, 1, 5, 10),
            denoising=None,
        )
        outputs = Detection3DHeadOutputs(streampetr_head_outputs=streampetr_head_outputs)

        self.assertIs(outputs.streampetr_head(), streampetr_head_outputs)
        with self.assertRaisesRegex(
            ValueError, "in streampetr_head_outputs, not in transfusion_head_outputs"
        ):
            outputs.transfusion_head()
        with self.assertRaisesRegex(
            ValueError, "in center_head_outputs, not in streampetr_head_outputs"
        ):
            Detection3DHeadOutputs(center_head_outputs=self.center_head_outputs).streampetr_head()

    def test_holds_sparse4d_outputs_and_names_them_to_other_readers(self) -> None:
        """
        Input: a wrapper holding Sparse4D outputs, and one holding CenterHead outputs.
        Expected: the Sparse4D reader returns the outputs as given, and reading it from the
        CenterHead outputs names the field that is set and the one requested.
        Check: compare by identity, and match the ValueError of the Sparse4D reader on the
        CenterHead outputs.
        """
        sparse4d_head_outputs = build_sparse4d_outputs(denoising=None)
        outputs = Detection3DHeadOutputs(sparse4d_head_outputs=sparse4d_head_outputs)

        self.assertIs(outputs.sparse4d_head(), sparse4d_head_outputs)
        with self.assertRaisesRegex(
            ValueError, "in center_head_outputs, not in sparse4d_head_outputs"
        ):
            Detection3DHeadOutputs(center_head_outputs=self.center_head_outputs).sparse4d_head()

    def test_rejects_streampetr_next_to_another_head_family(self) -> None:
        """
        Input: a wrapper holding CenterHead and StreamPETR outputs together.
        Expected: exactly one head family produces the outputs, so a second family is rejected.
        Check: a ValidationError is raised.
        """
        with self.assertRaises(ValidationError):
            Detection3DHeadOutputs(
                center_head_outputs=self.center_head_outputs,
                streampetr_head_outputs=StreamPETRHeadOutputs(
                    all_cls_scores=torch.zeros(2, 1, 5, 3),
                    all_bbox_preds=torch.zeros(2, 1, 5, 10),
                    denoising=None,
                ),
            )


if __name__ == "__main__":
    unittest.main()
