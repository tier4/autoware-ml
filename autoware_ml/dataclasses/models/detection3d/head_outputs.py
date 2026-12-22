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

"""
Modules to save raw outputs from a detection3d head.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from jaxtyping import Bool, Float, Int64, Shaped
from pydantic import BaseModel, ConfigDict, model_validator

import torch

from autoware_ml.dataclasses.models.detection2d.head_outputs import FocalHead2DOutputs


class TransFusionSeparateHeadOutputs(BaseModel):
    """
    Dataclass to save the outputs (1D) from a separate head in a Transfusion-based 3D detection model.

    Attributes:
      heatmap: Heatmap to save probability for each class in a BEV heatmap.
      center: Center_x and center_y translation from each cell in a BEV heatmap.
      height: Height value from each cell in a BEV heatmap.
      dim: Dimension values (length, width, height) from each cell in a BEV heatmap.
      rot: Rotation values (sin, cos) from each cell in a BEV heatmap.
      vel: Velocity values (vel_x, vel_y) from each cell in a BEV heatmap.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    heatmap: Float[torch.Tensor, "batch_size num_classes num_proposals"]
    center: Float[torch.Tensor, "batch_size 2 num_proposals"]
    height: Float[torch.Tensor, "batch_size 1 num_proposals"]
    dim: Float[torch.Tensor, "batch_size 3 num_proposals"]
    rot: Float[torch.Tensor, "batch_size 2 num_proposals"]
    vel: Float[torch.Tensor, "batch_size 2 num_proposals"] | None

    @model_validator(mode="after")
    def _check_batch_and_proposals(self) -> TransFusionSeparateHeadOutputs:
        """Check that every branch covers the same batch and the same proposals as heatmap."""
        batch_size, _, num_proposals = self.heatmap.shape
        for name, tensor in (
            ("center", self.center),
            ("height", self.height),
            ("dim", self.dim),
            ("rot", self.rot),
            ("vel", self.vel),
        ):
            if tensor is None:
                continue
            if tensor.shape[0] != batch_size or tensor.shape[2] != num_proposals:
                raise ValueError(
                    f"{name} must have shape (batch_size={batch_size}, channels, "
                    f"num_proposals={num_proposals}), got {tuple(tensor.shape)}."
                )
        return self


class TransFusionHeadOutputs(BaseModel):
    """
    Dataclass to save Transfusion-based outputs from a 3D detection model.

    Attributes:
      dense_heatmap: Heatmap to save probability for each class in a BEV heatmap.
      query_heatmap_score: Heatmap scores gathered at each query position.
      query_labels: Class index predicted for each query.
      separate_head_outputs: Per-proposal outputs from the separate head.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    dense_heatmap: Float[torch.Tensor, "batch_size num_classes height width"]
    query_heatmap_score: Float[torch.Tensor, "batch_size num_classes num_queries"]
    query_labels: Int64[torch.Tensor, "batch_size num_queries"]

    separate_head_outputs: TransFusionSeparateHeadOutputs

    @model_validator(mode="after")
    def _check_batch_classes_and_queries(self) -> TransFusionHeadOutputs:
        """
        Check that the dense, query and per-proposal outputs share a batch and class count.

        ``num_queries`` and ``num_proposals`` are deliberately not compared: with auxiliary
        decoder layers the separate head concatenates the proposals of every layer.
        """
        batch_size, num_classes = self.dense_heatmap.shape[:2]
        num_queries = self.query_labels.shape[1]
        if self.query_labels.shape[0] != batch_size:
            raise ValueError(
                f"query_labels must have batch_size={batch_size}, got {tuple(self.query_labels.shape)}."
            )
        if self.query_heatmap_score.shape != (batch_size, num_classes, num_queries):
            raise ValueError(
                f"query_heatmap_score must have shape ({batch_size}, {num_classes}, "
                f"{num_queries}), got {tuple(self.query_heatmap_score.shape)}."
            )
        if self.separate_head_outputs.heatmap.shape[:2] != (batch_size, num_classes):
            raise ValueError(
                f"separate_head_outputs.heatmap must have batch_size={batch_size} and "
                f"num_classes={num_classes}, got {tuple(self.separate_head_outputs.heatmap.shape)}."
            )
        return self

    def select_samples(self, mask: Bool[torch.Tensor, " batch_size"]) -> TransFusionHeadOutputs:
        """
        Keep the outputs of the samples a mask selects.

        Args:
            mask: True for every sample to keep.

        Returns:
            The outputs of the selected samples.
        """
        separate = self.separate_head_outputs
        return TransFusionHeadOutputs(
            dense_heatmap=self.dense_heatmap[mask],
            query_heatmap_score=self.query_heatmap_score[mask],
            query_labels=self.query_labels[mask],
            separate_head_outputs=TransFusionSeparateHeadOutputs(
                heatmap=separate.heatmap[mask],
                center=separate.center[mask],
                height=separate.height[mask],
                dim=separate.dim[mask],
                rot=separate.rot[mask],
                vel=None if separate.vel is None else separate.vel[mask],
            ),
        )

    def export_tensors(self, names: Sequence[str]) -> tuple[torch.Tensor, ...]:
        """
        Pick the output tensors in the order an export names them.

        Args:
            names: Output names in the exported order, taken from both the dense and the
                per-proposal outputs.

        Returns:
            The tensors of the names, in the same order.

        Raises:
            ValueError: If a name is not an output of the head or the head left it unset.
        """
        separate = self.separate_head_outputs
        tensors = {
            "dense_heatmap": self.dense_heatmap,
            "query_heatmap_score": self.query_heatmap_score,
            "query_labels": self.query_labels,
        } | {name: getattr(separate, name) for name in type(separate).model_fields}
        return _pick_export_tensors(tensors, names)

    @classmethod
    def from_export_tensors(
        cls, tensors: Mapping[str, Shaped[torch.Tensor, "*shape"]], names: Sequence[str]
    ) -> TransFusionHeadOutputs:
        """
        Build the outputs from the tensors :meth:`export_tensors` gave, by name.

        Args:
            tensors: The exported tensors by name. ``dense_heatmap``, ``query_heatmap_score``
                and ``query_labels`` are always read; a per-proposal branch only when
                ``names`` lists it.
            names: The exported output names. ``vel`` is unset when they leave it out; every
                other per-proposal branch is required.

        Returns:
            The outputs holding the tensors of the names.

        Raises:
            KeyError: If ``tensors`` misses ``dense_heatmap``, ``query_heatmap_score``,
                ``query_labels`` or a per-proposal branch ``names`` lists.
            ValidationError: If ``names`` leave out a required branch.
        """
        branches = {
            name: tensors[name] if name in names else None
            for name in TransFusionSeparateHeadOutputs.model_fields
        }
        return cls(
            dense_heatmap=tensors["dense_heatmap"],
            query_heatmap_score=tensors["query_heatmap_score"],
            query_labels=tensors["query_labels"],
            separate_head_outputs=TransFusionSeparateHeadOutputs.model_validate(branches),
        )


class CenterHeadOutputs(BaseModel):
    """
    Dataclass to save CenterHead-based outputs from a 3D detection model.

    Attributes:
      heatmap: Heatmap to save probability for each class in a BEV heatmap.
      reg: Center_x and center_y offset from each cell in a BEV heatmap.
      height: Height value from each cell in a BEV heatmap.
      dim: Dimension values (length, width, height) from each cell in a BEV heatmap.
      rot: Rotation values (sin, cos) from each cell in a BEV heatmap.
      vel: Velocity values (vel_x, vel_y) from each cell in a BEV heatmap.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)
    heatmap: Float[torch.Tensor, "batch_size num_classes height width"]
    reg: Float[torch.Tensor, "batch_size 2 height width"]
    height: Float[torch.Tensor, "batch_size 1 height width"]
    dim: Float[torch.Tensor, "batch_size 3 height width"]
    rot: Float[torch.Tensor, "batch_size 2 height width"]
    vel: Float[torch.Tensor, "batch_size 2 height width"] | None

    @model_validator(mode="after")
    def _check_batch_and_grid(self) -> CenterHeadOutputs:
        """Check that every branch covers the same batch on the same BEV grid as heatmap."""
        batch_size, _, height, width = self.heatmap.shape
        for name, tensor in (
            ("reg", self.reg),
            ("height", self.height),
            ("dim", self.dim),
            ("rot", self.rot),
            ("vel", self.vel),
        ):
            if tensor is None:
                continue
            if tensor.shape[0] != batch_size or tensor.shape[2:] != (height, width):
                raise ValueError(
                    f"{name} must have shape (batch_size={batch_size}, channels, height={height}, "
                    f"width={width}), got {tuple(tensor.shape)}."
                )
        return self

    def export_tensors(self, names: Sequence[str]) -> tuple[torch.Tensor, ...]:
        """
        Pick the output tensors in the order an export names them.

        Args:
            names: Output names in the exported order.

        Returns:
            The tensors of the names, in the same order.

        Raises:
            ValueError: If a name is not an output of the head or the head left it unset.
        """
        tensors = {name: getattr(self, name) for name in type(self).model_fields}
        return _pick_export_tensors(tensors, names)


class Sparse4DDenoisingOutputs(BaseModel):
    """
    Dataclass to save the denoising queries of a Sparse4D-based head and their targets.

    Targets are fixed at construction, padding queries carry zero weights.

    Attributes:
      classification: Class logits of every denoising query for every decoder layer.
      prediction: Anchor states of every denoising query for every decoder layer.
      cls_targets: One-hot class targets of every denoising query.
      box_targets: Anchor state targets of every denoising query, read for the positives only.
      cls_weights: Classification weight of every denoising query.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    classification: Float[torch.Tensor, "batch_size num_layers num_dn_queries num_classes"]
    prediction: Float[torch.Tensor, "batch_size num_layers num_dn_queries anchor_dim"]
    cls_targets: Float[torch.Tensor, "batch_size num_dn_queries num_classes"]
    box_targets: Float[torch.Tensor, "batch_size num_dn_queries anchor_dim"]
    cls_weights: Float[torch.Tensor, "batch_size num_dn_queries"]

    @model_validator(mode="after")
    def _check_queries(self) -> Sparse4DDenoisingOutputs:
        """Check that the outputs and the targets describe the same denoising queries."""
        batch_size, _, num_queries, num_classes = self.classification.shape
        anchor_dim = self.prediction.shape[-1]
        expected = {
            "prediction": (batch_size, self.classification.shape[1], num_queries, anchor_dim),
            "cls_targets": (batch_size, num_queries, num_classes),
            "box_targets": (batch_size, num_queries, anchor_dim),
            "cls_weights": (batch_size, num_queries),
        }
        for name, shape in expected.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError(
                    f"{name} must have shape {shape}, got {tuple(getattr(self, name).shape)}."
                )
        return self

    def select_samples(self, mask: Bool[torch.Tensor, " batch_size"]) -> Sparse4DDenoisingOutputs:
        """
        Keep the denoising queries of the samples a mask selects.

        Args:
            mask: True for every sample to keep.

        Returns:
            The denoising queries of the selected samples.
        """
        return Sparse4DDenoisingOutputs(
            classification=self.classification[mask],
            prediction=self.prediction[mask],
            cls_targets=self.cls_targets[mask],
            box_targets=self.box_targets[mask],
            cls_weights=self.cls_weights[mask],
        )


class Sparse4DHeadOutputs(BaseModel):
    """
    Dataclass to save Sparse4D-based outputs from a 3D detection model.

    Anchor states are ``[cx, cy, cz, ln l, ln w, ln h, sin yaw, cos yaw, vx, vy]``.

    Attributes:
      classification: Class logits of every query for every decoder layer.
      prediction: Anchor states of every query for every decoder layer.
      quality: Predicted centerness and yawness logits of every query for every decoder layer.
      instance_ids: Track id of every query of the last layer, -1 without a track.
      instance_feature: Instance features of the last decoder layer, read by the heads that
        build on the detections.
      denoising: Denoising queries of the training step, None when the head adds none.
      observed: Per sample mask of the ground truth boxes whose instance was observed in the
        stream so far, the boxes the loss supervises. None when the head got no ground truth.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    classification: Float[torch.Tensor, "batch_size num_layers num_queries num_classes"]
    prediction: Float[torch.Tensor, "batch_size num_layers num_queries anchor_dim"]
    quality: Float[torch.Tensor, "batch_size num_layers num_queries 2"]
    instance_ids: Int64[torch.Tensor, "batch_size num_queries"]
    instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"]
    denoising: Sparse4DDenoisingOutputs | None
    observed: list[Bool[torch.Tensor, " _num_gt_boxes"]] | None

    @model_validator(mode="after")
    def _check_layers_and_queries(self) -> Sparse4DHeadOutputs:
        """Check that every output covers the same batch, decoder layers and queries."""
        leading = tuple(self.classification.shape[:3])
        for name in ("prediction", "quality"):
            if tuple(getattr(self, name).shape[:3]) != leading:
                raise ValueError(
                    f"{name} must lead with (batch_size, num_layers, num_queries)={leading}, "
                    f"got {tuple(getattr(self, name).shape)}."
                )
        if tuple(self.instance_ids.shape) != (
            self.classification.shape[0],
            self.classification.shape[2],
        ):
            raise ValueError(
                "instance_ids must have shape (batch_size, num_queries), got "
                f"{tuple(self.instance_ids.shape)}."
            )
        if tuple(self.instance_feature.shape[:2]) != (
            self.classification.shape[0],
            self.classification.shape[2],
        ):
            raise ValueError(
                "instance_feature must lead with (batch_size, num_queries), got "
                f"{tuple(self.instance_feature.shape)}."
            )
        if self.observed is not None and len(self.observed) != self.classification.shape[0]:
            raise ValueError(
                f"observed must hold one mask per sample, got {len(self.observed)} for "
                f"{self.classification.shape[0]} samples."
            )
        if self.denoising is not None and (
            self.denoising.classification.shape[:2] != self.classification.shape[:2]
        ):
            raise ValueError(
                "The denoising queries must cover the batch and the decoder layers of the "
                f"regular queries, got {tuple(self.denoising.classification.shape)}."
            )
        return self

    def select_samples(self, mask: Bool[torch.Tensor, " batch_size"]) -> Sparse4DHeadOutputs:
        """
        Keep the outputs of the samples a mask selects.

        Args:
            mask: True for every sample to keep.

        Returns:
            The outputs of the selected samples.
        """
        return Sparse4DHeadOutputs(
            classification=self.classification[mask],
            prediction=self.prediction[mask],
            quality=self.quality[mask],
            instance_ids=self.instance_ids[mask],
            instance_feature=self.instance_feature[mask],
            denoising=None if self.denoising is None else self.denoising.select_samples(mask),
            observed=None
            if self.observed is None
            else [masks for masks, keep in zip(self.observed, mask.tolist(), strict=True) if keep],
        )


class StreamPETRDenoisingOutputs(BaseModel):
    """
    Dataclass to save the denoising queries of a StreamPETR head in training.

    Every ground truth box of the batch is replicated into noised queries that lead the query
    set of its sample. The head predicts them like the detection queries, and the loss matches
    each one with the box it was noised from.

    Attributes:
      cls_scores: Class logits of every denoising slot, per decoder layer.
      bbox_preds: Encoded boxes of every denoising slot, per decoder layer, in the layout of
        ``StreamPETRHeadOutputs.all_bbox_preds``.
      known_labels: Class of every valid denoising slot, ``num_classes`` for a query noised
        beyond the radius that keeps it a positive.
      known_boxes: Metric box ``[cx, cy, cz, l, w, h, yaw, vx, vy]`` every valid denoising slot
        was drawn from.
      valid_masks: Denoising slots that were drawn from a ground truth box; the labels and the
        boxes of the other slots are not used.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    cls_scores: Float[torch.Tensor, "num_layers batch_size num_slots num_classes"]
    bbox_preds: Float[torch.Tensor, "num_layers batch_size num_slots 10"]
    known_labels: Int64[torch.Tensor, "batch_size num_slots"]
    known_boxes: Float[torch.Tensor, "batch_size num_slots 9"]
    valid_masks: Bool[torch.Tensor, "batch_size num_slots"]

    @model_validator(mode="after")
    def _check_layers_and_slots(self) -> StreamPETRDenoisingOutputs:
        """Check that the logits, the boxes and the targets cover the same slots."""
        if self.cls_scores.shape[:3] != self.bbox_preds.shape[:3]:
            raise ValueError(
                "cls_scores and bbox_preds must cover the same layers, samples and slots, got "
                f"{tuple(self.cls_scores.shape)} and {tuple(self.bbox_preds.shape)}."
            )
        slots = self.cls_scores.shape[1:3]
        for name, tensor in (
            ("known_labels", self.known_labels),
            ("known_boxes", self.known_boxes),
            ("valid_masks", self.valid_masks),
        ):
            if tensor.shape[:2] != slots:
                raise ValueError(
                    f"{name} must describe the {tuple(slots)} samples and slots, got "
                    f"{tuple(tensor.shape[:2])}."
                )
        return self


class StreamPETRHeadOutputs(BaseModel):
    """
    Dataclass to save the outputs of a StreamPETR query head.

    Attributes:
      all_cls_scores: Class logits of every decoder layer for the detection queries, the
        learnable queries followed by the ones propagated from the temporal memory.
      all_bbox_preds: Boxes of every decoder layer, ``[cx, cy, cz, log l, log w, log h, sin,
        cos, vx, vy]`` with metric gravity centers.
      denoising: Outputs of the denoising queries, None outside training or when the batch
        carries no box.
      auxiliary_2d: Outputs of the auxiliary 2D head that supervises the image features in
        training, None when the model has no such head or does not train.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    all_cls_scores: Float[torch.Tensor, "num_layers batch_size num_queries num_classes"]
    all_bbox_preds: Float[torch.Tensor, "num_layers batch_size num_queries 10"]
    denoising: StreamPETRDenoisingOutputs | None
    auxiliary_2d: FocalHead2DOutputs | None = None

    @model_validator(mode="after")
    def _check_layers_samples_and_queries(self) -> StreamPETRHeadOutputs:
        """Check that the logits, the boxes and the denoising queries describe one batch."""
        if self.all_cls_scores.shape[:3] != self.all_bbox_preds.shape[:3]:
            raise ValueError(
                "all_cls_scores and all_bbox_preds must cover the same layers, samples and "
                f"queries, got {tuple(self.all_cls_scores.shape)} and "
                f"{tuple(self.all_bbox_preds.shape)}."
            )
        if self.denoising is not None:
            num_layers, batch_size, _, num_classes = self.all_cls_scores.shape
            denoising_shape = self.denoising.cls_scores.shape
            if (denoising_shape[0], denoising_shape[1], denoising_shape[3]) != (
                num_layers,
                batch_size,
                num_classes,
            ):
                raise ValueError(
                    "The denoising queries must share the layers, samples and classes of the "
                    f"detection queries, got {tuple(denoising_shape)} for "
                    f"{tuple(self.all_cls_scores.shape)}."
                )
        return self


class Detection3DHeadOutputs(BaseModel):
    """
    Dataclass to save outputs from 3D detection models.

    Exactly one of the heads must be set; the others default to ``None`` so a model names only
    the head family it produces.

    Attributes:
      center_head_outputs: Outputs from a CenterHead-based 3D detection model.
      transfusion_head_outputs: Outputs from a TransFusion-based 3D detection model.
      streampetr_head_outputs: Outputs from a StreamPETR-based 3D detection model.
      sparse4d_head_outputs: Outputs from a Sparse4D-based 3D detection model.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    center_head_outputs: CenterHeadOutputs | None = None
    transfusion_head_outputs: TransFusionHeadOutputs | None = None
    streampetr_head_outputs: StreamPETRHeadOutputs | None = None
    sparse4d_head_outputs: Sparse4DHeadOutputs | None = None

    def center_head(self) -> CenterHeadOutputs:
        """
        Read the outputs of a CenterHead-based model.

        Raises:
            ValueError: If another head family produced the outputs.
        """
        if self.center_head_outputs is None:
            raise self._other_head_error("center_head_outputs")
        return self.center_head_outputs

    def transfusion_head(self) -> TransFusionHeadOutputs:
        """
        Read the outputs of a TransFusion-based model.

        Raises:
            ValueError: If another head family produced the outputs.
        """
        if self.transfusion_head_outputs is None:
            raise self._other_head_error("transfusion_head_outputs")
        return self.transfusion_head_outputs

    def streampetr_head(self) -> StreamPETRHeadOutputs:
        """
        Read the outputs of a StreamPETR-based model.

        Raises:
            ValueError: If another head family produced the outputs.
        """
        if self.streampetr_head_outputs is None:
            raise self._other_head_error("streampetr_head_outputs")
        return self.streampetr_head_outputs

    def sparse4d_head(self) -> Sparse4DHeadOutputs:
        """
        Read the outputs of a Sparse4D-based model.

        Raises:
            ValueError: If another head family produced the outputs.
        """
        if self.sparse4d_head_outputs is None:
            raise self._other_head_error("sparse4d_head_outputs")
        return self.sparse4d_head_outputs

    def _set_head_fields(self) -> list[str]:
        """Name the set fields; every field of the wrapper holds the outputs of one head family."""
        return [name for name in type(self).model_fields if getattr(self, name) is not None]

    def _other_head_error(self, requested: str) -> ValueError:
        """Describe a read of ``requested`` when another head family produced the outputs."""
        return ValueError(
            f"The detection outputs are in {self._set_head_fields()[0]}, not in {requested}."
        )

    @model_validator(mode="after")
    def _check_exactly_one_head(self) -> Detection3DHeadOutputs:
        """Check that exactly one head family produced the outputs."""
        set_fields = self._set_head_fields()
        if len(set_fields) != 1:
            raise ValueError(
                f"Exactly one of {', '.join(type(self).model_fields)} must be set, "
                f"got {set_fields}."
            )
        return self


def _pick_export_tensors(
    tensors: Mapping[str, torch.Tensor | None], names: Sequence[str]
) -> tuple[torch.Tensor, ...]:
    """
    Pick the named head outputs in the exported order.

    Args:
        tensors: Every output of a head keyed by its tensor name, unset ones as None.
        names: Output names in the exported order.

    Returns:
        The tensors of the names, in the same order.

    Raises:
        ValueError: If a name is not an output of the head or the head left it unset.
    """
    unknown = [name for name in names if name not in tensors or tensors[name] is None]
    if unknown:
        raise ValueError(
            f"The head has no output named {unknown}, it provides "
            f"{[name for name, tensor in tensors.items() if tensor is not None]}."
        )
    return tuple(tensors[name] for name in names)
