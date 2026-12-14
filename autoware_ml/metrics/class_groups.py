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

"""Behaviour-taxonomy class folding, shared by the detection and segmentation suites.

A class table (:mod:`autoware_ml.metrics.class_catalog`) carries the behaviour group of every
trained class as a lookup from label to grouped label. The functions below fold labels and
confusion matrices through that lookup, so the whole label space is remapped onto
behaviour-equivalent classes and intra-group confusion counts as correct: confusing a bus for a
truck is a true positive for ``grouped_vehicle``.

There is no "additive" mode: grouping always replaces. A suite is run twice, once per class and
once grouped, so both taxonomies are reported side by side.
"""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Int, Int64


def fold_labels(
    labels: Int[np.ndarray, "..."], lut: Int64[np.ndarray, " num_classes"]
) -> Int[np.ndarray, "..."]:
    """Relabel integer class indices through the LUT, out-of-range (ignore) untouched.

    Args:
        labels: Integer class indices of any shape.
        lut: Trained-index to grouped-index lookup table.

    Returns:
        Relabeled array of the same shape.
    """
    folded = labels.copy()
    in_range = (labels >= 0) & (labels < lut.shape[0])
    folded[in_range] = lut[labels[in_range]]
    return folded


def fold_labels_tensor(
    labels: Int[torch.Tensor, "..."], lut: Int64[np.ndarray, " num_classes"]
) -> Int[torch.Tensor, "..."]:
    """:func:`fold_labels` for tensors, computed on the labels' device.

    Args:
        labels: Integer class indices of any shape.
        lut: Trained-index to grouped-index lookup table.

    Returns:
        Relabeled tensor of the same shape, on the input device.
    """
    lut_tensor = torch.as_tensor(lut, dtype=labels.dtype, device=labels.device)
    folded = labels.clone()
    in_range = (labels >= 0) & (labels < lut_tensor.shape[0])
    folded[in_range] = lut_tensor[labels[in_range]]
    return folded


def fold_confusion(
    confusion: Int64[torch.Tensor, "num_classes num_classes"],
    lut: Int64[np.ndarray, " num_classes"],
    new_num_classes: int,
) -> Int64[torch.Tensor, "new_num_classes new_num_classes"]:
    """Fold a confusion matrix's rows and columns through the grouped-class LUT.

    Args:
        confusion: Trained-space ``(C, C)`` confusion matrix.
        lut: Trained-index to grouped-index lookup table.
        new_num_classes: Number of grouped classes.

    Returns:
        Grouped ``(new_num_classes, new_num_classes)`` confusion matrix.
    """
    index = torch.as_tensor(lut, dtype=torch.long, device=confusion.device)
    rows = torch.zeros(
        (new_num_classes, confusion.shape[1]), dtype=confusion.dtype, device=confusion.device
    )
    rows.index_add_(0, index, confusion)
    folded = torch.zeros(
        (new_num_classes, new_num_classes), dtype=confusion.dtype, device=confusion.device
    )
    folded.index_add_(1, index, rows)
    return folded
