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

"""Varifocal classification loss of RT-DETR."""

from __future__ import annotations

from jaxtyping import Float32, Int
import torch
import torch.nn as nn
import torch.nn.functional as F


class VarifocalLoss(nn.Module):
    """Varifocal loss over sigmoid logits with IoU targets, in the form RT-DETR trains with.

    This is ``loss_labels_vfl`` of the ``RTDETRCriterionv2`` of RT-DETR
    (lyuwenyu/RT-DETR@df2a96c: rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_criterion.py). Every
    score of every query is one binary cross-entropy term toward a target ``t``: the IoU of a
    positive on the class it is assigned to, and 0 everywhere else. The term is weighted by
    ``t`` on that class and by ``alpha * sigmoid(logit)^gamma`` on the others, so the
    background scores the model already keeps low barely count.

    Unlike the quality focal loss, a positive with an IoU of 0 has a zero weight on its class.
    The loss takes float32 logits and IoUs, as the quality focal loss does, since the IoU
    targets and the background weights ``alpha * sigmoid(logit)^gamma`` lose precision in
    bfloat16.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        """Initialize the varifocal loss.

        Args:
            alpha: Weight of the background terms.
            gamma: Exponent of the predicted score in the weight of the background terms.
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: Float32[torch.Tensor, "num_queries num_classes"],
        labels: Int[torch.Tensor, " num_queries"],
        ious: Float32[torch.Tensor, " num_queries"],
        avg_factor: float,
    ) -> Float32[torch.Tensor, ""]:
        """Compute the varifocal loss.

        Args:
            logits: Classification logits of every query.
            labels: Class index of every query; ``num_classes`` or a negative value marks
                background.
            ious: IoU of every query with its assigned box, read at the positives only. The
                caller detaches it: the IoU of the predicted box is a target, not a path for
                the gradient of the box.
            avg_factor: Normalizer of the summed loss, used as given; the caller floors it.

        Returns:
            Scalar loss value.

        Raises:
            ValueError: If ``logits`` or ``ious`` is not float32.
        """
        for name, tensor in (("logits", logits), ("ious", ious)):
            if tensor.dtype != torch.float32:
                raise ValueError(
                    f"VarifocalLoss takes float32 {name}, got {tensor.dtype}; cast them in the "
                    "head, under autocast its logits are half precision."
                )
        num_classes = logits.size(1)
        is_positive = (labels >= 0) & (labels < num_classes)
        # The background goes to an extra channel that is dropped, without a host sync.
        one_hot = F.one_hot(torch.where(is_positive, labels, num_classes), num_classes + 1)
        one_hot = one_hot[:, :num_classes].to(logits.dtype)
        targets = one_hot * ious.unsqueeze(-1)
        weights = self.alpha * logits.sigmoid().detach().pow(self.gamma) * (1 - one_hot) + targets
        loss = F.binary_cross_entropy_with_logits(logits, targets, weight=weights, reduction="none")
        return loss.sum() / avg_factor
