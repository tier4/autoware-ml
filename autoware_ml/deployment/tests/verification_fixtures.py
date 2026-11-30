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

"""The toy deployment and its TensorRT engine the verification tests share."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from jaxtyping import Float32
import torch
from torch import nn

from autoware_ml.deployment.graphs import (
    DeploymentDeclaration,
    DeploymentGraph,
    GraphExecutor,
    GraphTensor,
)
from autoware_ml.deployment.tests.tensorrt_fixtures import build_engine

#: The toy deployment's batch: one tensor named ``x``.
ToyBatch = Mapping[str, Float32[torch.Tensor, "*shape"]]


class ScaleWithDropout(nn.Module):
    """The toy graph: a learned scale, 2 at construction, behind a dropout.

    The dropout makes a run in training mode differ from the exported graph.
    """

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([2.0]))
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: Float32[torch.Tensor, "*shape"]) -> Float32[torch.Tensor, "*shape"]:
        """Scale the input and drop half of it in training mode.

        Args:
            x: The input.

        Returns:
            ``x`` times the scale, after the dropout.
        """
        return self.dropout(x * self.scale)


def toy_forward(
    batch: ToyBatch, executors: Mapping[str, GraphExecutor], device: torch.device
) -> Mapping[str, GraphTensor]:
    """The toy deployed function: the one graph on the batch's ``x``.

    Args:
        batch: The batch, with ``x``.
        executors: The ``scale`` executor.
        device: The run device, unused: the function has no code around its graph.

    Returns:
        The graph's ``y``.
    """
    return executors["scale"].run(x=batch["x"])


def toy_deployment(module: ScaleWithDropout) -> DeploymentDeclaration:
    """Declare the toy deployment: ``module`` as the ``scale`` graph on ``x -> y``.

    Args:
        module: The graph's module.

    Returns:
        The declaration with :func:`toy_forward`.
    """
    graph = DeploymentGraph("scale", module=module, input_names=("x",), output_names=("y",))
    return DeploymentDeclaration((graph,), toy_forward)


def build_scale_engine(module: ScaleWithDropout, artifacts_dir: Path) -> None:
    """Export the toy graph in eval mode, build ``scale.engine`` and move the module to CUDA.

    Args:
        module: The graph's module, on the CPU.
        artifacts_dir: Where ``scale.onnx`` and ``scale.engine`` go.
    """
    onnx_path = artifacts_dir / "scale.onnx"
    torch.onnx.export(
        module.eval(),
        (torch.ones(3),),
        str(onnx_path),
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "n"}, "y": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    build_engine(onnx_path, {"x": {"min_shape": [1], "opt_shape": [3], "max_shape": [8]}})
    module.to("cuda")
