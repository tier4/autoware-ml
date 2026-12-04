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

"""The toy model, batches and metric suite the evaluation tests share."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from jaxtyping import Float32
import torch

from autoware_ml.deployment.graphs import (
    DeploymentDeclaration,
    DeploymentGraph,
    GraphExecutor,
    GraphTensor,
)
from autoware_ml.deployment.tests.verification_fixtures import ScaleWithDropout
from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricReport


@dataclass(frozen=True)
class ToyEvalBatch:
    """One batch of the toy split, collated or preprocessed: the input and its target.

    Attributes:
        x: The input of the ``scale`` graph, one element per sample.
        target: What the graph should give: twice ``x``.
        num_padding: How many of the samples are padding slots.
    """

    x: Float32[torch.Tensor, " n"]
    target: Float32[torch.Tensor, " n"]
    num_padding: int = 0

    def to_device(self, device: torch.device) -> ToyEvalBatch:
        """Move the batch.

        Args:
            device: Where the batch goes.

        Returns:
            The batch on ``device``.
        """
        return ToyEvalBatch(self.x.to(device), self.target.to(device), self.num_padding)

    def num_real_samples(self) -> int:
        """Give the number of samples of the batch that are not padding slots.

        Returns:
            The length of ``x`` less the padding slots.
        """
        return self.x.shape[0] - self.num_padding


@dataclass(frozen=True)
class ToyEvalOutput:
    """The eval output of the toy model.

    Attributes:
        prediction: The deployed ``y``, None when the model does not map it.
        target: The target of the batch.
    """

    prediction: Float32[torch.Tensor, " n"] | None
    target: Float32[torch.Tensor, " n"]


class ErrorRequirements:
    """What the toy suite needs from the eval output: the prediction."""

    def check_requirements(self, eval_output: ToyEvalOutput) -> Sequence[str]:
        """Name what the eval output fails to provide.

        Args:
            eval_output: The eval output of one batch.

        Returns:
            ``["prediction"]`` when it is missing, nothing otherwise.
        """
        return [] if eval_output.prediction is not None else ["prediction"]


class ErrorSuite:
    """The toy metric suite: the mean absolute error of the predictions, under ``toy``."""

    prefix = "toy"
    headline_metrics = ("error",)

    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def requirements(self) -> ErrorRequirements:
        """Give what the suite reads.

        Returns:
            The requirement of a prediction.
        """
        return ErrorRequirements()

    def update(self, eval_output: ToyEvalOutput) -> None:
        """Accumulate the absolute errors of one batch.

        Args:
            eval_output: The eval output of the batch.
        """
        self.total += float((eval_output.prediction - eval_output.target).abs().sum())
        self.count += eval_output.target.numel()

    def result(self, stage: EvalStage) -> MetricReport:
        """Report the mean absolute error and the number of scored elements.

        Args:
            stage: The reporting stage, unused.

        Returns:
            ``error`` and ``count``.
        """
        report = MetricReport()
        report.record("error", self.total / self.count)
        report.record("count", self.count)
        return report


class ToyEvalModel:
    """What the evaluator reads of a model, around the toy ``scale`` graph.

    The deployed function counts its runs, warm-up runs included, and the mapping of its
    outputs records whether it ran in inference mode.
    """

    def __init__(
        self, module: ScaleWithDropout, device: torch.device, maps_outputs: bool = True
    ) -> None:
        """Hold the graph module and start the counters.

        Args:
            module: The ``scale`` graph's module, on ``device``.
            device: The device the model runs on.
            maps_outputs: Whether the eval output carries the deployed ``y``.
        """
        self.module = module
        self.maps_outputs = maps_outputs
        self.device = device
        self.num_runs = 0
        self.cloned_stages: list[EvalStage] = []
        self.inference_modes: list[bool] = []

    def on_after_batch_transfer(self, batch: ToyEvalBatch, dataloader_idx: int) -> ToyEvalBatch:
        """Preprocess a collated batch, which the toy split needs nothing for.

        Args:
            batch: The collated batch.
            dataloader_idx: The Lightning dataloader index.

        Returns:
            The batch.
        """
        return batch

    def deployment_forward(
        self, batch: ToyEvalBatch, executors: Mapping[str, GraphExecutor], device: torch.device
    ) -> Mapping[str, GraphTensor]:
        """Run the ``scale`` graph on the batch's ``x`` and count the run.

        Args:
            batch: The preprocessed batch.
            executors: The ``scale`` executor.
            device: The run device, unused.

        Returns:
            The graph's ``y``.
        """
        self.num_runs += 1
        return executors["scale"].run(x=batch.x)

    def deployment_declaration(self) -> DeploymentDeclaration:
        """Declare the module as the ``scale`` graph on ``x -> y``.

        Returns:
            The declaration with :meth:`deployment_forward`.
        """
        graph = DeploymentGraph(
            "scale", module=self.module, input_names=("x",), output_names=("y",)
        )
        return DeploymentDeclaration((graph,), self.deployment_forward)

    def build_deployed_eval_output(
        self, batch: ToyEvalBatch, outputs: Mapping[str, GraphTensor]
    ) -> ToyEvalOutput:
        """Pair the deployed ``y`` with the target.

        Args:
            batch: The preprocessed batch.
            outputs: The outputs of the deployed function.

        Returns:
            The eval output, without a prediction for a model built with
            ``maps_outputs=False``.
        """
        self.inference_modes.append(torch.is_inference_mode_enabled())
        return ToyEvalOutput(outputs["y"] if self.maps_outputs else None, batch.target)

    def clone_metrics(self, stage: EvalStage) -> list[ErrorSuite]:
        """Give a fresh toy suite and record the stage it was asked for.

        Args:
            stage: The stage whose suites are copied.

        Returns:
            One empty suite.
        """
        self.cloned_stages.append(stage)
        return [ErrorSuite()]
