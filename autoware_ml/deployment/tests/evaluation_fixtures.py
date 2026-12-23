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
from autoware_ml.deployment.tests.tensorrt_fixtures import export_and_build_engine
from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricReport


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


def build_scale_engine(module: ScaleWithDropout, artifacts_dir: Path) -> None:
    """Export the toy graph in eval mode, build ``scale.engine`` and move the module to CUDA.

    Args:
        module: The graph's module, on the CPU.
        artifacts_dir: Where ``scale.onnx`` and ``scale.engine`` go.
    """
    graph = DeploymentGraph("scale", module=module.eval(), input_names=("x",), output_names=("y",))
    export_and_build_engine(graph, artifacts_dir)


@dataclass(frozen=True)
class ToyEvalBatch:
    """One batch of the toy split, collated or preprocessed: the input and its target.

    Attributes:
        x: The input of the ``scale`` graph, one element per sample.
        target: What the graph should give: twice ``x``.
        num_unsupervised: How many of the samples are padding slots or frames between key
            frames.
    """

    x: Float32[torch.Tensor, " n"]
    target: Float32[torch.Tensor, " n"]
    num_unsupervised: int = 0

    def to_device(self, device: torch.device) -> ToyEvalBatch:
        """Move the batch.

        Args:
            device: Where the batch goes.

        Returns:
            The batch on ``device``.
        """
        return ToyEvalBatch(self.x.to(device), self.target.to(device), self.num_unsupervised)

    def num_supervised_samples(self) -> int:
        """Give the number of samples of the batch that are scored.

        Returns:
            The length of ``x`` less the unsupervised samples.
        """
        return self.x.shape[0] - self.num_unsupervised


@dataclass(frozen=True)
class ToyPredictions:
    """The predictions of the toy model.

    Attributes:
        y: The decoded ``y``, None when a backend predicts none.
    """

    y: Float32[torch.Tensor, " n"] | None


@dataclass(frozen=True)
class ToyEvalOutput:
    """The eval output of the toy model.

    Attributes:
        prediction: The predicted ``y``, None when the predictions carry none.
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

    It records the resets of its deployment, and the decoding of the deployed outputs records
    whether it ran in inference mode.
    """

    def __init__(self, module: ScaleWithDropout, device: torch.device) -> None:
        """Hold the graph module and start the records.

        Args:
            module: The ``scale`` graph's module, on ``device``.
            device: The device the model runs on.
        """
        self.module = module
        self.device = device
        self.cloned_stages: list[EvalStage] = []
        self.inference_modes: list[bool] = []
        self.num_resets = 0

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
        """Run the ``scale`` graph on the batch's ``x``.

        Args:
            batch: The preprocessed batch.
            executors: The ``scale`` executor.
            device: The run device, unused.

        Returns:
            The graph's ``y``.
        """
        return executors["scale"].run(x=batch.x)

    def deployment_declaration(self) -> DeploymentDeclaration:
        """Declare the module as the ``scale`` graph on ``x -> y``.

        Returns:
            The declaration with :meth:`deployment_forward` and :meth:`deployment_reset`.
        """
        graph = DeploymentGraph(
            "scale", module=self.module, input_names=("x",), output_names=("y",)
        )
        return DeploymentDeclaration((graph,), self.deployment_forward, self.deployment_reset)

    def deployment_reset(self) -> None:
        """Count a reset of the deployment, which keeps no state."""
        self.num_resets += 1

    def decode_deployed_outputs(
        self, batch: ToyEvalBatch, outputs: Mapping[str, GraphTensor]
    ) -> ToyPredictions:
        """Give the deployed ``y`` as the predictions.

        Args:
            batch: The preprocessed batch.
            outputs: The outputs of the deployed function.

        Returns:
            The predictions.
        """
        self.inference_modes.append(torch.is_inference_mode_enabled())
        return ToyPredictions(outputs["y"])

    def build_eval_output(self, batch: ToyEvalBatch, predictions: ToyPredictions) -> ToyEvalOutput:
        """Pair the predictions with the target.

        Args:
            batch: The preprocessed batch.
            predictions: The predictions of the batch.

        Returns:
            The eval output.
        """
        return ToyEvalOutput(predictions.y, batch.target)

    def clone_metric_suites(self, stage: EvalStage) -> list[ErrorSuite]:
        """Give a fresh toy suite and record the stage it was asked for.

        Args:
            stage: The stage whose suites are copied.

        Returns:
            One empty suite.
        """
        self.cloned_stages.append(stage)
        return [ErrorSuite()]


class UnscoredModel(ToyEvalModel):
    """A toy model without metric suites."""

    def clone_metric_suites(self, stage: EvalStage) -> list[ErrorSuite]:
        """Give no suite.

        Args:
            stage: The stage whose suites are copied.

        Returns:
            An empty list.
        """
        return []
