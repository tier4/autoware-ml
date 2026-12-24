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
from unittest.mock import MagicMock

from jaxtyping import Float32
import torch
from torch import nn
from torch.utils.data import DataLoader

from autoware_ml.databases.base_database import BaseDatabase
from autoware_ml.datamodule.data_module import DataLoaderConfig, DataModule
from autoware_ml.datamodule.sources import DatasetSource
from autoware_ml.datamodule.splitters.splitter_interface import SplitterInterface
from autoware_ml.deployment.graphs import DeploymentGraph, GraphExecutor, GraphTensor
from autoware_ml.deployment.tests.tensorrt_fixtures import export_and_build_engine
from autoware_ml.metrics.base import EvalStage, Metric, MetricFilter, MetricRange, MetricSuite
from autoware_ml.metrics.report import MetricReport
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor

_Outputs = Mapping[str, Float32[torch.Tensor, " n"]]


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


def toy_split(num_unsupervised: int = 0) -> list[ToyEvalBatch]:
    """Build the toy split: four batches of three samples, ``x`` from 1 to 4, targets 2x.

    Args:
        num_unsupervised: How many samples of each batch are not scored.

    Returns:
        The batches.
    """
    return [
        ToyEvalBatch(
            torch.full((3,), float(index)), torch.full((3,), 2.0 * index), num_unsupervised
        )
        for index in range(1, 5)
    ]


class ToyDataModule(DataModule):
    """A data module that serves the toy split to the test loop of a trainer."""

    def __init__(self, batch_size: int = 1) -> None:
        """Hold the settings of the test dataloader, over a source that is never read.

        Args:
            batch_size: The configured batch size. The batches of the split keep their size.
        """
        source = MagicMock(spec=DatasetSource)
        source.datasets = {}
        source.database = MagicMock(spec=BaseDatabase)
        source.database.serves_non_key_frames.return_value = False
        super().__init__(
            splitter=MagicMock(spec=SplitterInterface),
            sources={"toy": source},
            train_dataloader=None,
            validation_dataloader=None,
            test_dataloader=DataLoaderConfig(batch_size=batch_size),
            predict_dataloader=None,
            train_frame_sampling=None,
        )

    def prepare_data(self) -> None:
        """Prepare nothing, the split is built in memory."""

    def setup(self, stage: str | None = None) -> None:
        """Build nothing, the split is built with its dataloader.

        Args:
            stage: The Lightning stage, unused.
        """

    def test_dataloader(self) -> DataLoader:
        """Serve the batches of the toy split as they are.

        Returns:
            The dataloader.
        """
        return DataLoader(toy_split(), batch_size=None)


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


@dataclass(frozen=True)
class ErrorState:
    """The absolute errors the toy suite accumulated.

    Attributes:
        total: Their sum.
        count: How many elements they come from.
    """

    total: float
    count: int


class MeanError(Metric[ErrorState]):
    """The mean absolute error, and the number of elements it comes from."""

    def evaluate(self, state: ErrorState, stage: EvalStage) -> MetricReport:
        """Report the error of the whole split.

        Args:
            state: The accumulated errors.
            stage: The reporting stage, unused.

        Returns:
            ``error`` and ``count``.
        """
        report = MetricReport()
        report.record("error", state.total / state.count)
        report.record("count", state.count)
        return report


class ErrorSuite(MetricSuite[ErrorState]):
    """The toy metric suite: the mean absolute error of the predictions, under ``toy``."""

    prefix = "toy"
    headline_metrics = ("error",)

    def __init__(self, stages: tuple[str, ...]) -> None:
        """Start with no errors.

        Args:
            stages: The stages the suite reports at.
        """
        super().__init__(components=[MeanError(stages)])
        self.add_state("total", default=torch.zeros(()), dist_reduce_fx="sum")
        self.add_state("count", default=torch.zeros((), dtype=torch.long), dist_reduce_fx="sum")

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
        self.total += (eval_output.prediction - eval_output.target).abs().sum()
        self.count += eval_output.target.numel()

    def state_for(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter
    ) -> ErrorState:
        """Give the errors of the whole split, the only bucket of the suite.

        Args:
            metric_range: The range window, unused.
            metric_filter: The filter, unused.

        Returns:
            The accumulated errors.
        """
        return ErrorState(float(self.total), int(self.count))


class ToyEvalModel(ModuleBaseModel):
    """A model around the toy ``scale`` graph, with the toy suite.

    It records the resets of its deployment, and the decoding of the deployed outputs records
    whether it ran in inference mode.
    """

    #: The stages the metric suite of the model reports at.
    suite_stages: tuple[str, ...] = ("val", "test")

    def __init__(self, module: ScaleWithDropout, device: torch.device) -> None:
        """Hold the graph module in a model in eval mode, and start the records.

        Args:
            module: The ``scale`` graph's module.
            device: The device the model runs on.
        """
        super().__init__(
            log_dict_configs=LogDictConfigs(prog_bar=False),
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
            metric_suites=[ErrorSuite(self.suite_stages)],
        )
        self.module = module
        self.inference_modes: list[bool] = []
        self.num_resets = 0
        self.to(device)
        self.eval()

    def on_after_batch_transfer(self, batch: ToyEvalBatch, dataloader_idx: int) -> ToyEvalBatch:
        """Preprocess a collated batch, which the toy split needs nothing for.

        Args:
            batch: The collated batch.
            dataloader_idx: The Lightning dataloader index.

        Returns:
            The batch.
        """
        return batch

    def forward(self, multi_task_batch_inputs: ToyEvalBatch) -> _Outputs:
        """Scale the input.

        Args:
            multi_task_batch_inputs: The batch.

        Returns:
            ``y``.
        """
        return {"y": self.module(multi_task_batch_inputs.x)}

    def compute_metrics(
        self, multi_task_batch_inputs: ToyEvalBatch, outputs: _Outputs
    ) -> dict[str, Float32[torch.Tensor, ""]]:
        """Give the mean absolute error as the loss.

        Args:
            multi_task_batch_inputs: The batch.
            outputs: The outputs of ``forward()``.

        Returns:
            The loss.
        """
        return {"loss": (outputs["y"] - multi_task_batch_inputs.target).abs().mean()}

    def decode_outputs(
        self, multi_task_batch_inputs: ToyEvalBatch, outputs: _Outputs
    ) -> ToyPredictions:
        """Give ``y`` as the predictions.

        Args:
            multi_task_batch_inputs: The batch.
            outputs: The outputs of ``forward()``.

        Returns:
            The predictions.
        """
        return ToyPredictions(outputs["y"])

    def deployment_graphs(self) -> Sequence[DeploymentGraph] | None:
        """Declare the module as the ``scale`` graph on ``x -> y``.

        Returns:
            The graph.
        """
        return (
            DeploymentGraph("scale", module=self.module, input_names=("x",), output_names=("y",)),
        )

    def deployment_forward(
        self,
        multi_task_batch_inputs: ToyEvalBatch,
        executors: Mapping[str, GraphExecutor],
        device: torch.device,
    ) -> Mapping[str, GraphTensor]:
        """Run the ``scale`` graph on the batch's ``x``.

        Args:
            multi_task_batch_inputs: The preprocessed batch.
            executors: The ``scale`` executor.
            device: The run device, unused.

        Returns:
            The graph's ``y``.
        """
        return executors["scale"].run(x=multi_task_batch_inputs.x)

    def deployment_reset(self) -> None:
        """Count a reset of the deployment, which keeps no state."""
        self.num_resets += 1

    def decode_deployed_outputs(
        self, multi_task_batch_inputs: ToyEvalBatch, outputs: Mapping[str, GraphTensor]
    ) -> ToyPredictions:
        """Give the deployed ``y`` as the predictions.

        Args:
            multi_task_batch_inputs: The preprocessed batch.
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


class ValidationModel(ToyEvalModel):
    """A toy model whose metric suite reports at the validation stage only."""

    suite_stages = ("val",)


class UnscoredModel(ToyEvalModel):
    """A toy model whose metric suite reports at no stage."""

    suite_stages = ()
