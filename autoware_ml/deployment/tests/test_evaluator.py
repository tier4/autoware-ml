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

"""Unit tests for scoring a deployment in PyTorch and on TensorRT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass
from pathlib import Path
import tempfile
import unittest

from jaxtyping import Float32
import torch

from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.evaluation.evaluator import evaluate_tensorrt_deployment
from autoware_ml.deployment.graphs import (
    DeploymentDeclaration,
    DeploymentGraph,
    GraphExecutor,
    GraphTensor,
    run_deployment_in_torch,
)
from autoware_ml.deployment.tests.verification_fixtures import (
    ScaleWithDropout,
    build_scale_engine,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricKey, MetricReport

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")


@dataclass(frozen=True)
class _Batch:
    """One batch of the toy split, collated or preprocessed: the input and its target.

    Attributes:
        x: The input of the ``scale`` graph, one element per sample.
        target: What the graph should give: twice ``x``.
        num_padding: How many of the samples are padding slots.
    """

    x: Float32[torch.Tensor, " n"]
    target: Float32[torch.Tensor, " n"]
    num_padding: int = 0

    def to_device(self, device: torch.device) -> _Batch:
        """Move the batch.

        Args:
            device: Where the batch goes.

        Returns:
            The batch on ``device``.
        """
        return _Batch(self.x.to(device), self.target.to(device), self.num_padding)

    def num_real_samples(self) -> int:
        """Give the number of samples of the batch that are not padding slots.

        Returns:
            The length of ``x`` less the padding slots.
        """
        return self.x.shape[0] - self.num_padding


@dataclass(frozen=True)
class _EvalOutput:
    """The eval output of the toy model.

    Attributes:
        prediction: The deployed ``y``, None when the model does not map it.
        target: The target of the batch.
    """

    prediction: Float32[torch.Tensor, " n"] | None
    target: Float32[torch.Tensor, " n"]


class _ErrorRequirements:
    """What the toy suite needs from the eval output: the prediction."""

    def check_requirements(self, eval_output: _EvalOutput) -> Sequence[str]:
        """Name what the eval output fails to provide.

        Args:
            eval_output: The eval output of one batch.

        Returns:
            ``["prediction"]`` when it is missing, nothing otherwise.
        """
        return [] if eval_output.prediction is not None else ["prediction"]


class _ErrorSuite:
    """The toy metric suite: the mean absolute error of the predictions, under ``toy``."""

    prefix = "toy"
    headline_metrics = ("error",)

    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def requirements(self) -> _ErrorRequirements:
        """Give what the suite reads.

        Returns:
            The requirement of a prediction.
        """
        return _ErrorRequirements()

    def update(self, eval_output: _EvalOutput) -> None:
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


class _Model:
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

    def on_after_batch_transfer(self, batch: _Batch, dataloader_idx: int) -> _Batch:
        """Preprocess a collated batch, which the toy split needs nothing for.

        Args:
            batch: The collated batch.
            dataloader_idx: The Lightning dataloader index.

        Returns:
            The batch.
        """
        return batch

    def deployment_forward(
        self, batch: _Batch, executors: Mapping[str, GraphExecutor], device: torch.device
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
        self, batch: _Batch, outputs: Mapping[str, GraphTensor]
    ) -> _EvalOutput:
        """Pair the deployed ``y`` with the target.

        Args:
            batch: The preprocessed batch.
            outputs: The outputs of the deployed function.

        Returns:
            The eval output, without a prediction for a model built with
            ``maps_outputs=False``.
        """
        self.inference_modes.append(torch.is_inference_mode_enabled())
        return _EvalOutput(outputs["y"] if self.maps_outputs else None, batch.target)

    def clone_metrics(self, stage: EvalStage) -> list[_ErrorSuite]:
        """Give a fresh toy suite and record the stage it was asked for.

        Args:
            stage: The stage whose suites are copied.

        Returns:
            One empty suite.
        """
        self.cloned_stages.append(stage)
        return [_ErrorSuite()]


class _SequenceModel(_Model):
    """A model whose deployed function keeps a state: it adds to ``y`` the number of runs
    since the last reset, as a streaming model's output depends on the frames before it.
    """

    def __init__(self, module: ScaleWithDropout, device: torch.device) -> None:
        """Start with no run counted.

        Args:
            module: The ``scale`` graph's module, on ``device``.
            device: The device the model runs on.
        """
        super().__init__(module, device)
        self.num_runs_in_sequence = 0

    def deployment_forward(
        self, batch: _Batch, executors: Mapping[str, GraphExecutor], device: torch.device
    ) -> Mapping[str, GraphTensor]:
        """Run the ``scale`` graph and add the position of the run in its sequence.

        Args:
            batch: The preprocessed batch.
            executors: The ``scale`` executor.
            device: The run device, unused.

        Returns:
            The graph's ``y`` plus the number of runs since the last reset.
        """
        y = executors["scale"].run(x=batch.x)["y"] + self.num_runs_in_sequence
        self.num_runs_in_sequence += 1
        return {"y": y}

    def reset_deployment_state(self) -> None:
        """Start the sequence again."""
        self.num_runs_in_sequence = 0

    def deployment_declaration(self) -> DeploymentDeclaration:
        """Declare the ``scale`` graph, the deployed function and its reset.

        Returns:
            The declaration.
        """
        graphs = super().deployment_declaration().graphs
        return DeploymentDeclaration(graphs, self.deployment_forward, self.reset_deployment_state)


class _ModuleCopyRunner:
    """Stands in for the TensorRT runner on the CPU: the deployed function with its graph on
    a copy of the module taken at construction, as an engine is a copy taken at the export.
    """

    def __init__(self, model: _Model) -> None:
        """Declare the model's deployment and the copy the runner runs.

        Args:
            model: The model whose module is copied.
        """
        self.deployment = model.deployment_declaration()
        self.device = model.device
        graph = DeploymentGraph(
            "scale",
            module=copy.deepcopy(model.module).eval(),
            input_names=("x",),
            output_names=("y",),
        )
        self._exported = DeploymentDeclaration((graph,), model.deployment_forward)

    def run(self, batch: _Batch) -> dict[str, GraphTensor]:
        """Run the deployed function on the copy.

        Args:
            batch: The preprocessed batch.

        Returns:
            The outputs by name.
        """
        return run_deployment_in_torch(self._exported, batch, self.device)


def _split(num_padding: int) -> list[_Batch]:
    """Build the toy split: four batches of three samples, ``x`` from 1 to 4, targets 2x.

    Args:
        num_padding: How many samples of each batch are padding slots.

    Returns:
        The batches.
    """
    return [
        _Batch(torch.full((3,), float(index)), torch.full((3,), 2.0 * index), num_padding)
        for index in range(1, 5)
    ]


_ERROR = MetricKey(name="error", prefix="toy")


class TestEvaluateDeploymentOnCPU(unittest.TestCase):
    """The deployed function is scored on both backends, one pass of the split each."""

    def setUp(self) -> None:
        """Build the toy model, its stand-in runner and the split."""
        self.module = ScaleWithDropout()
        self.model = _Model(self.module, torch.device("cpu"))
        self.runner = _ModuleCopyRunner(self.model)
        self.batches = _split(num_padding=0)

    def test_both_backends_score_the_whole_split_in_eval_and_inference_mode(self) -> None:
        """Test that the split is scored on both backends, in eval and inference mode.

        Input: the module left in training mode, where its dropout would break the PyTorch
            run, and four batches of three samples.
        Expected: the PyTorch result then the TensorRT result, both on 12 test samples with
            no error against the targets, ``error`` as headline and a positive latency; the
            module ends in eval mode and every eval output was built in inference mode.
        Check: the backends, splits, sample counts, metrics, headline keys and latencies of
            the results, the module's mode and the recorded inference modes.
        """
        self.module.train()
        results = evaluate_tensorrt_deployment(
            self.model, self.runner, self.batches, EvalStage.TEST, num_samples=-1, num_warmup=0
        )
        self.assertFalse(self.module.training)
        self.assertEqual(self.model.inference_modes, [True] * 8)
        self.assertEqual([result.backend for result in results], ["pytorch", "tensorrt"])
        for result in results:
            with self.subTest(backend=result.backend):
                self.assertEqual((result.split, result.num_samples), ("test", 12))
                self.assertEqual(
                    result.log_dict(),
                    {
                        f"test/{result.backend}/toy/error": 0.0,
                        f"test/{result.backend}/toy/count": 12.0,
                    },
                )
                self.assertEqual(result.headline_keys, (_ERROR,))
                self.assertGreater(result.latency.min, 0.0)

    def test_each_backend_is_scored_on_its_own_outputs(self) -> None:
        """Test that the two results come from the two backends, not from one of them twice.

        Input: the runner's copy with scale 2, the module's scale then set to 3, and targets
            of twice the input.
        Expected: the TensorRT result has no error; the PyTorch result has the mean of
            ``x``, 2.5, as error.
        Check: the ``toy/error`` of both results.
        """
        with torch.no_grad():
            self.module.scale.fill_(3.0)
        pytorch, tensorrt = evaluate_tensorrt_deployment(
            self.model, self.runner, self.batches, EvalStage.TEST, num_samples=-1, num_warmup=0
        )
        self.assertAlmostEqual(pytorch.metrics.metric_value(_ERROR), 2.5, places=5)
        self.assertAlmostEqual(tensorrt.metrics.metric_value(_ERROR), 0.0, places=5)

    def test_the_sample_limit_stops_after_the_batch_that_reaches_it(self) -> None:
        """Test that ``num_samples`` is checked per batch and the stage names the split.

        Input: four batches of three samples, a limit of four samples, the validation stage.
        Expected: two batches are scored, six samples, under the ``val`` split, with the
            suites of the validation stage.
        Check: the sample count and split of both results, the scored element count and the
            stages the model was asked for.
        """
        results = evaluate_tensorrt_deployment(
            self.model, self.runner, self.batches, EvalStage.VAL, num_samples=4, num_warmup=0
        )
        for result in results:
            self.assertEqual((result.split, result.num_samples), ("val", 6))
            self.assertEqual(
                result.metrics.metric_value(MetricKey(name="count", prefix="toy")), 6.0
            )
        self.assertEqual(self.model.cloned_stages, [EvalStage.VAL, EvalStage.VAL])

    def test_padding_slots_are_not_counted_as_samples(self) -> None:
        """Test that the sample count and the sample limit leave the padding slots out.

        Input: four batches of three samples of which one is a padding slot, without a limit
            and with a limit of four samples.
        Expected: eight samples over the whole split; two batches, four samples, under the
            limit, where counting the padding would score six.
        Check: the sample count of both results, for each limit.
        """
        batches = _split(num_padding=1)
        for num_samples, expected in ((-1, 8), (4, 4)):
            with self.subTest(num_samples=num_samples):
                results = evaluate_tensorrt_deployment(
                    self.model, self.runner, batches, EvalStage.TEST, num_samples, num_warmup=0
                )
                self.assertEqual([result.num_samples for result in results], [expected] * 2)

    def test_warm_up_runs_are_not_scored(self) -> None:
        """Test that each backend warms up on the first batch without scoring those runs.

        Input: four batches, two warm-up runs.
        Expected: the deployed function runs 2 x (2 + 4) times and each backend scores 12
            elements.
        Check: the run count of the deployed function and ``toy/count`` of both results.
        """
        results = evaluate_tensorrt_deployment(
            self.model, self.runner, self.batches, EvalStage.TEST, num_samples=-1, num_warmup=2
        )
        self.assertEqual(self.model.num_runs, 12)
        count = MetricKey(name="count", prefix="toy")
        self.assertEqual([result.metrics.metric_value(count) for result in results], [12.0, 12.0])

    def test_each_backend_runs_the_split_as_a_sequence_of_its_own(self) -> None:
        """Test that a backend continues neither its warm-up runs nor the other backend.

        Input: a model that adds to ``y`` the position of the run in its sequence, four
            batches, two warm-up runs.
        Expected: each backend scores the positions 0 to 3, a mean error of 1.5.
        Check: the ``toy/error`` of both results.
        """
        model = _SequenceModel(self.module, torch.device("cpu"))
        results = evaluate_tensorrt_deployment(
            model, _ModuleCopyRunner(model), self.batches, EvalStage.TEST, -1, num_warmup=2
        )
        self.assertEqual([result.metrics.metric_value(_ERROR) for result in results], [1.5, 1.5])

    def test_a_split_without_samples_is_refused(self) -> None:
        """Test that an evaluation that scored nothing raises instead of reporting nothing.

        Input: an empty dataloader, and four batches with a limit of zero samples.
        Expected: ValueError that says no sample was scored, both times.
        Check: the error message.
        """
        for batches, num_samples in (([], -1), (self.batches, 0)):
            with self.subTest(num_samples=num_samples):
                with self.assertRaisesRegex(ValueError, "scored no sample"):
                    evaluate_tensorrt_deployment(
                        self.model, self.runner, batches, EvalStage.TEST, num_samples, 0
                    )

    def test_an_eval_output_without_a_required_part_names_the_model(self) -> None:
        """Test that a model whose deployed eval output lacks what a suite reads is named.

        Input: a model that maps no prediction, and the toy suite, which needs one.
        Expected: ValueError naming the suite, the missing part and the model's
            ``build_deployed_eval_output``.
        Check: the error message.
        """
        model = _Model(self.module, torch.device("cpu"), maps_outputs=False)
        with self.assertRaisesRegex(
            ValueError,
            r"'_ErrorSuite' needs \['prediction'\], not produced by "
            r"_Model\.build_deployed_eval_output",
        ):
            evaluate_tensorrt_deployment(
                model, _ModuleCopyRunner(model), self.batches, EvalStage.TEST, -1, 0
            )


@REQUIRES_CUDA
class TestEvaluateTensorRTDeployment(unittest.TestCase):
    """The evaluation runs the real engines end to end."""

    def test_the_engine_and_the_module_are_each_scored_on_their_own_outputs(self) -> None:
        """Test that the TensorRT result comes from the engine and the PyTorch one from the
        module, in eval mode.

        Input: the engine exported with scale 2, the module's scale then set to 3 and the
            module left in training mode, four batches of three samples.
        Expected: both results on 12 samples; the TensorRT result has no error, the PyTorch
            result the mean of ``x``, 2.5; the module ends in eval mode.
        Check: the sample counts, the ``toy/error`` of both results and the module's mode.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        module = ScaleWithDropout()
        build_scale_engine(module, Path(directory.name))
        model = _Model(module, torch.device("cuda"))
        runner = TensorRTDeploymentRunner(
            model.deployment_declaration(), directory.name, model.device
        )
        with torch.no_grad():
            module.scale.fill_(3.0)
        module.train()
        pytorch, tensorrt = evaluate_tensorrt_deployment(
            model, runner, _split(num_padding=0), EvalStage.TEST, num_samples=-1, num_warmup=1
        )
        self.assertFalse(module.training)
        self.assertEqual((pytorch.num_samples, tensorrt.num_samples), (12, 12))
        self.assertAlmostEqual(pytorch.metrics.metric_value(_ERROR), 2.5, places=5)
        self.assertAlmostEqual(tensorrt.metrics.metric_value(_ERROR), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
