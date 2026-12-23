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

"""Unit tests for scoring the predictions of the backends of an export."""

from __future__ import annotations

from collections.abc import Iterator
import copy
from pathlib import Path
import tempfile
import unittest

import torch

from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.evaluation.evaluator import (
    evaluate_predictions,
    evaluate_tensorrt_deployment,
)
from autoware_ml.deployment.evaluation.report import EvaluationBackend
from autoware_ml.deployment.graphs import (
    DeploymentDeclaration,
    DeploymentGraph,
    GraphTensor,
    run_deployment_in_torch,
)
from autoware_ml.deployment.tests.evaluation_fixtures import (
    ScaleWithDropout,
    ToyEvalBatch,
    ToyEvalModel,
    ToyPredictions,
    UnscoredModel,
    ValidationModel,
    build_scale_engine,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricKey

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")

_ERROR = MetricKey(name="error", prefix="toy")
_COUNT = MetricKey(name="count", prefix="toy")
_TORCH = EvaluationBackend.DEPLOYED_TORCH
_TENSORRT = EvaluationBackend.TENSORRT

_REPORT_LOGGER = "autoware_ml.deployment.evaluation.report"


class _SequencePredictor:
    """A backend that keeps a state: it predicts ``scale * x`` plus the number of runs since
    its last reset, as a streaming model's output depends on the frames before it.

    It records its runs and resets in ``events``, and raises on the run ``fails_at``.
    """

    def __init__(self, scale: float, events: list[str], fails_at: int = -1) -> None:
        """Start a sequence.

        Args:
            scale: What ``x`` is multiplied with.
            events: Where every run and reset is recorded, shared with the other backends.
            fails_at: The position in the sequence at which a run raises, -1 for never.
        """
        self.scale = scale
        self.events = events
        self.fails_at = fails_at
        self.num_runs_in_sequence = 0

    def predict(self, batch: ToyEvalBatch) -> ToyPredictions:
        """Predict one batch and count the run.

        Args:
            batch: The preprocessed batch.

        Returns:
            ``scale * x`` plus the position of the run in its sequence.

        Raises:
            RuntimeError: On the run ``fails_at``.
        """
        if self.num_runs_in_sequence == self.fails_at:
            raise RuntimeError("the backend failed")
        self.events.append(f"run {self.scale}")
        y = self.scale * batch.x + self.num_runs_in_sequence
        self.num_runs_in_sequence += 1
        return ToyPredictions(y)

    def reset(self) -> None:
        """Start the sequence again."""
        self.events.append("reset")
        self.num_runs_in_sequence = 0


class _ShrinkingSplit:
    """A dataloader that gives one batch less each time it is iterated."""

    def __init__(self, batches: list[ToyEvalBatch]) -> None:
        """Hold the batches of the first pass.

        Args:
            batches: The batches.
        """
        self.batches = batches
        self.num_passes = 0

    def __iter__(self) -> Iterator[ToyEvalBatch]:
        """Give the batches, less one per earlier pass.

        Returns:
            The batches of this pass.
        """
        batches = self.batches[: len(self.batches) - self.num_passes]
        self.num_passes += 1
        return iter(batches)


class _ModuleCopyRunner:
    """Stands in for the TensorRT runner on the CPU: the deployed function with its graph on
    a copy of the module taken at construction, as an engine is a copy taken at the export.
    """

    def __init__(self, model: ToyEvalModel) -> None:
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

    def run(self, batch: ToyEvalBatch) -> dict[str, GraphTensor]:
        """Run the deployed function on the copy.

        Args:
            batch: The preprocessed batch.

        Returns:
            The outputs by name.
        """
        return run_deployment_in_torch(self._exported, batch, self.device)


def _split(num_unsupervised: int) -> list[ToyEvalBatch]:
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


class TestEvaluatePredictions(unittest.TestCase):
    """Every backend is scored on its own predictions, one pass of the split each."""

    def setUp(self) -> None:
        """Build the toy model, the split and two backends that share a record of events."""
        self.model = ToyEvalModel(ScaleWithDropout(), torch.device("cpu"))
        self.batches = _split(num_unsupervised=0)
        self.events: list[str] = []
        self.exact = _SequencePredictor(2.0, self.events)
        self.off = _SequencePredictor(3.0, self.events)

    def _reset(self) -> None:
        """Reset both backends, as the reset of a deployment does."""
        self.exact.reset()
        self.off.reset()

    def test_each_backend_gets_a_result_of_its_own_predictions(self) -> None:
        """Test that the results come in the order of the backends, each from its own runs.

        Input: a backend that predicts ``2x + position`` and one that predicts
            ``3x + position``, four batches of three samples with targets ``2x``.
        Expected: one result per backend on 12 test samples; the mean error is the mean
            position, 1.5, for the first and 1.5 plus the mean ``x``, 2.5, for the second;
            ``error`` is the headline.
        Check: the backends, splits, sample counts, log names, errors and headline keys.
        """
        results = evaluate_predictions(
            self.model,
            {_TORCH: self.exact.predict, _TENSORRT: self.off.predict},
            self._reset,
            self.batches,
            EvalStage.TEST,
            num_samples=-1,
        )
        self.assertEqual([result.backend for result in results], [_TORCH, _TENSORRT])
        for result, error in zip(results, (1.5, 4.0), strict=True):
            with self.subTest(backend=result.backend):
                self.assertEqual((result.split, result.num_samples), (EvalStage.TEST, 12))
                self.assertEqual(
                    result.log_dict(),
                    {
                        f"test/{result.backend.value}/toy/error": error,
                        f"test/{result.backend.value}/toy/count": 12.0,
                    },
                )
                self.assertEqual(result.headline_keys, (_ERROR,))

    def test_each_backend_runs_between_two_resets(self) -> None:
        """Test that a backend starts from a reset and leaves none of its state behind.

        Input: two backends that record their runs and resets, two batches.
        Expected: per backend a reset of both, its two runs, and a reset of both.
        Check: the recorded events.
        """
        evaluate_predictions(
            self.model,
            {_TORCH: self.exact.predict, _TENSORRT: self.off.predict},
            self._reset,
            self.batches[:2],
            EvalStage.TEST,
            num_samples=-1,
        )
        resets = ["reset", "reset"]
        self.assertEqual(
            self.events,
            resets + ["run 2.0"] * 2 + resets + resets + ["run 3.0"] * 2 + resets,
        )

    def test_a_backend_that_raises_is_reset(self) -> None:
        """Test that the state of a backend is dropped when one of its runs raises.

        Input: a backend that raises on its second run.
        Expected: the error is raised, and the last event is a reset after the one run.
        Check: the raised error and the recorded events.
        """
        failing = _SequencePredictor(2.0, self.events, fails_at=1)
        with self.assertRaisesRegex(RuntimeError, "the backend failed"):
            evaluate_predictions(
                self.model,
                {_TORCH: failing.predict},
                failing.reset,
                self.batches,
                EvalStage.TEST,
                num_samples=-1,
            )
        self.assertEqual(self.events, ["reset", "run 2.0", "reset"])
        self.assertEqual(failing.num_runs_in_sequence, 0)

    def test_backends_scored_on_different_samples_are_refused(self) -> None:
        """Test that a comparison of backends that did not score the same samples raises.

        Input: a dataloader that gives four batches on the first pass and three on the
            second, of three samples each.
        Expected: ValueError naming both backends with their sample counts, 12 and 9.
        Check: the error message.
        """
        with self.assertRaisesRegex(
            ValueError, r"scored 12 sample\(s\) on deployed_torch and 9 on tensorrt"
        ):
            evaluate_predictions(
                self.model,
                {_TORCH: self.exact.predict, _TENSORRT: self.off.predict},
                self._reset,
                _ShrinkingSplit(self.batches),
                EvalStage.TEST,
                num_samples=-1,
            )

    def test_a_model_in_training_mode_is_refused(self) -> None:
        """Test that a model that would preprocess the batches as in training raises.

        Input: the toy model in training mode.
        Expected: ValueError naming the model, before any backend runs.
        Check: the error message and that no event was recorded.
        """
        self.model.train()
        with self.assertRaisesRegex(ValueError, "ToyEvalModel is in training mode"):
            evaluate_predictions(
                self.model,
                {_TORCH: self.exact.predict},
                self._reset,
                self.batches,
                EvalStage.TEST,
                num_samples=-1,
            )
        self.assertEqual(self.events, [])

    def test_the_sample_limit_stops_after_the_batch_that_reaches_it(self) -> None:
        """Test that ``num_samples`` is checked per batch and the stage names the split.

        Input: four batches of three samples, a limit of four samples, the validation stage
            and a model whose suite reports at that stage only.
        Expected: two batches are scored, six samples, under the ``val`` split.
        Check: the sample count, the split and the scored element count.
        """
        (result,) = evaluate_predictions(
            ValidationModel(ScaleWithDropout(), torch.device("cpu")),
            {_TORCH: self.exact.predict},
            self._reset,
            self.batches,
            EvalStage.VAL,
            num_samples=4,
        )
        self.assertEqual((result.split, result.num_samples), (EvalStage.VAL, 6))
        self.assertEqual(result.metrics.metric_value(_COUNT), 6.0)

    def test_unsupervised_samples_are_not_counted(self) -> None:
        """Test that the sample count and the limit leave out the samples that are not scored.

        Input: four batches of three samples of which one is a padding slot or a frame
            between key frames, without a limit and with a limit of four samples.
        Expected: eight samples over the whole split; two batches, four samples, under the
            limit, where counting every sample would stop at six.
        Check: the sample count of the result, for each limit.
        """
        batches = _split(num_unsupervised=1)
        for num_samples, expected in ((-1, 8), (4, 4)):
            with self.subTest(num_samples=num_samples):
                (result,) = evaluate_predictions(
                    self.model,
                    {_TORCH: self.exact.predict},
                    self._reset,
                    batches,
                    EvalStage.TEST,
                    num_samples,
                )
                self.assertEqual(result.num_samples, expected)

    def test_a_split_without_samples_is_refused(self) -> None:
        """Test that an evaluation that scored nothing raises instead of reporting nothing.

        Input: two backends, and an empty dataloader, four batches with a limit of zero
            samples, four batches whose samples are all padding slots or frames between key
            frames, and an iterator over four batches, which gives none on the second pass.
        Expected: ValueError that says on which backend no sample was scored: the second one
            for the iterator, the first one otherwise.
        Check: the error message.
        """
        for name, batches, num_samples, backend in (
            ("empty", [], -1, _TORCH),
            ("limit of zero", self.batches, 0, _TORCH),
            ("no key frame", _split(num_unsupervised=3), -1, _TORCH),
            ("iterated once", iter(self.batches), -1, _TENSORRT),
        ):
            with self.subTest(split=name):
                with self.assertRaisesRegex(ValueError, f"scored no sample on {backend.value}"):
                    evaluate_predictions(
                        self.model,
                        {_TORCH: self.exact.predict, _TENSORRT: self.off.predict},
                        self._reset,
                        batches,
                        EvalStage.TEST,
                        num_samples,
                    )

    def test_a_model_without_a_suite_for_the_stage_is_refused(self) -> None:
        """Test that an evaluation without a metric suite raises instead of reporting nothing.

        Input: a model that has no suite for the validation stage.
        Expected: ValueError naming the model and the stage, before any backend runs.
        Check: the error message and that no event was recorded.
        """
        model = UnscoredModel(ScaleWithDropout(), torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "UnscoredModel has no metric suite .* at val"):
            evaluate_predictions(
                model,
                {_TORCH: self.exact.predict},
                self._reset,
                self.batches,
                EvalStage.VAL,
                num_samples=-1,
            )
        self.assertEqual(self.events, [])

    def test_an_eval_output_without_a_required_part_names_the_model(self) -> None:
        """Test that a model whose eval output lacks what a suite reads is named.

        Input: a backend that predicts ``y`` and a second one whose predictions carry none,
            and the toy suite, which needs it.
        Expected: ValueError naming the suite, the missing part and the model.
        Check: the error message.
        """

        def predict_nothing(batch: ToyEvalBatch) -> ToyPredictions:
            """Give predictions without ``y``.

            Args:
                batch: The preprocessed batch, unused.

            Returns:
                The empty predictions.
            """
            return ToyPredictions(None)

        with self.assertRaisesRegex(
            ValueError,
            r"'ErrorSuite' needs \['prediction'\], found neither in the predictions of "
            r"ToyEvalModel nor in the batch\.",
        ):
            evaluate_predictions(
                self.model,
                {_TORCH: self.exact.predict, _TENSORRT: predict_nothing},
                self._reset,
                self.batches,
                EvalStage.TEST,
                num_samples=-1,
            )


class TestEvaluateDeploymentOnCPU(unittest.TestCase):
    """The deployed function is scored with its graphs on the module and on the runner."""

    def setUp(self) -> None:
        """Build the toy model, its stand-in runner and the split."""
        self.module = ScaleWithDropout()
        self.model = ToyEvalModel(self.module, torch.device("cpu"))
        self.runner = _ModuleCopyRunner(self.model)
        self.batches = _split(num_unsupervised=0)

    def test_both_backends_decode_the_split_in_eval_and_inference_mode(self) -> None:
        """Test that the split is scored on both backends, in eval and inference mode.

        Input: the module left in training mode, where its dropout would break the PyTorch
            run, and four batches of three samples.
        Expected: the result of the graphs in PyTorch, then the TensorRT result, both on 12
            samples with no error against the targets; the module ends in eval mode, every
            batch was decoded in inference mode, the deployment was reset before and after
            each backend, and the headline metric is logged with one column per backend.
        Check: the backends, sample counts and errors of the results, the module's mode, the
            recorded inference modes, the number of resets and the logged comparison.
        """
        self.module.train()
        with self.assertLogs(_REPORT_LOGGER, level="INFO") as logs:
            results = evaluate_tensorrt_deployment(
                self.model, self.runner, self.batches, EvalStage.TEST, num_samples=-1
            )
        self.assertRegex(
            "\n".join(logs.output),
            r"deployed_torch +tensorrt\n.*toy/error +0\.0000 +0\.0000",
        )
        self.assertEqual(self.model.num_resets, 4)
        self.assertFalse(self.module.training)
        self.assertEqual(self.model.inference_modes, [True] * 8)
        self.assertEqual([result.backend for result in results], [_TORCH, _TENSORRT])
        self.assertEqual([result.num_samples for result in results], [12, 12])
        self.assertEqual([result.metrics.metric_value(_ERROR) for result in results], [0.0, 0.0])

    def test_the_stage_and_the_sample_limit_hold_for_both_backends(self) -> None:
        """Test that the two backends are scored at the asked stage, up to the limit.

        Input: four batches of three samples, a limit of four samples, the validation stage
            and a model whose suite reports at that stage only.
        Expected: both backends score two batches, six samples, under the ``val`` split.
        Check: the split and the sample count of both results.
        """
        model = ValidationModel(self.module, torch.device("cpu"))
        results = evaluate_tensorrt_deployment(
            model, self.runner, self.batches, EvalStage.VAL, num_samples=4
        )
        self.assertEqual(
            [(result.split, result.num_samples) for result in results], [(EvalStage.VAL, 6)] * 2
        )

    def test_each_backend_is_scored_on_its_own_outputs(self) -> None:
        """Test that the two results come from the two backends, not from one of them twice.

        Input: the runner's copy with scale 2, the module's scale then set to 3, and targets
            of twice the input.
        Expected: the TensorRT result has no error; the result of the module has the mean
            of ``x``, 2.5, as error.
        Check: the ``toy/error`` of both results.
        """
        with torch.no_grad():
            self.module.scale.fill_(3.0)
        deployed_torch, tensorrt = evaluate_tensorrt_deployment(
            self.model, self.runner, self.batches, EvalStage.TEST, num_samples=-1
        )
        self.assertAlmostEqual(deployed_torch.metrics.metric_value(_ERROR), 2.5, places=5)
        self.assertAlmostEqual(tensorrt.metrics.metric_value(_ERROR), 0.0, places=5)


@REQUIRES_CUDA
class TestEvaluateTensorRTDeployment(unittest.TestCase):
    """The evaluation runs the real engines end to end."""

    def test_the_engine_and_the_module_are_each_scored_on_their_own_outputs(self) -> None:
        """Test that the TensorRT result comes from the engine and the other from the module.

        Input: the engine exported with scale 2, the module's scale then set to 3 and the
            module left in training mode, four batches of three samples.
        Expected: both results on 12 samples; the TensorRT result has no error, the result
            of the module the mean of ``x``, 2.5; the module ends in eval mode.
        Check: the sample counts, the ``toy/error`` of both results and the module's mode.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        module = ScaleWithDropout()
        build_scale_engine(module, Path(directory.name))
        model = ToyEvalModel(module, torch.device("cuda"))
        runner = TensorRTDeploymentRunner(
            model.deployment_declaration(), directory.name, model.device
        )
        with torch.no_grad():
            module.scale.fill_(3.0)
        module.train()
        deployed_torch, tensorrt = evaluate_tensorrt_deployment(
            model, runner, _split(num_unsupervised=0), EvalStage.TEST, num_samples=-1
        )
        self.assertFalse(module.training)
        self.assertEqual((deployed_torch.num_samples, tensorrt.num_samples), (12, 12))
        self.assertAlmostEqual(deployed_torch.metrics.metric_value(_ERROR), 2.5, places=5)
        self.assertAlmostEqual(tensorrt.metrics.metric_value(_ERROR), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
