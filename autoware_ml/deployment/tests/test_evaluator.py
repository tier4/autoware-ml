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

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

import torch

from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.evaluation.evaluator import (
    evaluate_predictions,
    evaluate_tensorrt_deployment,
)
from autoware_ml.deployment.evaluation.report import EvaluationBackend, EvaluationResult
from autoware_ml.deployment.graphs import torch_deployment_run
from autoware_ml.deployment.tests.evaluation_fixtures import (
    ScaleWithDropout,
    ToyEvalModel,
    UnscoredModel,
    ValidationModel,
    build_scale_engine,
    toy_split,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricKey

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")

_ERROR = MetricKey(name="error", prefix="toy")
_COUNT = MetricKey(name="count", prefix="toy")
_TORCH = EvaluationBackend.DEPLOYED_TORCH
_TENSORRT = EvaluationBackend.TENSORRT

_REPORT_LOGGER = "autoware_ml.deployment.evaluation.report"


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
        exported = ToyEvalModel(copy.deepcopy(model.module), model.device)
        self.run = torch_deployment_run(exported.deployment_declaration(), model.device)


class TestEvaluatePredictions(unittest.TestCase):
    """Every backend is scored on its own predictions, one pass of the split each."""

    def setUp(self) -> None:
        """Build the toy model, the split, and two backends whose runs and resets are recorded."""
        self.model = ToyEvalModel(ScaleWithDropout(), torch.device("cpu"))
        self.batches = toy_split()
        self.backends = MagicMock()
        self.backends.exact.side_effect = lambda batch: {"y": 2 * batch.x}
        self.backends.off.side_effect = lambda batch: {"y": 3 * batch.x}

    def _evaluate(self, **changes: object) -> list[EvaluationResult]:
        """Score both backends on the whole split at the test stage.

        Args:
            **changes: The arguments of ``evaluate_predictions()`` the test gives itself.

        Returns:
            One result per backend.
        """
        arguments = {
            "model": self.model,
            "runs": {_TORCH: self.backends.exact, _TENSORRT: self.backends.off},
            "reset": self.backends.reset,
            "dataloader": self.batches,
            "stage": EvalStage.TEST,
            "num_samples": -1,
        }
        return evaluate_predictions(**(arguments | changes))

    def _events(self) -> list[str]:
        """Give the runs and the resets so far, in order.

        Returns:
            ``exact`` or ``off`` per run and ``reset`` per reset.
        """
        return [call[0] for call in self.backends.mock_calls]

    def test_each_backend_gets_a_result_of_its_own_predictions(self) -> None:
        """Test that the results come in the order of the backends, each from its own runs.

        Input: a backend that predicts ``2x`` and one that predicts ``3x``, four batches of
            three samples with targets ``2x``.
        Expected: one result per backend on 12 test samples; the first has no error, the
            second the mean of ``x``, 2.5; ``error`` is the headline.
        Check: the backends, splits, sample counts, log names, errors and headline keys.
        """
        results = self._evaluate()
        self.assertEqual([result.backend for result in results], [_TORCH, _TENSORRT])
        for result, error in zip(results, (0.0, 2.5), strict=True):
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

        Input: the four batches of the split.
        Expected: per backend a reset, its four runs, and a reset.
        Check: the recorded runs and resets.
        """
        self._evaluate()
        self.assertEqual(
            self._events(), ["reset", *["exact"] * 4, "reset", "reset", *["off"] * 4, "reset"]
        )

    def test_a_backend_that_raises_is_reset(self) -> None:
        """Test that the state of a backend is dropped when one of its runs raises.

        Input: a backend that raises on its second run.
        Expected: the error is raised, and a reset follows the run that failed.
        Check: the raised error and the recorded runs and resets.
        """
        self.backends.exact.side_effect = [
            {"y": self.batches[0].x},
            RuntimeError("the backend failed"),
        ]
        with self.assertRaisesRegex(RuntimeError, "the backend failed"):
            self._evaluate()
        self.assertEqual(self._events(), ["reset", "exact", "exact", "reset"])

    def test_backends_scored_on_different_samples_are_refused(self) -> None:
        """Test that a comparison of backends that did not score the same samples raises.

        Input: a dataloader that gives four batches on the first pass and three on the
            second, of three samples each.
        Expected: ValueError naming both backends with their sample counts, 12 and 9.
        Check: the error message.
        """
        batches = MagicMock()
        batches.__iter__.side_effect = [iter(self.batches), iter(self.batches[:3])]
        with self.assertRaisesRegex(
            ValueError, r"scored 12 sample\(s\) on deployed_torch and 9 on tensorrt"
        ):
            self._evaluate(dataloader=batches)

    def test_a_model_in_training_mode_is_refused(self) -> None:
        """Test that a model that would preprocess the batches as in training raises.

        Input: the toy model in training mode.
        Expected: ValueError naming the model, before any backend runs.
        Check: the error message and that no run or reset was recorded.
        """
        self.model.train()
        with self.assertRaisesRegex(ValueError, "ToyEvalModel is in training mode"):
            self._evaluate()
        self.assertEqual(self._events(), [])

    def test_the_sample_limit_stops_after_the_batch_that_reaches_it(self) -> None:
        """Test that ``num_samples`` is checked per batch and the stage names the split.

        Input: four batches of three samples, a limit of four samples, the validation stage
            and a model whose suite reports at that stage only.
        Expected: two batches are scored, six samples, under the ``val`` split.
        Check: the sample count, the split and the scored element count, for both backends.
        """
        model = ValidationModel(ScaleWithDropout(), torch.device("cpu"))
        for result in self._evaluate(model=model, stage=EvalStage.VAL, num_samples=4):
            self.assertEqual((result.split, result.num_samples), (EvalStage.VAL, 6))
            self.assertEqual(result.metrics.metric_value(_COUNT), 6.0)

    def test_unsupervised_samples_are_not_counted(self) -> None:
        """Test that the sample count and the limit leave out the samples that are not scored.

        Input: four batches of three samples of which one is a padding slot or a frame
            between key frames, without a limit and with a limit of four samples.
        Expected: eight samples over the whole split; two batches, four samples, under the
            limit, where counting every sample would stop at six.
        Check: the sample count of both results, for each limit.
        """
        batches = toy_split(num_unsupervised=1)
        for num_samples, expected in ((-1, 8), (4, 4)):
            with self.subTest(num_samples=num_samples):
                results = self._evaluate(dataloader=batches, num_samples=num_samples)
                self.assertEqual([result.num_samples for result in results], [expected] * 2)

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
            ("no key frame", toy_split(num_unsupervised=3), -1, _TORCH),
            ("iterated once", iter(self.batches), -1, _TENSORRT),
        ):
            with self.subTest(split=name):
                with self.assertRaisesRegex(ValueError, f"scored no sample on {backend.value}"):
                    self._evaluate(dataloader=batches, num_samples=num_samples)

    def test_a_model_without_a_suite_for_the_stage_is_refused(self) -> None:
        """Test that an evaluation without a metric suite raises instead of reporting nothing.

        Input: a model that has no suite for the validation stage.
        Expected: ValueError naming the model and the stage, before any backend runs.
        Check: the error message and that no run or reset was recorded.
        """
        model = UnscoredModel(ScaleWithDropout(), torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "UnscoredModel has no metric suite .* at val"):
            self._evaluate(model=model, stage=EvalStage.VAL)
        self.assertEqual(self._events(), [])

    def test_an_eval_output_without_a_required_part_names_the_model(self) -> None:
        """Test that a model whose eval output lacks what a suite reads is named.

        Input: a backend that predicts ``y`` and a second one whose predictions carry none,
            and the toy suite, which needs it.
        Expected: ValueError naming the suite, the missing part and the model.
        Check: the error message.
        """
        self.backends.off.side_effect = lambda batch: {"y": None}
        with self.assertRaisesRegex(
            ValueError,
            r"'ErrorSuite' needs \['prediction'\], found neither in the predictions of "
            r"ToyEvalModel nor in the batch\.",
        ):
            self._evaluate()


class TestEvaluateDeploymentOnCPU(unittest.TestCase):
    """The deployed function is scored with its graphs on the module and on the runner."""

    def setUp(self) -> None:
        """Build the toy model, its stand-in runner and the split."""
        self.module = ScaleWithDropout()
        self.model = ToyEvalModel(self.module, torch.device("cpu"))
        self.runner = _ModuleCopyRunner(self.model)
        self.batches = toy_split()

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
            model, _ModuleCopyRunner(model), self.batches, EvalStage.VAL, num_samples=4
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
            model, runner, toy_split(), EvalStage.TEST, num_samples=-1
        )
        self.assertFalse(module.training)
        self.assertEqual((deployed_torch.num_samples, tensorrt.num_samples), (12, 12))
        self.assertAlmostEqual(deployed_torch.metrics.metric_value(_ERROR), 2.5, places=5)
        self.assertAlmostEqual(tensorrt.metrics.metric_value(_ERROR), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
