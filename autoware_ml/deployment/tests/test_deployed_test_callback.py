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

"""Unit tests for a test run that scores the deployed function of a model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import ANY, MagicMock, patch

import lightning as L
from omegaconf import OmegaConf
from pydantic import ValidationError
import torch
from torch.utils.data import DataLoader

from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.evaluation import deployed_test_callback
from autoware_ml.deployment.evaluation.deployed_test_callback import (
    DeployedTest,
    DeployedTestConfig,
)
from autoware_ml.deployment.evaluation.evaluator import evaluate_tensorrt_deployment
from autoware_ml.deployment.evaluation.report import EvaluationBackend
from autoware_ml.deployment.graphs import DeploymentGraph, GraphExecutor, GraphTensor
from autoware_ml.deployment.tests.evaluation_fixtures import (
    ScaleWithDropout,
    ToyEvalBatch,
    ToyEvalModel,
    ValidationModel,
    build_scale_engine,
    toy_split,
)
from autoware_ml.metrics.base import EvalStage

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")

_CPU = torch.device("cpu")
_IN_TORCH = DeployedTestConfig(backend=EvaluationBackend.DEPLOYED_TORCH)


class _PositionModel(ToyEvalModel):
    """A toy model whose deployed function adds its position in the sequence to ``y``.

    Its predictions depend on the runs since the last reset, as those of a streaming model do.
    """

    def __init__(self, module: ScaleWithDropout, device: torch.device) -> None:
        """Start a sequence.

        Args:
            module: The ``scale`` graph's module.
            device: The device the model runs on.
        """
        super().__init__(module, device)
        self.num_runs_in_sequence = 0

    def deployment_forward(
        self,
        multi_task_batch_inputs: ToyEvalBatch,
        executors: Mapping[str, GraphExecutor],
        device: torch.device,
    ) -> Mapping[str, GraphTensor]:
        """Run the graph and add the position of the run.

        Args:
            multi_task_batch_inputs: The preprocessed batch.
            executors: The ``scale`` executor.
            device: The run device.

        Returns:
            The shifted ``y``.
        """
        outputs = super().deployment_forward(multi_task_batch_inputs, executors, device)
        y = outputs["y"] + self.num_runs_in_sequence
        self.num_runs_in_sequence += 1
        return {"y": y}

    def deployment_reset(self) -> None:
        """Start the sequence again."""
        super().deployment_reset()
        self.num_runs_in_sequence = 0


class _CopiedGraphModel(ToyEvalModel):
    """A toy model that exports a copy of its module, made when it declares its graphs."""

    def deployment_graphs(self) -> Sequence[DeploymentGraph]:
        """Declare a copy of the module as the ``scale`` graph.

        Returns:
            The graph.
        """
        return (
            DeploymentGraph(
                "scale",
                module=copy.deepcopy(self.module),
                input_names=("x",),
                output_names=("y",),
            ),
        )


def _trainer(
    cfg: DeployedTestConfig, accelerator: str = "cpu", precision: str = "32-true"
) -> L.Trainer:
    """Build a trainer whose test run scores the deployed function.

    Args:
        cfg: The backend.
        accelerator: ``cpu`` or ``gpu``.
        precision: The precision of the trainer.

    Returns:
        The trainer, on one device.
    """
    return L.Trainer(
        accelerator=accelerator,
        devices=1,
        precision=precision,
        callbacks=[DeployedTest(cfg)],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


def _toy_loader(batch_size: int = 1) -> DataLoader:
    """Serve every batch of the toy split as one sample of a dataloader.

    Args:
        batch_size: The batch size of the dataloader.

    Returns:
        The dataloader.
    """
    return DataLoader(toy_split(), batch_size=batch_size, collate_fn=lambda batches: batches[0])


class TestDeployedTestConfig(unittest.TestCase):
    """The ``deployed_test`` section is parsed strictly."""

    def setUp(self) -> None:
        """Create a directory that stands for the engines."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.artifacts_dir = Path(directory.name)

    def test_the_engines_go_with_tensorrt_and_with_no_other_backend(self) -> None:
        """Test that a section says either which engines run or that none does.

        Input: each backend with and without a directory of engines.
        Expected: TensorRT with the directory and PyTorch without it parse; TensorRT without
            engines, and engines PyTorch would not run, are validation errors.
        Check: the parsed directories and the error messages.
        """
        with_engines = DeployedTestConfig(backend="tensorrt", artifacts_dir=self.artifacts_dir)
        self.assertEqual(with_engines.artifacts_dir, self.artifacts_dir)
        self.assertIsNone(DeployedTestConfig(backend="deployed_torch").artifacts_dir)
        for section in (
            {"backend": "tensorrt"},
            {"backend": "deployed_torch", "artifacts_dir": self.artifacts_dir},
        ):
            with (
                self.subTest(section=section),
                self.assertRaisesRegex(ValidationError, "give it for tensorrt, and for no other"),
            ):
                DeployedTestConfig.model_validate(section)

    def test_a_section_that_names_nothing_to_run_is_refused(self) -> None:
        """Test that a wrong key or value does not fall back to a test of the checkpoint.

        Input: no backend, an unknown one, an unknown key and a directory that does not exist.
        Expected: each is a validation error.
        Check: ``ValidationError`` for every case.
        """
        for section in (
            {"artifacts_dir": self.artifacts_dir},
            {"backend": "onnxruntime"},
            {"backend": "deployed_torch", "engine_dir": self.artifacts_dir},
            {"backend": "tensorrt", "artifacts_dir": self.artifacts_dir / "missing"},
        ):
            with self.subTest(section=section), self.assertRaises(ValidationError):
                DeployedTestConfig.model_validate(section)

    def test_the_configuration_decides_whether_a_run_gets_the_callback(self) -> None:
        """Test that only a ``deployed_test`` section gives a callback.

        Input: a configuration whose plugin library does not exist: without the section, with
            the PyTorch backend and with TensorRT.
        Expected: no callback without the section; one for PyTorch, which loads no plugin; for
            TensorRT a FileNotFoundError that names the library.
        Check: the returned values and the error message.
        """
        cfg = OmegaConf.create({"deploy": {"tensorrt": {"plugin_libraries": ["missing.so"]}}})
        self.assertIsNone(DeployedTest.from_cfg(cfg))
        cfg.deployed_test = {"backend": "deployed_torch"}
        self.assertIsInstance(DeployedTest.from_cfg(cfg), DeployedTest)
        cfg.deployed_test = {"backend": "tensorrt", "artifacts_dir": str(self.artifacts_dir)}
        with self.assertRaisesRegex(FileNotFoundError, "missing.so"):
            DeployedTest.from_cfg(cfg)

    def test_the_engines_run_with_the_plugin_libraries_of_the_configuration(self) -> None:
        """Test that the runner of the engines gets what the configuration names.

        Input: a configuration with a directory of engines and an existing plugin library, and a
            stand-in for the runner, so that the test needs neither CUDA nor an engine.
        Expected: the runner gets the directory, the device of the model and the library, and the
            test step runs it.
        Check: the arguments of the runner and ``run_deployed``.
        """
        library = self.artifacts_dir / "plugins.so"
        library.touch()
        cfg = OmegaConf.create(
            {
                "deploy": {"tensorrt": {"plugin_libraries": [str(library)]}},
                "deployed_test": {"backend": "tensorrt", "artifacts_dir": str(self.artifacts_dir)},
            }
        )
        model = ToyEvalModel(ScaleWithDropout(), _CPU)
        trainer = MagicMock(precision="32-true", test_dataloaders=_toy_loader())
        with patch.object(deployed_test_callback, "TensorRTDeploymentRunner") as runner_type:
            DeployedTest.from_cfg(cfg).on_test_start(trainer, model)
        runner_type.assert_called_once_with(ANY, self.artifacts_dir, _CPU, (str(library),))
        self.assertIs(model.run_deployed, runner_type.return_value.run)


class TestDeployedTestRun(unittest.TestCase):
    """A test run with the callback scores the deployed function, from a reset on."""

    def test_the_run_scores_one_sequence_of_the_deployed_function(self) -> None:
        """Test that the test loop runs the deployed function, reset once before the first batch.

        Input: a model whose deployed function adds the number of runs since its last reset to
            ``y``, already five runs into a sequence, and the split of four batches that
            ``forward()`` predicts exactly.
        Expected: the runs are at the positions 0 to 3, so the mean error is 1.5, logged under
            the names a test of the checkpoint uses; the deployment was reset once, and the
            test step runs ``forward()`` again after the run.
        Check: the logged metrics, the number of resets and ``run_deployed``.
        """
        model = _PositionModel(ScaleWithDropout(), _CPU)
        model.num_runs_in_sequence = 5
        (metrics,) = _trainer(_IN_TORCH).test(model, _toy_loader(), verbose=False)
        self.assertEqual(metrics, {"test/toy/error": 1.5, "test/toy/count": 12.0})
        self.assertEqual(model.num_resets, 1)
        self.assertIsNone(model.run_deployed)

    def test_a_run_that_raises_leaves_the_model_as_it_was(self) -> None:
        """Test that a later test of the model does not score the deployed function.

        Input: a model whose deployed function raises.
        Expected: the error is raised, and the test step runs ``forward()`` again.
        Check: the raised error and ``run_deployed``.
        """
        model = ToyEvalModel(ScaleWithDropout(), _CPU)
        model.deployment_forward = MagicMock(side_effect=RuntimeError("deployed function failed"))
        with self.assertRaisesRegex(RuntimeError, "deployed function failed"):
            _trainer(_IN_TORCH).test(model, _toy_loader(), verbose=False)
        self.assertIsNone(model.run_deployed)

    def test_a_run_unlike_the_deployment_is_refused(self) -> None:
        """Test that the run has to be in full precision, one sample per batch.

        Input: a trainer in mixed precision, and a dataloader with 16 samples per batch.
        Expected: ValueError naming the setting to change, before the deployed function runs.
        Check: the error messages, and that no output was decoded.
        """
        model = ToyEvalModel(ScaleWithDropout(), _CPU)
        for precision, batch_size, message in (
            ("bf16-mixed", 1, "trainer.precision=32-true"),
            ("32-true", 16, "test_dataloader.batch_size=1"),
        ):
            with (
                self.subTest(precision=precision, batch_size=batch_size),
                self.assertRaisesRegex(ValueError, f"deployed_test scores .*{message}"),
            ):
                _trainer(_IN_TORCH, precision=precision).test(
                    model, _toy_loader(batch_size), verbose=False
                )
        self.assertEqual(model.inference_modes, [])

    def test_a_model_that_cannot_be_scored_is_refused(self) -> None:
        """Test that a test run without anything to score raises instead of reporting nothing.

        Input: a model whose metric suite reports at validation only.
        Expected: ValueError naming the section and the model.
        Check: the error message.
        """
        model = ValidationModel(ScaleWithDropout(), _CPU)
        with self.assertRaisesRegex(ValueError, "deployed_test .* ValidationModel has no metric"):
            _trainer(_IN_TORCH).test(model, _toy_loader(), verbose=False)


@REQUIRES_CUDA
class TestDeployedTestOnCuda(unittest.TestCase):
    """A test run scores built engines as the deploy does."""

    def test_the_metrics_are_those_of_the_deploy(self) -> None:
        """Test that the loop of the trainer and the loop of the deploy give one score.

        Input: an engine built at the scale 2.1, whose module is then set to 2.5, and targets
            of twice the input.
        Expected: on each backend both loops give the same metrics; the mean error is 0.25 on
            the engine and 1.25 in PyTorch, so each run used its own backend.
        Check: the metrics of the two loops, and the errors.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        artifacts_dir = Path(directory.name)
        module = ScaleWithDropout()
        module.scale.data.fill_(2.1)
        build_scale_engine(module, artifacts_dir)
        module.scale.data.fill_(2.5)
        model = ToyEvalModel(module, torch.device("cuda"))
        runner = TensorRTDeploymentRunner(model.deployment_declaration(), artifacts_dir, "cuda")
        deploy_results = evaluate_tensorrt_deployment(
            model, runner, toy_split(), EvalStage.TEST, num_samples=-1
        )
        configs = (
            _IN_TORCH,
            DeployedTestConfig(backend="tensorrt", artifacts_dir=artifacts_dir),
        )
        for cfg, result, error in zip(configs, deploy_results, (1.25, 0.25), strict=True):
            with self.subTest(backend=cfg.backend):
                self.assertIs(result.backend, cfg.backend)
                (metrics,) = _trainer(cfg, accelerator="gpu").test(
                    model, _toy_loader(), verbose=False
                )
                expected = result.metrics.to_log_dict("test")
                self.assertEqual(metrics.keys(), expected.keys())
                for name, value in expected.items():
                    self.assertAlmostEqual(metrics[name], value, places=5)
                self.assertAlmostEqual(metrics["test/toy/error"], error, places=5)

    def test_a_graph_that_copies_the_model_runs_on_its_device(self) -> None:
        """Test that the graphs are declared once the model is on its device.

        Input: a model on the CPU, as the test command builds it, that exports a copy of its
            module, and a trainer on the GPU.
        Expected: the copy is made on the GPU, where the batches are, and the run scores.
        Check: the mean error, zero.
        """
        model = _CopiedGraphModel(ScaleWithDropout(), _CPU)
        (metrics,) = _trainer(_IN_TORCH, accelerator="gpu").test(
            model, _toy_loader(), verbose=False
        )
        self.assertEqual(metrics["test/toy/error"], 0.0)


if __name__ == "__main__":
    unittest.main()
