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

"""Unit tests for the verification of a deployment on TensorRT against PyTorch."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import tempfile
import unittest

from jaxtyping import Float32
import torch
from torch import nn

from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.graphs import (
    DeploymentDeclaration,
    DeploymentGraph,
    GraphExecutor,
    GraphTensor,
    run_deployment_in_torch,
)
from autoware_ml.deployment.tests.tensorrt_fixtures import build_engine
from autoware_ml.deployment.verification.tensorrt_verification import (
    verify_tensorrt_deployment,
)

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")

#: The toy deployment's batch: one tensor named ``x``.
_Batch = Mapping[str, Float32[torch.Tensor, "*shape"]]

_LOGGER = "autoware_ml.deployment.verification.tensorrt_verification"


class _ScaleWithDropout(nn.Module):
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


def _toy_forward(
    batch: _Batch, executors: Mapping[str, GraphExecutor], device: torch.device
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


def _toy_forward_with_labels(
    batch: _Batch, executors: Mapping[str, GraphExecutor], device: torch.device
) -> Mapping[str, GraphTensor]:
    """The toy deployed function with an integer output: the graph's ``y`` and its labels.

    Args:
        batch: The batch, with ``x``.
        executors: The ``scale`` executor.
        device: The run device, unused: the function has no code around its graph.

    Returns:
        The graph's ``y`` and ``labels``, 1 where ``y`` exceeds 4 and 0 elsewhere.
    """
    y = executors["scale"].run(x=batch["x"])["y"]
    return {"y": y, "labels": (y > 4).long()}


def _no_output_forward(
    batch: _Batch, executors: Mapping[str, GraphExecutor], device: torch.device
) -> Mapping[str, GraphTensor]:
    """A deployed function that runs its graph and returns no output.

    Args:
        batch: The batch, with ``x``.
        executors: The ``scale`` executor.
        device: The run device, unused.

    Returns:
        No output.
    """
    executors["scale"].run(x=batch["x"])
    return {}


class _PerturbedTorchRunner:
    """Stands in for the TensorRT runner on the CPU: the deployed function in PyTorch, its
    float outputs shifted by an offset and the first element of its integer outputs flipped.
    """

    def __init__(
        self, deployment: DeploymentDeclaration, offset: float, flip_first_label: bool
    ) -> None:
        """Hold the deployment and the perturbation.

        Args:
            deployment: The deployment to run.
            offset: Added to every float output.
            flip_first_label: Whether to change the first element of every integer output.
        """
        self.deployment = deployment
        self.device = torch.device("cpu")
        self.offset = offset
        self.flip_first_label = flip_first_label

    def run(self, batch: _Batch) -> dict[str, GraphTensor]:
        """Run the deployed function in PyTorch and perturb its outputs.

        Args:
            batch: The batch, with ``x``.

        Returns:
            The perturbed outputs, by name.
        """
        outputs = run_deployment_in_torch(self.deployment, batch, self.device)
        for name, output in outputs.items():
            if output.is_floating_point():
                outputs[name] = output + self.offset
            elif self.flip_first_label:
                outputs[name] = output.clone()
                outputs[name][0] = 1 - output[0]
        return outputs


class _RunningSum:
    """Stands in for a model whose deployed function keeps a state: the sum of every ``y``."""

    def __init__(self) -> None:
        """Start with nothing summed."""
        self.total = torch.zeros(1)

    def forward(
        self, batch: _Batch, executors: Mapping[str, GraphExecutor], device: torch.device
    ) -> Mapping[str, GraphTensor]:
        """Run the graph and add its ``y`` to the sum the earlier runs left.

        Args:
            batch: The batch, with ``x``.
            executors: The ``scale`` executor.
            device: The run device, unused.

        Returns:
            The sum so far, as ``total``.
        """
        self.total = self.total + executors["scale"].run(x=batch["x"])["y"].sum()
        return {"total": self.total}

    def reset(self) -> None:
        """Forget the sum."""
        self.total = torch.zeros(1)


class TestVerifyStatefulDeploymentOnCPU(unittest.TestCase):
    """A deployment that keeps a state is verified as one sequence per backend."""

    def setUp(self) -> None:
        """Declare the running-sum deployment, an exact stand-in runner and three batches."""
        self.state = _RunningSum()
        graph = DeploymentGraph(
            "scale", module=_ScaleWithDropout(), input_names=("x",), output_names=("y",)
        )
        deployment = DeploymentDeclaration((graph,), self.state.forward, self.state.reset)
        self.runner = _PerturbedTorchRunner(deployment, offset=0.0, flip_first_label=False)
        self.batches = [
            {"x": torch.tensor([1.0, 2.0])},
            {"x": torch.tensor([3.0])},
            {"x": torch.tensor([4.0])},
        ]

    def test_each_backend_runs_the_batches_as_a_sequence_of_its_own(self) -> None:
        """Test that neither backend continues the sequence of the other.

        Input: the three batches, an exact stand-in, both tolerances 0.
        Expected: both backends sum only their own runs, so every batch matches.
        Check: the verification passes.
        """
        self.assertTrue(verify_tensorrt_deployment(self.runner, self.batches, 0.0, 0.0))

    def test_a_state_left_before_the_verification_reaches_neither_backend(self) -> None:
        """Test that the verification resets the deployment before its first run.

        Input: a run of the first batch before the verification, then the three batches.
        Expected: the earlier run is forgotten, so the first reference total is its own sum.
        Check: the verification passes and logs a total that starts from nothing.
        """
        self.runner.run(self.batches[0])

        with self.assertLogs(_LOGGER, level="INFO") as logs:
            passed = verify_tensorrt_deployment(self.runner, self.batches, 0.0, 0.0)

        self.assertTrue(passed)
        self.assertEqual(len(logs.output), 3)
        self.assertEqual(self.state.total.item(), 20.0)


class TestVerifyDeploymentOnCPU(unittest.TestCase):
    """The verification's gate and its log, with a PyTorch stand-in for the engines."""

    def setUp(self) -> None:
        """Declare the toy deployment with an integer output and two batches."""
        self.module = _ScaleWithDropout()
        graph = DeploymentGraph(
            "scale", module=self.module, input_names=("x",), output_names=("y",)
        )
        self.deployment = DeploymentDeclaration((graph,), _toy_forward_with_labels)
        self.batches = [{"x": torch.tensor([1.0, 2.0, 3.0])}, {"x": torch.tensor([4.0, 5.0])}]

    def test_outputs_within_the_tolerances_pass_and_are_logged(self) -> None:
        """Test that a run within both tolerances passes, in eval mode, one line per output.

        Input: the toy module in training mode, a stand-in that shifts the floats by 0.05
            and flips no label, tolerance 0.1.
        Expected: the verification passes, switches the module to eval mode and logs each
            output of each batch.
        Check: the return value, the module's mode and the logged lines.
        """
        self.module.train()
        runner = _PerturbedTorchRunner(self.deployment, offset=0.05, flip_first_label=False)
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            passed = verify_tensorrt_deployment(
                runner, self.batches, tolerance=0.1, mismatch_tolerance=0.0
            )
        self.assertTrue(passed)
        self.assertFalse(self.module.training)
        self.assertEqual(
            logs.output,
            [
                f"INFO:{_LOGGER}:batch 0: y shape=(3,) max_diff=0.050000 mean_diff=0.050000",
                f"INFO:{_LOGGER}:batch 0: labels shape=(3,) max_diff=0.000000 mean_diff=0.000000",
                f"INFO:{_LOGGER}:batch 1: y shape=(2,) max_diff=0.050000 mean_diff=0.050000",
                f"INFO:{_LOGGER}:batch 1: labels shape=(2,) max_diff=0.000000 mean_diff=0.000000",
            ],
        )

    def test_a_float_output_beyond_the_tolerance_fails_every_batch(self) -> None:
        """Test that a float output beyond the tolerance fails the verification.

        Input: a stand-in that shifts the floats by 0.5, tolerance 0.1.
        Expected: the verification fails with one error per batch naming ``y``.
        Check: the return value and the logged errors.
        """
        runner = _PerturbedTorchRunner(self.deployment, offset=0.5, flip_first_label=False)
        with self.assertLogs(_LOGGER, level="ERROR") as logs:
            passed = verify_tensorrt_deployment(
                runner, self.batches, tolerance=0.1, mismatch_tolerance=0.0
            )
        self.assertFalse(passed)
        self.assertEqual(
            logs.output,
            [
                f"ERROR:{_LOGGER}:batch {index} failed: "
                "y: max_diff=0.500000 exceeds the tolerance 0.100000"
                for index in range(2)
            ],
        )

    def test_a_flipped_label_fails_only_beyond_the_mismatch_tolerance(self) -> None:
        """Test that the mismatch tolerance reaches the comparison of the integer outputs.

        Input: a stand-in that flips the first label of each batch (1/3 and 1/2 of the
            labels), mismatch tolerances 0 and 0.5.
        Expected: the verification fails at 0 and passes at 0.5.
        Check: the return value for each tolerance.
        """
        runner = _PerturbedTorchRunner(self.deployment, offset=0.0, flip_first_label=True)
        with self.assertLogs(_LOGGER, level="ERROR"):
            self.assertFalse(
                verify_tensorrt_deployment(
                    runner, self.batches, tolerance=0.1, mismatch_tolerance=0.0
                )
            )
        self.assertTrue(
            verify_tensorrt_deployment(runner, self.batches, tolerance=0.1, mismatch_tolerance=0.5)
        )

    def test_a_verification_that_compares_nothing_is_refused(self) -> None:
        """Test that the verification refuses to pass when it compared no output.

        Input: no batch, and a deployed function that returns no output on two batches.
        Expected: ValueError naming the number of batches, in both cases.
        Check: the error message of each case.
        """
        runner = _PerturbedTorchRunner(self.deployment, offset=0.0, flip_first_label=False)
        with self.assertRaisesRegex(ValueError, "compared no output on its 0 batches"):
            verify_tensorrt_deployment(runner, [], tolerance=0.1, mismatch_tolerance=0.0)
        graph = DeploymentGraph(
            "scale", module=self.module, input_names=("x",), output_names=("y",)
        )
        empty = DeploymentDeclaration((graph,), _no_output_forward)
        runner = _PerturbedTorchRunner(empty, offset=0.0, flip_first_label=False)
        with self.assertRaisesRegex(ValueError, "compared no output on its 2 batches"):
            verify_tensorrt_deployment(runner, self.batches, tolerance=0.1, mismatch_tolerance=0.0)


@REQUIRES_CUDA
class TestVerifyTensorRTDeployment(unittest.TestCase):
    """The verification compares the engines with the modules they were exported from."""

    def setUp(self) -> None:
        """Export the toy graph, build its engine and load the runner on it."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        artifacts_dir = Path(directory.name)
        self.module = _ScaleWithDropout().eval()
        onnx_path = artifacts_dir / "scale.onnx"
        torch.onnx.export(
            self.module,
            (torch.ones(3),),
            str(onnx_path),
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {0: "n"}, "y": {0: "n"}},
            opset_version=17,
            dynamo=False,
        )
        build_engine(onnx_path, {"x": {"min_shape": [1], "opt_shape": [3], "max_shape": [8]}})
        self.module.to("cuda")
        graph = DeploymentGraph(
            "scale", module=self.module, input_names=("x",), output_names=("y",)
        )
        deployment = DeploymentDeclaration((graph,), _toy_forward)
        self.runner = TensorRTDeploymentRunner(deployment, artifacts_dir, "cuda")
        self.batches = [
            {"x": torch.tensor([1.0, 2.0, 3.0], device="cuda")},
            {"x": torch.tensor([4.0, 5.0], device="cuda")},
        ]

    def test_the_engine_of_the_module_passes_on_every_batch(self) -> None:
        """Test that an engine passes against its module, run in eval mode.

        Input: the engine exported from the toy module, the module then left in training
            mode, and two batches.
        Expected: the verification passes, switches the module to eval mode (its dropout
            would fail the comparison otherwise) and logs one line per batch.
        Check: the return value, the module's mode and the logged lines.
        """
        self.module.train()
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            passed = verify_tensorrt_deployment(
                self.runner, self.batches, tolerance=1e-5, mismatch_tolerance=0.0
            )
        self.assertTrue(passed)
        self.assertFalse(self.module.training)
        self.assertEqual(
            logs.output,
            [
                f"INFO:{_LOGGER}:batch 0: y shape=(3,) max_diff=0.000000 mean_diff=0.000000",
                f"INFO:{_LOGGER}:batch 1: y shape=(2,) max_diff=0.000000 mean_diff=0.000000",
            ],
        )

    def test_a_module_that_differs_from_its_engine_fails(self) -> None:
        """Test that the verification fails when the engine is not the module's export.

        Input: the engine exported with scale 2, the module's scale then set to 3.
        Expected: the verification fails and reports the output of each batch.
        Check: the return value and the logged errors.
        """
        with torch.no_grad():
            self.module.scale.fill_(3.0)
        with self.assertLogs(_LOGGER, level="ERROR") as logs:
            passed = verify_tensorrt_deployment(
                self.runner, self.batches, tolerance=1e-5, mismatch_tolerance=0.0
            )
        self.assertFalse(passed)
        self.assertEqual(
            logs.output,
            [
                f"ERROR:{_LOGGER}:batch 0 failed: "
                "y: max_diff=3.000000 exceeds the tolerance 0.000010",
                f"ERROR:{_LOGGER}:batch 1 failed: "
                "y: max_diff=5.000000 exceeds the tolerance 0.000010",
            ],
        )


if __name__ == "__main__":
    unittest.main()
