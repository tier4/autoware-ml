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

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
import tempfile
import unittest

from jaxtyping import Float32, Int64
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
    run_graph_module,
)
from autoware_ml.deployment.tests.verification_fixtures import (
    ScaleWithDropout,
    ToyBatch,
    build_scale_engine,
    toy_deployment,
)
from autoware_ml.deployment.verification.output_comparison import OutputRule
from autoware_ml.deployment.verification.proposal_pairing import ProposalPairing
from autoware_ml.deployment.verification.tensorrt_verification import (
    verify_tensorrt_deployment,
)

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")

_LOGGER = "autoware_ml.deployment.verification.tensorrt_verification"


class _Threshold(nn.Module):
    """The second toy graph: labels, 1 where the input exceeds 4, and the input plus one."""

    def forward(
        self, y: Float32[torch.Tensor, " n"]
    ) -> tuple[Int64[torch.Tensor, " n"], Float32[torch.Tensor, " n"]]:
        """Threshold and shift the input.

        Args:
            y: The output of the ``scale`` graph.

        Returns:
            The labels and ``y + 1``.
        """
        return (y > 4).long(), y + 1


def _two_graph_forward(
    batch: ToyBatch, executors: Mapping[str, GraphExecutor], device: torch.device
) -> Mapping[str, GraphTensor]:
    """The toy deployed function of two graphs: ``threshold`` on the output of ``scale``.

    Args:
        batch: The batch, with ``x``.
        executors: The ``scale`` and ``threshold`` executors.
        device: The run device, unused: the function has no code around its graphs.

    Returns:
        The outputs of ``threshold``.
    """
    y = executors["scale"].run(x=batch["x"])["y"]
    return executors["threshold"].run(y=y)


class _PerturbedTorchRunner:
    """Stands in for the TensorRT runner on the CPU: each graph's module, its float outputs
    shifted by the graph's offset and, if asked, the first element of its integer outputs
    flipped and the elements of its outputs reversed.
    """

    def __init__(
        self,
        deployment: DeploymentDeclaration,
        offsets: Mapping[str, float],
        flip_first_label: bool,
        reversed_graphs: Collection[str],
    ) -> None:
        """Hold the deployment and the perturbation.

        Args:
            deployment: The deployment to run.
            offsets: Added to every float output of a graph, by graph name.
            flip_first_label: Whether to change the first element of every integer output.
            reversed_graphs: The graphs whose outputs are reversed along their last axis.
        """
        self.deployment = deployment
        self.device = torch.device("cpu")
        self.offsets = offsets
        self.flip_first_label = flip_first_label
        self.reversed_graphs = reversed_graphs

    def run_graph(
        self, graph: DeploymentGraph, args: Sequence[GraphTensor]
    ) -> dict[str, GraphTensor]:
        """Run one graph's module and perturb its outputs.

        Args:
            graph: The graph.
            args: Its inputs.

        Returns:
            The perturbed outputs, by name.
        """
        outputs = run_graph_module(graph, tuple(args))
        for name, output in outputs.items():
            if output.is_floating_point():
                outputs[name] = output + self.offsets[graph.name]
            elif self.flip_first_label:
                outputs[name] = output.clone()
                outputs[name][0] = 1 - output[0]
            if graph.name in self.reversed_graphs:
                outputs[name] = outputs[name].flip(-1)
        return outputs


class _RunningSum:
    """Stands in for a model whose deployed function keeps a state: the sum of every ``y``."""

    def __init__(self) -> None:
        """Start with nothing summed."""
        self.total = torch.zeros(1)

    def forward(
        self, batch: ToyBatch, executors: Mapping[str, GraphExecutor], device: torch.device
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
    """A deployment that keeps a state is verified as one sequence, from a reset."""

    def test_the_reference_runs_the_batches_as_one_sequence_from_a_reset(self) -> None:
        """Test that the verification resets the deployment, then runs the batches in order.

        Input: a deployment that sums its ``y``, a run of the first batch before the
            verification, then three batches against an exact stand-in.
        Expected: the earlier run is forgotten and each batch adds to the ones before it.
        Check: the verification passes and leaves the sum of the three batches, 20.
        """
        state = _RunningSum()
        graph = DeploymentGraph(
            "scale", module=ScaleWithDropout().eval(), input_names=("x",), output_names=("y",)
        )
        deployment = DeploymentDeclaration((graph,), state.forward, state.reset)
        runner = _PerturbedTorchRunner(
            deployment, {"scale": 0.0}, flip_first_label=False, reversed_graphs=()
        )
        batches = [
            {"x": torch.tensor([1.0, 2.0])},
            {"x": torch.tensor([3.0])},
            {"x": torch.tensor([4.0])},
        ]
        run_deployment_in_torch(deployment, batches[0], runner.device)

        passed = verify_tensorrt_deployment(
            runner, batches, 0.0, 0.0, output_rules={}, proposals={}
        )

        self.assertTrue(passed)
        self.assertEqual(state.total.item(), 20.0)


class TestVerifyDeploymentOnCPU(unittest.TestCase):
    """The verification's gate and its log, with a PyTorch stand-in for the engines."""

    def setUp(self) -> None:
        """Declare the toy deployment of two graphs and two batches."""
        self.module = ScaleWithDropout()
        scale = DeploymentGraph(
            "scale", module=self.module, input_names=("x",), output_names=("y",)
        )
        threshold = DeploymentGraph(
            "threshold", module=_Threshold(), input_names=("y",), output_names=("labels", "z")
        )
        self.deployment = DeploymentDeclaration((scale, threshold), _two_graph_forward)
        self.batches = [{"x": torch.tensor([1.0, 2.0, 3.0])}, {"x": torch.tensor([4.0, 5.0])}]

    def _runner(
        self, scale_offset: float, threshold_offset: float, flip_first_label: bool
    ) -> _PerturbedTorchRunner:
        """Build the stand-in with an offset per graph.

        Args:
            scale_offset: Added to the outputs of ``scale``.
            threshold_offset: Added to the float outputs of ``threshold``.
            flip_first_label: Whether to flip the first label.

        Returns:
            The stand-in runner.
        """
        offsets = {"scale": scale_offset, "threshold": threshold_offset}
        return _PerturbedTorchRunner(self.deployment, offsets, flip_first_label, ())

    def test_outputs_within_the_tolerances_pass_and_are_logged(self) -> None:
        """Test that a run within both tolerances passes, in eval mode, one line per output.

        Input: the toy module in training mode, a stand-in that shifts the floats of both
            graphs by 0.05 and flips no label, tolerance 0.1.
        Expected: the verification passes, switches the module to eval mode and logs each
            output of each graph of each batch.
        Check: the return value, the module's mode and the logged lines.
        """
        self.module.train()
        runner = self._runner(0.05, 0.05, flip_first_label=False)
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            passed = verify_tensorrt_deployment(
                runner,
                self.batches,
                tolerance=0.1,
                mismatch_tolerance=0.0,
                output_rules={},
                proposals={},
            )
        self.assertTrue(passed)
        self.assertFalse(self.module.training)
        expected = []
        for index, size in enumerate((3, 2)):
            expected += [
                f"INFO:{_LOGGER}:batch {index}: scale/y shape=({size},) max_diff=0.050000 "
                "mean_diff=0.050000",
                f"INFO:{_LOGGER}:batch {index}: threshold/labels shape=({size},) "
                "max_diff=0.000000 mean_diff=0.000000",
                f"INFO:{_LOGGER}:batch {index}: threshold/z shape=({size},) max_diff=0.050000 "
                "mean_diff=0.050000",
            ]
        self.assertEqual(logs.output, expected)

    def test_each_graph_runs_on_the_inputs_its_module_was_passed(self) -> None:
        """Test that a difference stays with the graph that makes it.

        Input: a stand-in that shifts the output of ``scale`` by 0.5 and leaves ``threshold``
            exact, tolerance 0.1. Fed the shifted ``y``, ``threshold`` would differ too.
        Expected: the verification fails on ``scale/y`` only; ``threshold`` matches exactly.
        Check: the logged errors and the logged differences of ``threshold``.
        """
        runner = self._runner(0.5, 0.0, flip_first_label=False)
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            passed = verify_tensorrt_deployment(
                runner,
                self.batches,
                tolerance=0.1,
                mismatch_tolerance=0.0,
                output_rules={},
                proposals={},
            )
        self.assertFalse(passed)
        errors = [line for line in logs.output if line.startswith("ERROR")]
        self.assertEqual(
            errors,
            [
                f"ERROR:{_LOGGER}:batch {index} failed in scale: "
                "y: max_diff=0.500000 exceeds the tolerance 0.100000"
                for index in range(2)
            ],
        )
        threshold_lines = [line for line in logs.output if "threshold/" in line]
        self.assertEqual(len(threshold_lines), 4)
        for line in threshold_lines:
            self.assertIn("max_diff=0.000000", line)

    def test_a_flipped_label_fails_only_beyond_the_mismatch_tolerance(self) -> None:
        """Test that the mismatch tolerance reaches the comparison of the integer outputs.

        Input: a stand-in that flips the first label of each batch (1/3 and 1/2 of the
            labels), mismatch tolerances 0 and 0.5.
        Expected: the verification fails at 0 and passes at 0.5.
        Check: the return value for each tolerance.
        """
        runner = self._runner(0.0, 0.0, flip_first_label=True)
        with self.assertLogs(_LOGGER, level="ERROR"):
            self.assertFalse(
                verify_tensorrt_deployment(
                    runner,
                    self.batches,
                    tolerance=0.1,
                    mismatch_tolerance=0.0,
                    output_rules={},
                    proposals={},
                )
            )
        self.assertTrue(
            verify_tensorrt_deployment(
                runner,
                self.batches,
                tolerance=0.1,
                mismatch_tolerance=0.5,
                output_rules={},
                proposals={},
            )
        )

    def test_the_output_rules_reach_the_comparison_of_their_graph(self) -> None:
        """Test that a skipped output and an output with its own tolerance pass.

        Input: a stand-in that shifts every float by 0.5 and flips the first labels,
            tolerances 0.1 and 0; ``scale/y`` with tolerance 1, ``threshold/labels`` and
            ``threshold/z`` skipped.
        Expected: the verification passes, logs the skipped outputs once and compares only
            ``scale/y``.
        Check: the return value and the logged lines.
        """
        runner = self._runner(0.5, 0.5, flip_first_label=True)
        rules = {
            "scale": {"y": OutputRule(tolerance=1.0)},
            "threshold": {"labels": OutputRule(skip=True), "z": OutputRule(skip=True)},
        }
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            passed = verify_tensorrt_deployment(
                runner,
                self.batches,
                tolerance=0.1,
                mismatch_tolerance=0.0,
                output_rules=rules,
                proposals={},
            )
        self.assertTrue(passed)
        self.assertEqual(
            logs.output,
            [
                f"INFO:{_LOGGER}:Not comparing the outputs ['labels', 'z'] of threshold.",
                f"INFO:{_LOGGER}:batch 0: scale/y shape=(3,) max_diff=0.500000 mean_diff=0.500000",
                f"INFO:{_LOGGER}:batch 1: scale/y shape=(2,) max_diff=0.500000 mean_diff=0.500000",
            ],
        )

    def test_a_rule_for_an_undeclared_graph_or_output_is_refused(self) -> None:
        """Test that a rule must name a declared graph and one of its outputs.

        Input: a rule for the graph ``scales``, and one for the output ``labels`` of ``scale``.
        Expected: ValueError naming the rule's graph, before any graph runs.
        Check: the error message of each case.
        """
        runner = self._runner(0.0, 0.0, flip_first_label=False)
        for graph_name, output_name in (("scales", "y"), ("scale", "labels")):
            rules = {graph_name: {output_name: OutputRule(skip=True)}}
            message = rf"outputs \['{output_name}'\] of the graph '{graph_name}'"
            with (
                self.subTest(graph=graph_name, output=output_name),
                self.assertRaisesRegex(ValueError, message),
            ):
                verify_tensorrt_deployment(
                    runner,
                    [],
                    tolerance=0.1,
                    mismatch_tolerance=0.0,
                    output_rules=rules,
                    proposals={},
                )

    def test_a_pairing_compares_the_proposals_of_its_graph_pair_by_pair(self) -> None:
        """Test that the outputs of a graph with a pairing are compared after the pairing.

        Input: a stand-in that returns the outputs of ``threshold`` in the reverse order, and
            a pairing of ``threshold`` on ``labels`` and ``z``.
        Expected: element-wise the labels and ``z`` fail; paired, every output matches and
            the pairing logs its line before the outputs of its graph.
        Check: the return values and the logged lines of the first batch.
        """
        offsets = {"scale": 0.0, "threshold": 0.0}
        runner = _PerturbedTorchRunner(self.deployment, offsets, False, {"threshold"})
        with self.assertLogs(_LOGGER, level="ERROR"):
            self.assertFalse(
                verify_tensorrt_deployment(
                    runner,
                    self.batches,
                    tolerance=0.1,
                    mismatch_tolerance=0.0,
                    output_rules={},
                    proposals={},
                )
            )
        pairing = ProposalPairing(
            labels="labels", scores="z", centers="z", max_center_distance=0.01, min_score=0.0
        )
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            passed = verify_tensorrt_deployment(
                runner,
                self.batches,
                tolerance=0.1,
                mismatch_tolerance=0.0,
                output_rules={},
                proposals={"threshold": pairing},
            )
        self.assertTrue(passed)
        self.assertEqual(
            logs.output[1:4],
            [
                f"INFO:{_LOGGER}:batch 0: threshold/proposals shape=(3,) max_diff=0.000000 "
                "mean_diff=0.000000",
                f"INFO:{_LOGGER}:batch 0: threshold/labels shape=(3,) max_diff=0.000000 "
                "mean_diff=0.000000",
                f"INFO:{_LOGGER}:batch 0: threshold/z shape=(3,) max_diff=0.000000 "
                "mean_diff=0.000000",
            ],
        )

    def test_a_pairing_of_an_undeclared_output_is_refused(self) -> None:
        """Test that a pairing must name outputs of a declared graph.

        Input: a pairing of ``threshold`` that also names the output ``dim``.
        Expected: ValueError naming the section, the paired outputs and the graph.
        Check: the error message.
        """
        runner = self._runner(0.0, 0.0, flip_first_label=False)
        pairing = ProposalPairing(
            labels="labels",
            scores="z",
            centers="z",
            outputs=("dim",),
            max_center_distance=0.01,
            min_score=0.0,
        )
        message = (
            r"deploy.verification.proposals names the outputs \['dim', 'labels', 'z'\] of the "
            "graph 'threshold'"
        )
        with self.assertRaisesRegex(ValueError, message):
            verify_tensorrt_deployment(
                runner,
                [],
                tolerance=0.1,
                mismatch_tolerance=0.0,
                output_rules={},
                proposals={"threshold": pairing},
            )

    def test_a_verification_that_compares_nothing_is_refused(self) -> None:
        """Test that the verification refuses to pass when it compared no output.

        Input: no batch, and two batches with every output skipped.
        Expected: ValueError naming the number of batches, in both cases.
        Check: the error message of each case.
        """
        runner = self._runner(0.0, 0.0, flip_first_label=False)
        with self.assertRaisesRegex(ValueError, "compared no output on its 0 batches"):
            verify_tensorrt_deployment(
                runner, [], tolerance=0.1, mismatch_tolerance=0.0, output_rules={}, proposals={}
            )
        rules = {
            "scale": {"y": OutputRule(skip=True)},
            "threshold": {"labels": OutputRule(skip=True), "z": OutputRule(skip=True)},
        }
        with self.assertRaisesRegex(ValueError, "compared no output on its 2 batches"):
            verify_tensorrt_deployment(
                runner,
                self.batches,
                tolerance=0.1,
                mismatch_tolerance=0.0,
                output_rules=rules,
                proposals={},
            )


@REQUIRES_CUDA
class TestVerifyTensorRTDeployment(unittest.TestCase):
    """The verification compares the engines with the modules they were exported from."""

    def setUp(self) -> None:
        """Export the toy graph, build its engine and load the runner on it."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        artifacts_dir = Path(directory.name)
        self.module = ScaleWithDropout()
        build_scale_engine(self.module, artifacts_dir)
        self.runner = TensorRTDeploymentRunner(toy_deployment(self.module), artifacts_dir, "cuda")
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
                self.runner,
                self.batches,
                tolerance=1e-5,
                mismatch_tolerance=0.0,
                output_rules={},
                proposals={},
            )
        self.assertTrue(passed)
        self.assertFalse(self.module.training)
        self.assertEqual(
            logs.output,
            [
                f"INFO:{_LOGGER}:batch 0: scale/y shape=(3,) max_diff=0.000000 mean_diff=0.000000",
                f"INFO:{_LOGGER}:batch 1: scale/y shape=(2,) max_diff=0.000000 mean_diff=0.000000",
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
                self.runner,
                self.batches,
                tolerance=1e-5,
                mismatch_tolerance=0.0,
                output_rules={},
                proposals={},
            )
        self.assertFalse(passed)
        self.assertEqual(
            logs.output,
            [
                f"ERROR:{_LOGGER}:batch 0 failed in scale: "
                "y: max_diff=3.000000 exceeds the tolerance 0.000010",
                f"ERROR:{_LOGGER}:batch 1 failed in scale: "
                "y: max_diff=5.000000 exceeds the tolerance 0.000010",
            ],
        )


if __name__ == "__main__":
    unittest.main()
