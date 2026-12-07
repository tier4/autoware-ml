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

"""Unit tests for resetting the state a deployed function keeps from run to run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import unittest

from jaxtyping import Float32
import torch
from torch import nn

from autoware_ml.deployment.graphs import (
    DeploymentDeclaration,
    DeploymentGraph,
    GraphExecutor,
    run_deployment_in_torch,
)
from autoware_ml.deployment.tests.deployment_assertions import (
    assert_deployment_reproduces_forward,
)
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor

_CPU = torch.device("cpu")
_Batch = Mapping[str, Float32[torch.Tensor, " num"]]
_Outputs = Mapping[str, Float32[torch.Tensor, "1"]]


class _Double(nn.Module):
    """The ``double`` graph: ``x -> y = 2x``."""

    def forward(self, x: Float32[torch.Tensor, " num"]) -> Float32[torch.Tensor, " num"]:
        """Double the input.

        Args:
            x: The input.

        Returns:
            Twice the input.
        """
        return x * 2


class _Accumulate(nn.Module):
    """The ``accumulate`` graph: ``(y, carried) -> total = carried + sum(y)``."""

    def forward(
        self, y: Float32[torch.Tensor, " num"], carried: Float32[torch.Tensor, "1"]
    ) -> Float32[torch.Tensor, "1"]:
        """Add the sum of the input to what the sequence carried.

        Args:
            y: The input.
            carried: The total of the runs before this one.

        Returns:
            The new total.
        """
        return carried + y.sum()


class _RunningSumModel(ModuleBaseModel):
    """A model whose deployed inference carries the total of its sequence, as a memory."""

    def __init__(self) -> None:
        """Build the two graph modules, with no total carried."""
        super().__init__(
            log_dict_configs=LogDictConfigs(prog_bar=False),
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        )
        self.doubler = _Double()
        self.accumulator = _Accumulate()
        self._carried: Float32[torch.Tensor, "1"] | None = None

    def forward(self, multi_task_batch_inputs: _Batch) -> _Outputs:
        """Give the total of one batch alone.

        Args:
            multi_task_batch_inputs: The batch, with ``x``.

        Returns:
            ``total``, the sum of the doubled input.
        """
        return {"total": self.doubler(multi_task_batch_inputs["x"]).sum().reshape(1)}

    def compute_metrics(
        self, multi_task_batch_inputs: _Batch, outputs: _Outputs
    ) -> dict[str, Float32[torch.Tensor, ""]]:
        """Give the total as the loss.

        Args:
            multi_task_batch_inputs: The batch, unused.
            outputs: The outputs of ``forward()``.

        Returns:
            The loss.
        """
        del multi_task_batch_inputs
        return {"loss": outputs["total"].sum()}

    def decode_outputs(self, multi_task_batch_inputs: _Batch, outputs: _Outputs) -> _Outputs:
        """Give the outputs as they are.

        Args:
            multi_task_batch_inputs: The batch, unused.
            outputs: The outputs of ``forward()``.

        Returns:
            The outputs.
        """
        del multi_task_batch_inputs
        return outputs

    def deployment_graphs(self) -> Sequence[DeploymentGraph]:
        """Declare the ``double`` and ``accumulate`` graphs.

        Returns:
            The two graphs.
        """
        return (
            DeploymentGraph("double", module=self.doubler, input_names=("x",), output_names=("y",)),
            DeploymentGraph(
                "accumulate",
                module=self.accumulator,
                input_names=("y", "carried"),
                output_names=("total",),
            ),
        )

    def deployment_forward(
        self,
        multi_task_batch_inputs: _Batch,
        executors: Mapping[str, GraphExecutor],
        device: torch.device,
    ) -> _Outputs:
        """Run one batch and keep its total for the next run.

        Args:
            multi_task_batch_inputs: The batch, with ``x``.
            executors: The ``double`` and ``accumulate`` executors.
            device: The run device.

        Returns:
            ``total``, the total of the sequence so far.
        """
        carried = torch.zeros(1, device=device) if self._carried is None else self._carried
        y = executors["double"].run(x=multi_task_batch_inputs["x"])["y"]
        self._carried = executors["accumulate"].run(y=y, carried=carried)["total"]
        return {"total": self._carried}

    def reset_deployment_state(self) -> None:
        """Forget the total carried."""
        self._carried = None


class _FailingAfterKeepingModel(_RunningSumModel):
    """A running-sum model whose deployed inference fails after it kept its total."""

    def deployment_forward(
        self,
        multi_task_batch_inputs: _Batch,
        executors: Mapping[str, GraphExecutor],
        device: torch.device,
    ) -> _Outputs:
        """Run one batch, keep its total, then fail.

        Args:
            multi_task_batch_inputs: The batch, with ``x``.
            executors: The ``double`` and ``accumulate`` executors.
            device: The run device.

        Raises:
            RuntimeError: Always, after the total is kept.
        """
        super().deployment_forward(multi_task_batch_inputs, executors, device)
        raise RuntimeError("the run failed")


class TestDeploymentStateReset(unittest.TestCase):
    """A deployed function that keeps a state starts a sequence again when it is reset."""

    def setUp(self) -> None:
        """Build the running-sum model, its deployment and three batches."""
        self.model = _RunningSumModel().eval()
        self.deployment = self.model.deployment_declaration()
        self.batches = [
            {"x": torch.tensor([1.0])},
            {"x": torch.tensor([2.0, 3.0])},
            {"x": torch.tensor([4.0])},
        ]

    def _total(self, batch: _Batch) -> float:
        """Run one batch in PyTorch and give the total it returned.

        Args:
            batch: The batch.

        Returns:
            The ``total`` output.
        """
        return run_deployment_in_torch(self.deployment, batch, _CPU)["total"].item()

    def test_reset_starts_the_sequence_again(self) -> None:
        """Test that runs continue each other until the deployment is reset.

        Input: the first two batches, a reset, then the third batch.
        Expected: the second run adds to the first, the third starts from nothing.
        Check: the three totals.
        """
        totals = [self._total(batch) for batch in self.batches[:2]]
        self.deployment.reset()
        totals.append(self._total(self.batches[2]))

        self.assertEqual(totals, [2.0, 12.0, 8.0])

    def test_export_specs_are_traced_on_a_first_run_and_keep_nothing(self) -> None:
        """Test that building the export specs resets before its run and after it.

        Input: the first batch, the export specs built on the second, then the third batch.
        Expected: the tracing run carries nothing in, and the third run nothing from it.
        Check: the ``carried`` trace input of ``accumulate`` and the total of the third batch.
        """
        self._total(self.batches[0])

        specs = self.model.build_export_specs(self.batches[1])

        torch.testing.assert_close(specs["accumulate"].args[1], torch.zeros(1))
        self.assertEqual(self._total(self.batches[2]), 8.0)

    def test_a_failed_tracing_run_keeps_nothing(self) -> None:
        """Test that building the export specs resets after a tracing run that fails.

        Input: a model whose deployed function keeps its total and then raises, and one batch.
        Expected: the error of the run reaches the caller, and the total it kept is forgotten.
        Check: the RuntimeError and that the model carries nothing.
        """
        model = _FailingAfterKeepingModel().eval()

        with self.assertRaisesRegex(RuntimeError, "the run failed"):
            model.build_export_specs(self.batches[0])

        self.assertIsNone(model._carried)

    def test_the_forward_check_starts_the_deployed_sequence_again(self) -> None:
        """Test that the check of ``forward()`` resets the deployment before it runs it.

        Input: a run of the first batch, then the check on the second batch.
        Expected: the deployed run carries nothing from the first batch, so it gives the total
            of the second batch alone, as ``forward()`` does.
        Check: ``assert_deployment_reproduces_forward`` passes and returns that total.
        """
        self._total(self.batches[0])

        check = assert_deployment_reproduces_forward(
            self.model, self.batches[1], _CPU, lambda outputs: outputs, rtol=0.0, atol=0.0
        )

        self.assertEqual(check.deployment_outputs["total"].item(), 10.0)

    def test_a_declaration_without_a_reset_has_nothing_to_reset(self) -> None:
        """Test that a declaration that gives no reset still takes the call.

        Input: a declaration of the graphs and the function alone.
        Expected: ``reset()`` does nothing, so the runs still continue each other.
        Check: the totals of two runs with a reset between them.
        """
        self.deployment = DeploymentDeclaration(
            self.deployment.graphs, self.model.deployment_forward
        )

        totals = [self._total(self.batches[0])]
        self.deployment.reset()
        totals.append(self._total(self.batches[1]))

        self.assertEqual(totals, [2.0, 12.0])


if __name__ == "__main__":
    unittest.main()
