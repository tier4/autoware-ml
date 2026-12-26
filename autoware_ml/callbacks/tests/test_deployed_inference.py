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

"""Unit tests for the callback that tests the deployed function of a model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import tempfile
import unittest
from unittest.mock import ANY, MagicMock, patch

from jaxtyping import Float32
import lightning as L
import torch
from torch import nn
from torch.utils.data import DataLoader

from autoware_ml.callbacks import deployed_inference
from autoware_ml.callbacks.deployed_inference import DeployedInference
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.dataclasses.geometry.point_clouds import PointCloudGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.deployment.graphs import DeploymentGraph, GraphExecutor, GraphTensor
from autoware_ml.deployment.tests.tensorrt_fixtures import export_and_build_engine
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")


class _Scale(nn.Module):
    """The toy graph: a copy of the model's scale, behind a dropout.

    As every new module it starts in training mode, in which the dropout changes the output.
    """

    def __init__(self, scale: Float32[torch.Tensor, "1"]) -> None:
        super().__init__()
        self.scale = nn.Parameter(scale.detach().clone())
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: Float32[torch.Tensor, " n"]) -> Float32[torch.Tensor, " n"]:
        """Scale the input."""
        return self.dropout(x * self.scale)


class _RunningSumModel(ModuleBaseModel):
    """A model whose deployed function sums the scaled points of a sequence, 100 at first.

    Attributes:
        predictions: What the test decoded, frame by frame.
    """

    def __init__(self) -> None:
        super().__init__(
            log_dict_configs=LogDictConfigs(prog_bar=False),
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        )
        self.scale = nn.Parameter(torch.tensor([2.0]))
        self.predictions: list[float] = []
        self._sum = 100.0

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> None:
        """Fail: a test of the deployed function does not run it."""
        raise AssertionError("forward() was run")

    def compute_metrics(self, multi_task_batch_inputs: ModelBatchInputs, outputs: None) -> None:
        """Unused, as ``forward()``."""

    def decode_outputs(self, multi_task_batch_inputs: ModelBatchInputs, outputs: None) -> None:
        """Unused, as ``forward()``."""

    def deployment_graphs(self) -> tuple[DeploymentGraph, ...]:
        """Declare the ``scale`` graph on a copy of the scale."""
        return (DeploymentGraph("scale", _Scale(self.scale), ("x",), ("y",)),)

    def deployment_forward(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        executors: Mapping[str, GraphExecutor],
        device: torch.device,
    ) -> Mapping[str, GraphTensor]:
        """Add the scaled points to the sum of the frames before."""
        x = multi_task_batch_inputs.multi_task_gt_batch.point_cloud_gt_batch.points[:, 0]
        self._sum = self._sum + executors["scale"].run(x=x)["y"].sum()
        return {"sum": self._sum}

    def deployment_reset(self) -> None:
        """Start the sum again."""
        self._sum = 0.0

    def decode_deployed_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: Mapping[str, GraphTensor]
    ) -> None:
        """Record the sum."""
        self.predictions.append(outputs["sum"].item())


def _run_test(
    model: ModuleBaseModel, callback: DeployedInference, accelerator: str = "cpu"
) -> None:
    """Test a model on three frames of one point each, with ``x`` from 1 to 3.

    Args:
        model: The model.
        callback: The callback of the test.
        accelerator: ``cpu`` or ``gpu``.
    """
    frames = [
        ModelGTBatch(
            point_cloud_gt_batch=PointCloudGTBatch(
                points=torch.full((1, 4), x),
                batch_indices=torch.zeros(1, dtype=torch.int32),
                batch_size=1,
                timestamp_difference_dim=-1,
            ),
            detection3d_gt_batch=None,
            segmentation3d_gt_batch=None,
            image_gt_batch=None,
            padding_mask=torch.zeros(1, dtype=torch.bool),
        )
        for x in (1.0, 2.0, 3.0)
    ]
    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        callbacks=[callback],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.test(model, DataLoader(frames, collate_fn=lambda batch: batch[0]), verbose=False)


class TestDeployedInference(unittest.TestCase):
    """A test runs the deployed function of the model in place of ``forward()``."""

    def test_the_test_runs_one_sequence_of_the_deployed_function(self) -> None:
        """Test that the graphs run as they are exported, from one reset on.

        Input: a model that sums ``2x`` over a sequence and still holds a sum, with a graph in
            training mode, and the frames ``x`` = 1, 2 and 3.
        Expected: the sums 2, 6 and 12, and ``forward()`` in the test step after the test.
        Check: the decoded predictions and ``run_deployed``.
        """
        model = _RunningSumModel()
        _run_test(model, DeployedInference("torch"))
        self.assertEqual(model.predictions, [2.0, 6.0, 12.0])
        self.assertIsNone(model.run_deployed)

    def test_the_engines_run_with_the_plugin_libraries_of_their_build(self) -> None:
        """Test what the runner of the engines gets, on a stand-in that needs no GPU.

        Input: the ``tensorrt`` backend with a directory, and a plugin library or a null, which
            the deploy config accepts too.
        Expected: the runner gets the directory, the device of the model and the library or
            none, the test step runs it, and the sum the model still held is reset.
        Check: the arguments of the runner, ``run_deployed`` and the sum.
        """
        library = tempfile.NamedTemporaryFile(suffix=".so")
        self.addCleanup(library.close)
        for configured, loaded in (([library.name], (library.name,)), (None, ())):
            with (
                self.subTest(configured=configured),
                patch.object(deployed_inference, "TensorRTDeploymentRunner") as runner_type,
            ):
                model = _RunningSumModel()
                callback = DeployedInference("tensorrt", "exports", configured)
                callback.on_test_start(MagicMock(), model)
                runner_type.assert_called_once_with(ANY, "exports", torch.device("cpu"), loaded)
                self.assertIs(model.run_deployed, runner_type.return_value.run)
                self.assertEqual(model._sum, 0.0)

    def test_wrong_settings_are_refused_when_the_callback_is_built(self) -> None:
        """Test that settings no engine can run with fail before the test starts.

        Input: ``tensorrt`` without a directory, with a bare path in place of the list of plugin
            libraries, and with a library that does not exist.
        Expected: an error that names the setting or the library.
        Check: the error messages.
        """
        for settings, error, message in (
            ({}, ValueError, "needs artifacts_dir"),
            (
                {"artifacts_dir": "exports", "plugin_libraries": "/x/plugins.so"},
                ValueError,
                "plugin_libraries must be a list",
            ),
            (
                {"artifacts_dir": "exports", "plugin_libraries": ["/x/plugins.so"]},
                FileNotFoundError,
                "/x/plugins.so",
            ),
        ):
            with self.subTest(settings=settings), self.assertRaisesRegex(error, message):
                DeployedInference("tensorrt", **settings)

    def test_a_model_that_cannot_be_scored_is_refused(self) -> None:
        """Test that a model without a deployed function to score is named.

        Input: a model that declares no graphs, and one that does not decode their outputs.
        Expected: a ValueError before the first batch.
        Check: the error messages.
        """
        for method, replacement, message in (
            ("deployment_graphs", lambda model: None, "declares no deployment graphs"),
            (
                "decode_deployed_outputs",
                ModuleBaseModel.decode_deployed_outputs,
                r"does not implement decode_deployed_outputs\(\)",
            ),
        ):
            with (
                self.subTest(method=method),
                patch.object(_RunningSumModel, method, replacement),
                self.assertRaisesRegex(ValueError, f"_RunningSumModel {message}"),
            ):
                _run_test(_RunningSumModel(), DeployedInference("torch"))

    def test_a_failed_test_leaves_no_deployed_run_behind(self) -> None:
        """Test that the next test of the model runs ``forward()`` again.

        Input: a model whose decoding raises in the first batch.
        Expected: the error, and no deployed run on the model.
        Check: ``run_deployed``.
        """
        model = _RunningSumModel()
        failure = patch.object(
            _RunningSumModel, "decode_deployed_outputs", side_effect=RuntimeError("no box")
        )
        with failure, self.assertRaisesRegex(RuntimeError, "no box"):
            _run_test(model, DeployedInference("torch"))
        self.assertIsNone(model.run_deployed)

    @REQUIRES_CUDA
    def test_each_backend_runs_its_own_graphs(self) -> None:
        """Test that the engine runs with ``tensorrt`` and the module with ``torch``.

        Input: a model on the CPU, as the command builds it, an engine built at its scale of 2,
            and a scale of 5 since then.
        Expected: the sums of ``2x`` from the engine, those of ``5x`` in PyTorch.
        Check: the decoded predictions of both tests.
        """
        with tempfile.TemporaryDirectory() as artifacts_dir:
            model = _RunningSumModel()
            (graph,) = model.deployment_graphs()
            graph.module.eval()
            export_and_build_engine(graph, Path(artifacts_dir))
            model.scale.data.fill_(5.0)
            _run_test(model, DeployedInference("tensorrt", artifacts_dir), accelerator="gpu")
            self.assertEqual(model.predictions, [2.0, 6.0, 12.0])
        model.predictions.clear()
        _run_test(model, DeployedInference("torch"), accelerator="gpu")
        self.assertEqual(model.predictions, [5.0, 15.0, 30.0])


if __name__ == "__main__":
    unittest.main()
