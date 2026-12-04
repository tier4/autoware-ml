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

"""Verification of an export: the deployed function on TensorRT against its run in PyTorch."""

from __future__ import annotations

from collections.abc import Sequence
import logging

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.graphs import run_deployment_in_torch
from autoware_ml.deployment.verification.output_comparison import compare_outputs

logger = logging.getLogger(__name__)


def verify_tensorrt_deployment(
    runner: TensorRTDeploymentRunner,
    batches: Sequence[ModelBatchInputs],
    tolerance: float,
    mismatch_tolerance: float,
) -> bool:
    """Compare the model outputs on TensorRT with the outputs in PyTorch, batch by batch.

    Both runs are the runner's deployed function on its device: one with every graph on its
    engine, the reference with every graph on its PyTorch module. Each backend runs the
    batches in turn as one sequence, from a reset deployment, so a model that keeps a state
    from batch to batch is compared batch by batch. The graph modules are switched to eval
    mode, and each batch logs one line per model output.

    Args:
        runner: The deployment on its TensorRT engines. The graph modules of its
            declaration are on the runner's device.
        batches: The preprocessed batches to compare on.
        tolerance: Largest absolute difference a float output may have.
        mismatch_tolerance: Largest share of the elements of an integer or boolean output
            that may differ, 0 for an exact match.

    Returns:
        Whether every output of every batch passed.

    Raises:
        ValueError: When no output was compared, for want of batches or of outputs.
    """
    for graph in runner.deployment.graphs:
        graph.module.eval()

    deployment = runner.deployment
    deployment.reset()
    references = [run_deployment_in_torch(deployment, batch, runner.device) for batch in batches]
    deployment.reset()
    outputs = [runner.run(batch) for batch in batches]

    passed = True
    num_compared = 0
    for index, (reference, output) in enumerate(zip(references, outputs, strict=True)):
        differences = compare_outputs(reference, output, tolerance, mismatch_tolerance)
        num_compared += len(differences)
        for difference in differences:
            logger.info(
                "batch %d: %s shape=%s max_diff=%.6f mean_diff=%.6f",
                index,
                difference.name,
                difference.shape,
                difference.max_diff,
                difference.mean_diff,
            )
            if difference.failure is not None:
                logger.error("batch %d failed: %s", index, difference.failure)
                passed = False
    if num_compared == 0:
        raise ValueError(f"The verification compared no output on its {len(batches)} batches.")
    return passed
