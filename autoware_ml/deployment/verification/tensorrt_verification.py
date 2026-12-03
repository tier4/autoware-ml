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

"""Verification of an export: each graph's engine against its PyTorch module."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.graphs import record_graph_runs_in_torch
from autoware_ml.deployment.verification.output_comparison import OutputRule, compare_outputs

logger = logging.getLogger(__name__)


def verify_tensorrt_deployment(
    runner: TensorRTDeploymentRunner,
    batches: Sequence[ModelBatchInputs],
    tolerance: float,
    mismatch_tolerance: float,
    output_rules: Mapping[str, Mapping[str, OutputRule]],
) -> bool:
    """Compare each graph's engine with its PyTorch module, batch by batch.

    The deployed function runs once per batch in PyTorch on the runner's device, the batches
    in turn as one sequence from a reset deployment. Each engine then runs alone on the
    inputs its module was passed there, and its outputs are compared with the module's, so a
    difference is the graph's own and not one an earlier engine passed on. The graph modules
    are switched to eval mode, and each batch logs one line per compared output.

    Args:
        runner: The deployment on its TensorRT engines. The graph modules of its
            declaration are on the runner's device.
        batches: The preprocessed batches to compare on.
        tolerance: Largest absolute difference a float output may have.
        mismatch_tolerance: Largest share of the elements of an integer or boolean output
            that may differ, 0 for an exact match.
        output_rules: The rule of each output compared otherwise, by graph name and output
            name.

    Returns:
        Whether every compared output of every batch passed.

    Raises:
        ValueError: When a rule names a graph or an output the deployment does not declare,
            or when no output was compared, for want of batches or of outputs.
    """
    graphs = runner.deployment.graphs
    declared = {graph.name: graph.output_names for graph in graphs}
    for graph_name, rules in output_rules.items():
        unknown = sorted(set(rules) - set(declared.get(graph_name, ())))
        if graph_name not in declared or unknown:
            raise ValueError(
                f"deploy.verification.outputs names the outputs {sorted(rules)} of the graph "
                f"{graph_name!r}; the deployment declares the graphs {declared}."
            )
        skipped = [name for name, rule in rules.items() if rule.skip]
        if skipped:
            logger.info("Not comparing the outputs %s of %s.", skipped, graph_name)

    for graph in graphs:
        graph.module.eval()

    runner.deployment.reset()
    passed = True
    num_compared = 0
    for index, batch in enumerate(batches):
        records = record_graph_runs_in_torch(runner.deployment, batch, runner.device)
        for graph in graphs:
            record = records[graph.name]
            differences = compare_outputs(
                record.outputs,
                runner.run_graph(graph, record.args),
                tolerance,
                mismatch_tolerance,
                output_rules.get(graph.name, {}),
            )
            num_compared += len(differences)
            for difference in differences:
                logger.info(
                    "batch %d: %s/%s shape=%s max_diff=%.6f mean_diff=%.6f",
                    index,
                    graph.name,
                    difference.name,
                    difference.shape,
                    difference.max_diff,
                    difference.mean_diff,
                )
                if difference.failure is not None:
                    logger.error("batch %d failed in %s: %s", index, graph.name, difference.failure)
                    passed = False
    if num_compared == 0:
        raise ValueError(f"The verification compared no output on its {len(batches)} batches.")
    return passed
