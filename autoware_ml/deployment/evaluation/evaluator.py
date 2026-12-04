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

"""Scoring of an export: the deployed function in PyTorch and on TensorRT, on ground truth.

Both backends run the model's deployed function on the same preprocessed batches, and their
outputs go through the model's ``build_deployed_eval_output()`` into copies of its metric
suites, so the two results differ only by what ran the graphs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.evaluation.latency import LatencyStats, measure_wall_time_ms
from autoware_ml.deployment.evaluation.report import (
    PYTORCH,
    TENSORRT,
    EvaluationResult,
    headline_keys,
    log_comparison,
    log_result,
)
from autoware_ml.deployment.graphs import GraphTensor, run_deployment_in_torch
from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.reporting import check_requirements, collect_suite_results
from autoware_ml.models.module_base_model import ModuleBaseModel


@dataclass
class _BackendEvaluation:
    """What one backend accumulates over the split.

    Attributes:
        backend: ``pytorch`` or ``tensorrt``.
        run: Runs the deployed function once on this backend.
        suites: The metric suites this backend's outputs are accumulated into.
        latencies_ms: Wall time of every scored run.
    """

    backend: str
    run: Callable[[ModelBatchInputs], Mapping[str, GraphTensor]]
    suites: list[MetricSuite]
    latencies_ms: list[float] = field(default_factory=list)

    def score(self, model: ModuleBaseModel, batch: ModelBatchInputs, is_first: bool) -> None:
        """Run one batch, time the run and accumulate its eval output.

        Args:
            model: The model that maps the deployed outputs to the eval output.
            batch: The preprocessed batch.
            is_first: Whether this is the first batch, whose eval output is checked against
                what the suites read.

        Raises:
            ValueError: When the first eval output lacks a part a suite needs.
        """
        outputs, wall_time_ms = measure_wall_time_ms(partial(self.run, batch), model.device)
        self.latencies_ms.append(wall_time_ms)
        eval_output = model.build_deployed_eval_output(batch, outputs)
        if is_first:
            check_requirements(
                self.suites,
                eval_output,
                producer=f"{type(model).__name__}.build_deployed_eval_output",
            )
        for suite in self.suites:
            suite.update(eval_output)

    def result(self, stage: EvalStage, num_samples: int) -> EvaluationResult:
        """Compute the metrics and the latency statistics of the scored batches.

        Args:
            stage: The stage the suites report for; its name is the split of the result.
            num_samples: Number of scored samples.

        Returns:
            The result of this backend.
        """
        report = collect_suite_results(self.suites, stage)
        return EvaluationResult(
            backend=self.backend,
            split=stage.value,
            num_samples=num_samples,
            metrics=report,
            latency=LatencyStats.from_samples(self.latencies_ms),
            headline_keys=headline_keys(report, self.suites),
        )


@torch.inference_mode()
def evaluate_tensorrt_deployment(
    model: ModuleBaseModel,
    runner: TensorRTDeploymentRunner,
    dataloader: Iterable[ModelGTBatch],
    stage: EvalStage,
    num_samples: int,
    num_warmup: int,
) -> list[EvaluationResult]:
    """Score the deployed function in PyTorch and on TensorRT, one pass of a split each.

    Each backend runs the split in turn as one sequence, in inference mode, from a deployment
    reset after its warm-up runs, so a model that keeps a state from batch to batch is scored
    on its own sequence. The graph modules are switched to eval mode. The latency of a
    backend is the wall time of one whole run of the deployed
    function: its graphs and its PyTorch code between them, without the preprocessing and the
    metrics.

    Args:
        model: The exported model, in eval mode on the runner's device. It preprocesses the
            batches, maps the deployed outputs to the eval output and gives the metric suites.
        runner: The deployment on its TensorRT engines.
        dataloader: The collated batches of the split, with ground truth. It is iterated
            once per backend and gives the same batches each time.
        stage: The stage whose metric suites score the runs: ``val`` or ``test``.
        num_samples: How many samples to score, -1 for the whole split. Checked per batch;
            padding slots do not count.
        num_warmup: Runs of the first batch on each backend that are not scored or timed.

    Returns:
        The PyTorch result, the reference, then the TensorRT result.

    Raises:
        ValueError: When no sample was scored, or the first eval output lacks a part a suite
            needs.
    """
    deployment = runner.deployment
    for graph in deployment.graphs:
        graph.module.eval()
    backends = [
        _BackendEvaluation(
            PYTORCH,
            partial(run_deployment_in_torch, deployment, device=runner.device),
            model.clone_metrics(stage),
        ),
        _BackendEvaluation(TENSORRT, runner.run, model.clone_metrics(stage)),
    ]
    for backend in backends:
        num_scored = 0
        for index, collated in enumerate(dataloader):
            if 0 <= num_samples <= num_scored:
                break
            batch = model.on_after_batch_transfer(
                collated.to_device(runner.device), dataloader_idx=0
            )
            if index == 0:
                for _ in range(num_warmup):
                    backend.run(batch)
                deployment.reset()
            backend.score(model, batch, is_first=num_scored == 0)
            num_scored += collated.num_real_samples()
        if num_scored == 0:
            raise ValueError(
                f"The evaluation scored no sample on {backend.backend}: the dataloader is "
                "empty, cannot be iterated again, or num_samples is 0."
            )
    results = [backend.result(stage, num_scored) for backend in backends]
    for result in results:
        log_result(result)
    log_comparison(results)
    return results
