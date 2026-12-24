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

"""Scoring of an export: its graphs in PyTorch and on TensorRT, on ground truth.

Each backend turns a preprocessed batch into the model's predictions, which go through the
model's ``build_eval_output()`` into copies of its metric suites, as a test run does. The
backends run the same deployed function and decode its outputs with the same
``decode_deployed_outputs()``, so two results differ only by what ran the graphs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import logging

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.evaluation.report import (
    EvaluationBackend,
    EvaluationResult,
    headline_keys,
    log_comparison,
)
from autoware_ml.deployment.graphs import (
    DeploymentDeclaration,
    DeploymentRun,
    torch_deployment_run,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.models.module_base_model import ModuleBaseModel

logger = logging.getLogger(__name__)

#: What one backend does with a preprocessed batch: run it and decode the predictions.
Predict = Callable[[ModelBatchInputs], ModelPredictions]


def deployment_to_score(
    model: ModuleBaseModel, stage: EvalStage, section: str
) -> DeploymentDeclaration:
    """Give the deployment a model declares, after checking that it can be scored.

    Args:
        model: The model whose deployed function is scored.
        stage: The stage whose metric suites score it: ``val`` or ``test``.
        section: The config section that asks for the scoring, which the errors name.

    Returns:
        The model's graphs and deployed function.

    Raises:
        ValueError: When the model declares no deployment graphs, does not decode its deployed
            outputs, or has no metric suite that reports at the stage.
    """
    model_name = type(model).__name__
    deployment = model.deployment_declaration()
    if deployment is None:
        raise ValueError(
            f"{section} needs the deployment graphs of {model_name}, which declares none. "
            f"Implement deployment_graphs() and deployment_forward(), or disable {section}."
        )
    if type(model).decode_deployed_outputs is ModuleBaseModel.decode_deployed_outputs:
        raise ValueError(
            f"{section} scores the deployed outputs of {model_name}, which does not "
            f"implement decode_deployed_outputs(). Implement it, or disable {section}."
        )
    if not model.clone_metric_suites(stage):
        raise ValueError(
            f"{section} scores the {stage.value} split, but {model_name} has no metric suite "
            f"that reports at {stage.value}. Configure one, or disable {section}."
        )
    return deployment


@torch.inference_mode()
def evaluate_predictions(
    model: ModuleBaseModel,
    predictors: Mapping[EvaluationBackend, Predict],
    reset: Callable[[], None],
    dataloader: Iterable[ModelGTBatch],
    stage: EvalStage,
    num_samples: int,
) -> list[EvaluationResult]:
    """Score the predictions of every backend on ground truth, one pass of a split each.

    Each backend runs the split in turn as one sequence, in inference mode, between two
    resets, so a model that keeps a state from batch to batch is scored on its own sequence
    and leaves no state behind, also when a run raises.

    Args:
        model: The model, in eval mode. It preprocesses the batches, pairs the predictions
            with the ground truth and gives the metric suites.
        predictors: What gives the predictions of a preprocessed batch, per backend.
        reset: Forgets what the predictors keep from run to run.
        dataloader: The collated batches of the split, with ground truth. It is iterated
            once per backend and gives the same batches each time.
        stage: The stage whose metric suites score the predictions: ``val`` or ``test``.
        num_samples: How many samples to score, -1 for the whole split. Checked per batch;
            padding slots and frames between key frames do not count.

    Returns:
        One result per backend, in the order of ``predictors``.

    Raises:
        ValueError: When the model is in training mode, no metric suite reports at the stage,
            a backend scored no sample or another number of samples than the first, or its
            first eval output lacks a part a suite needs.
    """
    if model.training:
        raise ValueError(
            f"{type(model).__name__} is in training mode, which preprocesses the batches as in "
            "training. Switch it to eval mode."
        )
    results: list[EvaluationResult] = []
    for backend, predict in predictors.items():
        suites = model.clone_metric_suites(stage)
        if not suites:
            raise ValueError(
                f"{type(model).__name__} has no metric suite that reports at {stage.value}."
            )
        num_scored = 0
        reset()
        try:
            for index, collated in enumerate(dataloader):
                if 0 <= num_samples <= num_scored:
                    break
                batch = model.on_after_batch_transfer(
                    collated.to_device(model.device), dataloader_idx=0
                )
                eval_output = model.build_eval_output(batch, predict(batch))
                if index == 0:
                    model.raise_on_missing_requirements(suites, eval_output)
                for suite in suites:
                    suite.update(eval_output)
                num_scored += collated.num_supervised_samples()
        finally:
            reset()
        if num_scored == 0:
            raise ValueError(
                f"The evaluation scored no sample on {backend.value}: the dataloader is "
                "empty, holds no key frame, cannot be iterated again, or num_samples is 0."
            )
        if results and num_scored != results[0].num_samples:
            raise ValueError(
                f"The evaluation scored {results[0].num_samples} sample(s) on "
                f"{results[0].backend.value} and {num_scored} on {backend.value}: the dataloader "
                "does not give the same batches each time."
            )
        logger.info(
            "Backend '%s' evaluated on %d %s sample(s).", backend.value, num_scored, stage.value
        )
        report = model.collect_suite_results(suites, stage)
        results.append(
            EvaluationResult(
                backend=backend,
                split=stage,
                num_samples=num_scored,
                metrics=report,
                headline_keys=headline_keys(report, suites),
            )
        )
    return results


def evaluate_tensorrt_deployment(
    model: ModuleBaseModel,
    runner: TensorRTDeploymentRunner,
    dataloader: Iterable[ModelGTBatch],
    stage: EvalStage,
    num_samples: int,
) -> list[EvaluationResult]:
    """Score the deployed function with its graphs in PyTorch and on TensorRT.

    The headline metrics of the two backends are logged side by side.

    Args:
        model: The exported model, in eval mode on the runner's device. It decodes the
            deployed outputs with ``decode_deployed_outputs()``.
        runner: The deployment on its TensorRT engines.
        dataloader: The collated batches of the split, as :func:`evaluate_predictions`, of a
            batch size the deployed function takes; several models take one sample only.
        stage: The stage whose metric suites score the runs: ``val`` or ``test``.
        num_samples: How many samples to score, -1 for the whole split.

    Returns:
        The result of the graphs in PyTorch, the reference, then the TensorRT result.

    Raises:
        ValueError: As :func:`evaluate_predictions`.
    """
    deployment = runner.deployment

    def decoded(run: DeploymentRun) -> Predict:
        """Give the predictions of the deployed function on one backend.

        Args:
            run: The deployed function on the backend.

        Returns:
            The run with its outputs decoded.
        """
        return lambda batch: model.decode_deployed_outputs(batch, run(batch))

    results = evaluate_predictions(
        model,
        {
            EvaluationBackend.DEPLOYED_TORCH: decoded(
                torch_deployment_run(deployment, runner.device)
            ),
            EvaluationBackend.TENSORRT: decoded(runner.run),
        },
        deployment.reset,
        dataloader,
        stage,
        num_samples,
    )
    log_comparison(results)
    return results
