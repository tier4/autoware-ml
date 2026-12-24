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

"""Metric lifecycle for models.

``MetricEvalMixin`` is mixed into ``BaseModel`` and drives the validation and
test metric lifecycle for a list of :class:`~autoware_ml.metrics.base.MetricSuite`
objects. The mixin decodes the raw outputs of a batch with the model's ``decode_outputs``, unless
the test step has decoded them itself, and pairs the predictions with the ground truth in
``build_eval_output``, which gives the typed
:class:`~autoware_ml.metrics.eval_output.EvalOutput`. It checks every
suite's requirements against the first batch, resets each suite at epoch start,
calls ``update`` per batch, and ``result`` at epoch end, logging under
``{split}/{prefix}/{key}``.

Each suite is cloned per stage and registered as a submodule, so Lightning moves
its state to the right device. torchmetrics owns the cross-GPU sync, which runs
inside ``result`` at epoch end.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch.nn as nn

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.detection3d.eval_output import detection3d_eval_output
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.segmentation3d.eval_output import segmentation3d_eval_output
from autoware_ml.metrics.report import MetricReport

logger = logging.getLogger(__name__)


def resolve_metric_suites(
    metric_suites: Sequence[MetricSuite] | None, metrics: Sequence[MetricSuite] | None
) -> Sequence[MetricSuite] | None:
    """The metric suites a model was given, under their name or the deprecated one.

    ``metrics`` is a deprecated alias of ``metric_suites``; it logs a warning so a
    config that still uses it shows up in the run's output.

    Args:
        metric_suites: Suites under their current name.
        metrics: Suites under the deprecated name.

    Returns:
        Whichever of the two was given, ``None`` when neither was.

    Raises:
        ValueError: If both were given.
    """
    if metrics is None:
        return metric_suites
    if metric_suites is not None:
        raise ValueError(
            "Got metric suites as both `metric_suites` and `metrics`. Pass them as "
            "`metric_suites` only, `metrics` is its deprecated name."
        )
    logger.warning(
        "Passing metric suites as `metrics` is deprecated, pass them as `metric_suites` "
        "(in a model config: `metric_suites: ${metric_suites}`)."
    )
    return metrics


class MetricEvalMixin:
    """Owns the metric suites and the validation/test epoch lifecycle."""

    def __init__(
        self,
        *args: Any,
        metric_suites: Sequence[MetricSuite] | None = None,
        metrics: Sequence[MetricSuite] | None = None,
        **kwargs: Any,
    ) -> None:
        """Clone the metric suites per stage and register them as submodules.

        Args:
            metric_suites: Suites attached from config. Empty means only losses are
                logged.
            metrics: Deprecated name of ``metric_suites``, still accepted with a logged
                warning.
            *args: Positional arguments forwarded to the next base.
            **kwargs: Keyword arguments forwarded to the next base.
        """
        super().__init__(*args, **kwargs)
        metric_suites = resolve_metric_suites(metric_suites, metrics)
        prototypes = list(metric_suites) if metric_suites else []
        for suite in prototypes:
            if not suite.prefix:
                raise ValueError(
                    f"{type(suite).__name__} has an empty prefix, every suite attached "
                    "to a model needs one so its log keys are namespaced."
                )
        prefixes = [suite.prefix for suite in prototypes]
        duplicates = sorted({prefix for prefix in prefixes if prefixes.count(prefix) > 1})
        if duplicates:
            raise ValueError(
                f"Two suites share the prefix(es) {duplicates}, their keys would merge "
                "into one namespace. Set a distinct prefix per suite."
            )
        # A suite is cloned only for stages it actually reports at, so a heavy
        # test-only suite (and its deep-copied providers) never exists at val.
        self._suites_by_stage = nn.ModuleDict(
            {
                stage.value: nn.ModuleList(
                    [
                        self._stage_clone(suite, stage)
                        for suite in prototypes
                        if suite.runs_at(stage)
                    ]
                )
                for stage in (EvalStage.VAL, EvalStage.TEST)
            }
        )

    @staticmethod
    def _stage_clone(suite: MetricSuite, stage: EvalStage) -> MetricSuite:
        clone = suite.clone()
        clone.bind_stage(stage)
        return clone

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        """Convert the raw outputs of a batch into the predictions the metrics score.

        Declared here because the evaluation step calls it. ``ModuleBaseModel`` declares it
        abstract, so only a class that mixes this one in without ``ModuleBaseModel`` gets this
        version.

        Args:
            multi_task_batch_inputs: Batch the outputs were computed from.
            outputs: Raw outputs of the model's ``forward()``.

        Returns:
            Task-level predictions.

        Raises:
            NotImplementedError: If the model does not implement it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement decode_outputs() to evaluate its outputs."
        )

    def build_eval_output(
        self, batch: ModelBatchInputs, predictions: ModelPredictions
    ) -> EvalOutput:
        """Pair the predictions of a batch with its ground truth for the metric suites.

        The default pairs the 3D detection and the 3D segmentation predictions the model
        decoded, each with the ground truth of its task, which the batch has to carry for
        every task the model predicts. Override in a model whose evaluation differs from its
        predictions, such as one that scores a task on the annotated frames only.

        Args:
            batch: Model inputs as fed to the model.
            predictions: Decoded predictions of the batch.

        Returns:
            The eval output the attached metric suites read.
        """
        return EvalOutput(
            detection3d=(
                None
                if predictions.detection3d_predictions is None
                else detection3d_eval_output(predictions, batch)
            ),
            segmentation3d=(
                None
                if predictions.segmentation3d_predictions is None
                else segmentation3d_eval_output(predictions, batch)
            ),
        )

    def _stage_suites(self, stage: EvalStage) -> nn.ModuleList:
        return self._suites_by_stage[stage.value]

    def clone_metric_suites(self, stage: EvalStage) -> list[MetricSuite]:
        """Give fresh copies of the suites that report at a stage, with empty state.

        An evaluation outside the Lightning loop accumulates into its own copies, so the
        suites of the loop keep their state.

        Args:
            stage: The stage whose suites are copied.

        Returns:
            The copies, bound to ``stage``, on the device of the model's suites.
        """
        clones = [self._stage_clone(suite, stage) for suite in self._stage_suites(stage)]
        for clone in clones:
            clone.reset()
        return clones

    def update_metric_suites(
        self, suites: Iterable[MetricSuite], eval_output: EvalOutput, batch_idx: int
    ) -> None:
        """Accumulate the eval output of one batch into metric suites of this model.

        Args:
            suites: The suites to update.
            eval_output: The eval output of the batch.
            batch_idx: Index of the batch in its run; the first one is checked against what the
                suites read.

        Raises:
            ValueError: When a suite needs a part the first eval output lacks; it names the
                suite, the missing parts and the model.
        """
        for suite in suites:
            if batch_idx == 0:
                missing = suite.requirements().check_requirements(eval_output)
                if missing:
                    raise ValueError(
                        f"Suite {type(suite).__name__!r} needs {list(missing)}, found neither in "
                        f"the predictions of {type(self).__name__} nor in the batch."
                    )
            suite.update(eval_output)

    @staticmethod
    def collect_suite_results(suites: Iterable[MetricSuite], stage: EvalStage) -> MetricReport:
        """Compute the result of every suite into one report, each under its prefix.

        Args:
            suites: The suites to compute, after their last update. In a distributed run each
                holds the batches of its rank and is synced here, so every rank has to make the
                call.
            stage: The stage the suites report for.

        Returns:
            The values of every suite, keyed under the suite's prefix.

        Raises:
            ValueError: When two suites report the same key.
        """
        report = MetricReport()
        for suite in suites:
            report.merge(suite.result(stage), prefix=suite.prefix)
        return report

    def on_validation_epoch_start(self) -> None:
        """Reset the validation metric state for a fresh epoch."""
        for suite in self._stage_suites(EvalStage.VAL):
            suite.reset()

    def on_test_epoch_start(self) -> None:
        """Reset the test metric state for a fresh epoch."""
        for suite in self._stage_suites(EvalStage.TEST):
            suite.reset()

    def on_validation_batch_end(
        self, outputs: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """Accumulate one validation batch into every suite.

        Args:
            outputs: Raw forward outputs of the batch.
            batch: Collated batch as fed to the model.
            batch_idx: Batch index within the epoch.
            dataloader_idx: Dataloader index, part of the Lightning signature.
        """
        self._update_metrics(EvalStage.VAL, outputs, batch, batch_idx)

    def on_test_batch_end(
        self, outputs: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """Accumulate one test batch into every suite.

        Args:
            outputs: Raw forward outputs of the batch, or its predictions under
                ``"predictions"`` when the step decoded them itself.
            batch: Collated batch as fed to the model.
            batch_idx: Batch index within the epoch.
            dataloader_idx: Dataloader index, part of the Lightning signature.
        """
        self._update_metrics(EvalStage.TEST, outputs, batch, batch_idx)

    def on_validation_epoch_end(self) -> None:
        """Combine, compute, and log the validation metrics."""
        self._log_metrics(EvalStage.VAL)

    def on_test_epoch_end(self) -> None:
        """Combine, compute, and log the test metrics."""
        self._log_metrics(EvalStage.TEST)

    def _update_metrics(self, stage: EvalStage, outputs: Any, batch: Any, batch_idx: int) -> None:
        suites = self._stage_suites(stage)
        if not len(suites):
            return
        if not isinstance(outputs, Mapping):
            outputs = {"model_outputs": outputs}
        if "predictions" in outputs:
            predictions = outputs["predictions"]
        else:
            predictions = self.decode_outputs(batch, outputs.get("model_outputs", outputs))
        eval_output = self.build_eval_output(batch, predictions)
        self.update_metric_suites(suites, eval_output, batch_idx)

    def _log_metrics(self, stage: EvalStage) -> None:
        report = self.collect_suite_results(self._stage_suites(stage), stage)
        if not len(report):
            return
        # Values are already global and identical on every rank after sync, so no sync_dist.
        self.log_dict(report.to_log_dict(stage.value), on_step=False, on_epoch=True, logger=True)
