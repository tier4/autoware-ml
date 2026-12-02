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

"""PTQ calibration: modelopt's calibrators driven by the framework's own forward loop."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, TypeVar

import torch
from modelopt.torch.quantization import calib
from modelopt.torch.quantization.model_calib import enable_stats_collection, smoothquant
from modelopt.torch.quantization.nn import TensorQuantizer
from torch import nn

from autoware_ml.quantization.config import CalibrationConfig, CalibrationMethod

if TYPE_CHECKING:
    from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
    from autoware_ml.models.module_base_model import ModuleBaseModel

logger = logging.getLogger(__name__)

BatchT = TypeVar("BatchT")


class Calibrator:
    """PTQ calibration of a model whose quantized tree is already prepared."""

    def __init__(self, model: nn.Module) -> None:
        """Hold the model to calibrate.

        Args:
            model: The prepared model.
        """
        self.model = model

    @staticmethod
    @contextmanager
    def nondeterministic_algorithms_allowed() -> Iterator[None]:
        """Lift ``torch.use_deterministic_algorithms`` inside the block.

        The histogram calibrator uses ``torch.histc``, which has no deterministic CUDA kernel
        and raises when a deterministic run turned the flag on.

        Yields:
            Nothing.
        """
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(False)
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    def enabled_quantizers(self) -> Iterator[TensorQuantizer]:
        """Iterate over the enabled quantizers of the model.

        Yields:
            Each enabled quantizer.
        """
        for module in self.model.modules():
            if isinstance(module, TensorQuantizer) and not module._disabled:
                yield module

    def run_batches(
        self,
        dataloader: Iterable[BatchT],
        num_batches: int,
        forward_fn: Callable[[nn.Module, BatchT], None],
        model: nn.Module,
    ) -> None:
        """Run the first ``num_batches`` batches through ``model`` without gradients.

        A failing batch raises: skipping it would calibrate on less data than configured.

        Args:
            dataloader: Source of the calibration batches.
            num_batches: Number of batches to run.
            forward_fn: Moves a batch to the model's device and runs the forward.
            model: The model to run; modelopt passes it back to the loop it is given.
        """
        model.eval()
        with torch.no_grad(), self.nondeterministic_algorithms_allowed():
            for index, batch in enumerate(dataloader):
                if index >= num_batches:
                    break
                forward_fn(model, batch)
                if (index + 1) % 50 == 0 or index + 1 == num_batches:
                    logger.info("Calibrating: batch %d / %d", index + 1, num_batches)

    def collect_stats(
        self,
        dataloader: Iterable[BatchT],
        num_batches: int,
        forward_fn: Callable[[nn.Module, BatchT], None],
    ) -> None:
        """Collect statistics with the calibrators on and the fake quantization off.

        Args:
            dataloader: Source of the calibration batches.
            num_batches: Number of batches to run.
            forward_fn: Moves a batch to the model's device and runs the forward.
        """
        enable_stats_collection(self.model)
        self.run_batches(dataloader, num_batches, forward_fn, self.model)

    def compute_amax(self, calibration: CalibrationConfig) -> None:
        """Load ``amax`` from every enabled quantizer's calibrator and quantize again.

        Args:
            calibration: The method the histogram calibrators compute ``amax`` with.
        """
        for quantizer in self.enabled_quantizers():
            if quantizer._calibrator is None:
                continue
            if not isinstance(quantizer._calibrator, calib.HistogramCalibrator):
                quantizer.load_calib_amax(strict=False)
            elif calibration.method is CalibrationMethod.PERCENTILE:
                quantizer.load_calib_amax(
                    "percentile", percentile=calibration.percentile, strict=False
                )
            else:
                quantizer.load_calib_amax(calibration.method.value, strict=False)
            quantizer.enable_quant()
            quantizer.disable_calib()

    def calibrate(
        self,
        dataloader: Iterable[BatchT],
        num_batches: int,
        calibration: CalibrationConfig,
        *,
        forward_fn: Callable[[nn.Module, BatchT], None],
    ) -> None:
        """Calibrate on ``num_batches`` batches with ``calibration.method``.

        Args:
            dataloader: Source of the calibration batches.
            num_batches: Number of batches to run.
            calibration: The calibration method and its knob.
            forward_fn: Moves a batch to the model's device and runs the forward.
        """
        logger.info("Starting calibration with %d batches, %s", num_batches, calibration.describe())
        if calibration.method is CalibrationMethod.SMOOTHQUANT:
            smoothquant(
                self.model,
                partial(self.run_batches, dataloader, num_batches, forward_fn),
                alpha=calibration.smoothquant_alpha,
            )
        else:
            self.collect_stats(dataloader, num_batches, forward_fn)
            self.compute_amax(calibration)
        logger.info(
            "Calibration complete. %d quantizers calibrated.",
            sum(1 for _ in self.enabled_quantizers()),
        )


def default_calib_forward(model: ModuleBaseModel, batch: ModelGTBatch) -> None:
    """Move a batch to the model's device, preprocess it and run the forward, without the loss.

    Args:
        model: The model being calibrated.
        batch: A collated batch from the dataloader.
    """
    batch = model.transfer_batch_to_device(batch, model.device, dataloader_idx=0)
    model(model.on_after_batch_transfer(batch, dataloader_idx=0))
