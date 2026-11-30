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

"""Lightning callback for quantization-aware training."""

from __future__ import annotations

import logging
import math

import lightning as L
from modelopt.torch.quantization.nn import TensorQuantizer

from autoware_ml.quantization.checkpoint import QuantizationDescription, attach_quantization
from autoware_ml.quantization.config import Mode, QuantizationConfig
from autoware_ml.quantization.core.calibration import Calibrator, default_calib_forward
from autoware_ml.quantization.core.quantizer_state import (
    count_quantizers,
    disable_quantizers_in,
    validate_quantizer_amax,
)
from autoware_ml.quantization.plan import PreparedTree, prepare_quantized_tree

logger = logging.getLogger(__name__)


class QATCallback(L.Callback):
    """Turn a training run into a quantization-aware fine-tune with frozen ``amax``.

    The tree is quantized before the optimizer is built, calibrated once before the first
    weight update, and every checkpoint Lightning saves embeds its quantization description.
    The calibrated scales stay fixed; only the weights train, through the straight-through
    estimator.
    """

    def __init__(self, quantization_config: QuantizationConfig) -> None:
        """Initialize the callback.

        Args:
            quantization_config: The ``quantization`` section, with ``mode: qat``.

        Raises:
            ValueError: When the section is not a QAT one.
        """
        if quantization_config.mode is not Mode.QAT or quantization_config.qat is None:
            raise ValueError(
                "QATCallback requires quantization.mode='qat' with a qat block "
                f"(got mode={quantization_config.mode.value!r})."
            )
        self.config = quantization_config
        self._prepared: PreparedTree | None = None
        self._calibrated = False

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        """Quantize the module tree and freeze its unquantized layers, for ``fit`` only.

        Args:
            trainer: The trainer about to fit.
            pl_module: The floating-point model.
            stage: The Lightning stage being set up.

        Raises:
            RuntimeError: For more than one device, a precision other than ``32-true``, a
                resumed run or a tree that is already quantized.
        """
        if stage != "fit":
            return
        if trainer.num_devices > 1 or trainer.world_size > 1:
            raise RuntimeError(
                "QAT supports single-device training only: the callback changes the module "
                "tree, which each rank would have to do identically. Run on one GPU."
            )
        if str(trainer.precision) != "32-true":
            raise RuntimeError(
                "QAT requires full precision (trainer.precision='32-true'), got "
                f"'{trainer.precision}': the calibrated scales are for fp32 activations."
            )
        if trainer.ckpt_path:
            raise RuntimeError(
                "QAT does not support resume: Lightning would restore the state into the "
                "unquantized module tree. Start from --weights, a floating-point checkpoint."
            )
        if any(isinstance(module, TensorQuantizer) for module in pl_module.modules()):
            raise RuntimeError(
                "QATCallback: the module tree is already quantized. QAT starts from a "
                "floating-point checkpoint and inserts the quantizers itself."
            )

        self._prepared = prepare_quantized_tree(pl_module, self.config)
        pl_module.train()
        if self.config.qat.freeze_unquantized:
            self._freeze_unquantized(pl_module, self._prepared.skip_names)

    @staticmethod
    def _freeze_unquantized(pl_module: L.LightningModule, skip_names: frozenset[str]) -> None:
        """Stop the gradients of the ``skip_quantize`` modules.

        An unquantized layer is not held to its calibrated range, so training it moves its
        output past the frozen ``amax`` of the layers after it. Called before the optimizer
        is built, so that weight decay cannot move the parameters either.

        Args:
            pl_module: The prepared model.
            skip_names: Names of the ``skip_quantize`` modules and their descendants.
        """
        modules = dict(pl_module.named_modules())
        frozen = 0
        for name in skip_names:
            for parameter in modules[name].parameters():
                if parameter.requires_grad:
                    parameter.requires_grad_(False)
                    frozen += 1
        logger.info(
            "QATCallback: froze %d parameter tensor(s) of %d skip_quantize module(s).",
            frozen,
            len(skip_names),
        )

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Calibrate once, at the start of epoch 0, before any weight update.

        Args:
            trainer: The fitting trainer.
            pl_module: The prepared model.

        Raises:
            RuntimeError: When ``setup("fit")`` did not prepare the tree.
        """
        if self._prepared is None:
            raise RuntimeError("QATCallback: setup('fit') did not run, the tree is not prepared.")
        if trainer.current_epoch != 0 or self._calibrated:
            return

        qat = self.config.qat
        # The validation loader, as in PTQ: training augmentation would skew the statistics.
        dataloader = trainer.datamodule.val_dataloader()
        batch_size = dataloader.batch_size or 1
        num_batches = math.ceil(qat.calibrate_samples / batch_size)
        logger.info(
            "QATCallback: calibrating on the validation dataloader, %d samples in %d batches "
            "(batch_size=%d).",
            qat.calibrate_samples,
            num_batches,
            batch_size,
        )
        Calibrator(pl_module).calibrate(
            dataloader,
            num_batches=num_batches,
            calibration=self.config.calibration,
            forward_fn=default_calib_forward,
        )
        # Calibration leaves the module in eval mode.
        pl_module.train()
        disable_quantizers_in(pl_module, self._prepared.skip_names)
        validate_quantizer_amax(pl_module)
        self._calibrated = True

    def on_save_checkpoint(
        self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, object]
    ) -> None:
        """Embed the quantization description into a checkpoint Lightning is saving.

        Args:
            trainer: The fitting trainer.
            pl_module: The prepared model.
            checkpoint: The checkpoint about to be written.
        """
        if self._prepared is None:
            return
        attach_quantization(
            checkpoint,
            QuantizationDescription(
                config=self.config, placement_record=self._prepared.placement_record
            ),
        )

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Log the quantizer counts after training.

        Args:
            trainer: The trainer that fitted.
            pl_module: The trained model.
        """
        if self._prepared is None:
            return
        counts = count_quantizers(pl_module)
        logger.info(
            "QATCallback: training complete. Quantizers: %d enabled, %d disabled, %d total.",
            counts.enabled,
            counts.disabled,
            counts.total,
        )
