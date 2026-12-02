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

"""Load checkpoints into a freshly built model, rebuilding the tree of a quantized one."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import torch

from autoware_ml.quantization.checkpoint import QuantizationDescription, find_quantization
from autoware_ml.quantization.core.quantizer_state import (
    disable_quantizers_in,
    validate_quantizer_amax,
)
from autoware_ml.quantization.plan import prepare_quantized_tree
from autoware_ml.utils.checkpoints import apply_matching_weights

logger = logging.getLogger(__name__)


def _load_into_prepared_tree(
    model: torch.nn.Module, weight_paths: Sequence[Path], map_location: torch.device
) -> set[str]:
    """Load checkpoints into an already prepared quantized tree.

    ``apply_matching_weights`` is not used here: it filters the checkpoint by the model's
    keys first, and a fresh quantizer has no ``_amax`` key yet.

    Args:
        model: The model with its quantized tree prepared.
        weight_paths: The checkpoint files, loaded in order.
        map_location: Device the tensors are loaded to.

    Returns:
        The model keys the checkpoints provided.
    """
    loaded_keys: set[str] = set()
    for weight_path in weight_paths:
        checkpoint = torch.load(str(weight_path), map_location=map_location, weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        loaded_keys.update(set(state_dict.keys()) - set(unexpected))
        logger.info(
            "Loaded checkpoint %s (%d tensors; %d missing here, %d unexpected)",
            weight_path,
            len(state_dict) - len(unexpected),
            len(missing),
            len(unexpected),
        )
        if unexpected:
            logger.warning("Unexpected checkpoint keys (first 10): %s", list(unexpected)[:10])
    return loaded_keys


def load_quantized_model(
    model: torch.nn.Module,
    weight_paths: Sequence[Path],
    description: QuantizationDescription,
    device: torch.device,
    *,
    enforce_full_coverage: bool = True,
) -> torch.nn.Module:
    """Rebuild the quantized tree of ``description`` in a freshly built model and load the weights.

    Args:
        model: The freshly built floating-point model; prepared in place.
        weight_paths: The checkpoint files, loaded in order.
        description: The description embedded in the quantized checkpoint.
        device: Device the model ends up on.
        enforce_full_coverage: Raise when a model key is in none of the checkpoints,
            instead of logging it.

    Returns:
        The model on ``device``, in eval mode.

    Raises:
        RuntimeError: When the rebuilt tree does not match the embedded placement record,
            when ``enforce_full_coverage`` is set and a key is uncovered, or when an enabled
            quantizer has no usable ``amax`` after loading.
    """
    config = description.config
    logger.info(
        "Rebuilding the quantized tree from the checkpoint's description "
        "(mode=%s, skip_quantize=%s)",
        config.mode,
        list(config.skip_quantize),
    )
    prepared = prepare_quantized_tree(model, config)
    prepared.placement_record.verify_matches(
        description.placement_record, source="the checkpoint's embedded placement record"
    )

    loaded_keys = _load_into_prepared_tree(model, weight_paths, map_location=device)
    uncovered = sorted(set(model.state_dict().keys()) - loaded_keys)
    if uncovered and enforce_full_coverage:
        raise RuntimeError(
            f"Model has {len(uncovered)} parameter(s) not covered by any checkpoint: "
            f"{', '.join(uncovered[:20])}{' ...' if len(uncovered) > 20 else ''}. "
            "Supply additional --weights or a checkpoint that includes these keys."
        )
    if uncovered:
        logger.warning(
            "%d model parameter(s) not covered by the checkpoint(s) (first: %s).",
            len(uncovered),
            ", ".join(uncovered[:5]),
        )

    model.to(device)
    model.eval()
    # Disabled before validating: the skip_quantize quantizers were never calibrated.
    disable_quantizers_in(model, prepared.skip_names)
    validate_quantizer_amax(model)
    logger.info("Quantized checkpoint loaded successfully")
    return model


def load_model_weights(
    model: torch.nn.Module,
    weight_paths: str | Path | Sequence[str | Path],
    device: torch.device,
    *,
    set_eval: bool = True,
    enforce_full_coverage: bool = True,
    skip_mismatched_shapes: bool = False,
    allow_quantized: bool = True,
) -> None:
    """Load ``--weights`` into a freshly built model, quantized or not.

    A quantized checkpoint rebuilds its tree through :func:`load_quantized_model`; any other
    goes through :func:`~autoware_ml.utils.checkpoints.apply_matching_weights`.

    Args:
        model: The freshly built model.
        weight_paths: One checkpoint file or several, loaded in order.
        device: Device the model ends up on.
        set_eval: Whether the model is left in eval mode.
        enforce_full_coverage: Raise when a model key is in none of the checkpoints.
        skip_mismatched_shapes: Skip checkpoint tensors of another shape; floating-point
            checkpoints only.
        allow_quantized: Whether a quantized checkpoint may be loaded; ``False`` for a
            caller that needs the floating-point model.

    Raises:
        ValueError: When a quantized checkpoint is given and ``allow_quantized`` is unset or
            ``skip_mismatched_shapes`` is set.
    """
    if isinstance(weight_paths, (str, Path)):
        weight_paths = [weight_paths]
    weight_paths = [Path(path) for path in weight_paths]
    quantized = find_quantization(weight_paths)
    if quantized is None:
        apply_matching_weights(
            model,
            weight_paths,
            map_location=device,
            device=device,
            set_eval=set_eval,
            enforce_full_coverage=enforce_full_coverage,
            skip_mismatched_shapes=skip_mismatched_shapes,
            logger=logger,
        )
        return
    path, description = quantized
    if not allow_quantized:
        raise ValueError(
            f"{path} is a quantized checkpoint (mode={description.config.mode}), which cannot "
            "be used here: the floating-point model is needed. Pass the floating-point "
            "checkpoint; a quantized one is for deploy and test."
        )
    if skip_mismatched_shapes:
        raise ValueError(
            f"{path} is a quantized checkpoint: its weights must match the quantized tree "
            "rebuilt from its description exactly, so --skip-mismatched-weights cannot apply."
        )
    logger.info(
        "Quantized checkpoint detected (%s, mode=%s): rebuilding the quantized tree from "
        "its embedded description.",
        path,
        description.config.mode,
    )
    load_quantized_model(
        model, weight_paths, description, device, enforce_full_coverage=enforce_full_coverage
    )
    if not set_eval:
        model.train()
