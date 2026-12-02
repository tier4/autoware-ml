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

"""Precision conversion of an exported graph, with the fp16 path chosen from the graph.

A graph with runtime plugin ops takes
:func:`~autoware_ml.deployment.onnx.precision.cast_graph_to_fp16`, which keeps fp32 the inputs
a plugin reads as fp32. Other graphs take
:func:`autoware_ml.utils.onnx_precision.convert_onnx_precision`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import onnx

from autoware_ml.deployment.onnx.inspect import custom_op_domains
from autoware_ml.deployment.onnx.precision import cast_graph_to_fp16
from autoware_ml.utils.onnx_precision import OnnxPrecision
from autoware_ml.utils.onnx_precision import convert_onnx_precision as convert_plain_onnx_precision

logger = logging.getLogger(__name__)


def convert_onnx_precision(onnx_path: str | Path, precision: OnnxPrecision) -> Path:
    """Convert an exported fp32 ONNX to the requested precision, in place.

    Args:
        onnx_path: ONNX file to convert.
        precision: Precision to convert to; only fp16 has a conversion.

    Returns:
        Path of the converted file.

    Raises:
        ValueError: For a precision without a conversion.
    """
    if precision != OnnxPrecision.FP16:
        raise ValueError(f"No conversion implemented for precision '{precision}'.")
    onnx_path = Path(onnx_path)
    domains = custom_op_domains(onnx.load(str(onnx_path), load_external_data=False))
    if not domains:
        return convert_plain_onnx_precision(onnx_path, precision)
    logger.info(
        "Converting %s to fp16 with the plugin-aware cast (plugin domains: %s).",
        onnx_path.name,
        ", ".join(domains),
    )
    cast_graph_to_fp16(onnx_path)
    return onnx_path
