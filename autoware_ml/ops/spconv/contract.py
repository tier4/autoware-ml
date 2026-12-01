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

"""The ONNX ABI of the ``autoware_tensorrt_plugins`` sparse-convolution nodes.

Domain, op names, input slots and attribute values, shared by the export symbolics and the
ONNX passes (source: autoware_universe ``perception/autoware_tensorrt_plugins``).
"""

from __future__ import annotations

AUTOWARE_DOMAIN = "autoware"

GET_INDICE_PAIRS_OP = "GetIndicePairs"
INDICE_CONV_OP = "IndiceConv"
GET_INDICE_PAIRS_IMPLICIT_GEMM_OP = "GetIndicePairsImplicitGemm"
IMPLICIT_GEMM_OP = "ImplicitGemm"


def qualified(op_type: str) -> str:
    """``domain::op`` as ``torch.onnx`` symbolics spell a custom op."""
    return f"{AUTOWARE_DOMAIN}::{op_type}"


#: ``ImplicitGemm`` inputs: features, weight, pair_fwd, pair_mask and mask_argsort. A node with
#: a bias or quantization scales takes all seven: slot 5 the per-output-channel weight scale
#: (FP32 ``[C_out]``, or ``[0]`` on a layer that is not quantized) and slot 6 the bias (FP32
#: ``[C_out]``, or ``[0]``). spconv and t4sparse share this layout; the six-input bias form the
#: spconv plugin also accepts is refused by t4sparse, so nothing here writes it.
IMPLICIT_GEMM_BASE_INPUTS = 5
IMPLICIT_GEMM_INPUTS = 7
IMPLICIT_GEMM_WEIGHT_SCALE_SLOT = 5
IMPLICIT_GEMM_BIAS_SLOT = 6

#: ``ImplicitGemm`` attributes the ONNX passes write; the symbolics emit them by name.
ACT_TYPE_ATTR = "act_type"
INPUT_SCALE_ATTR = "input_scale"
OUTPUT_SCALE_ATTR = "output_scale"
#: The type a quantized node writes. Required on a quantized node: it also tells this layout
#: from the INT8 layouts before it, whose slots 5 and 6 differ.
OUTPUT_TYPE_ATTR = "output_type"
OUTPUT_TYPE_FP16 = "f16"
#: ``GetIndicePairsImplicitGemm`` attribute: whether the plugin argsorts the pair masks.
DO_SORT_ATTR = "do_sort"

#: ``ImplicitGemm.act_type`` values; the plugin mirrors cumm's ``tv::gemm::Activation``.
ACT_NONE = 0
ACT_RELU = 1

#: The input slots both plugins read as ``float*``, keyed by the node's input count: slots 5
#: and 6 of the seven-input form. A precision cast must leave them fp32 whatever it does to the
#: rest of the graph.
IMPLICIT_GEMM_FP32_INPUT_SLOTS: dict[int, tuple[int, ...]] = {
    IMPLICIT_GEMM_INPUTS: (IMPLICIT_GEMM_WEIGHT_SCALE_SLOT, IMPLICIT_GEMM_BIAS_SLOT)
}
