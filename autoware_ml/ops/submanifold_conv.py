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

"""Submanifold sparse convolution: t4sparse, with spconv where t4sparse has no kernel.

Both layers share the constructor, the KRSC weight layout and the parameter
names, so checkpoints are interchangeable. t4sparse runs under autocast and for
16-bit features on CUDA; spconv runs everything else, in the dtype of its weights.
"""

from __future__ import annotations

from autoware_ml.ops.submanifold_conv_spconv import SpconvSubMConv3d
from autoware_ml.ops.submanifold_conv_t4sparse import T4SparseSubMConv3d

__all__ = ["SpconvSubMConv3d", "SubMConv3d", "T4SparseSubMConv3d"]

SubMConv3d = T4SparseSubMConv3d
