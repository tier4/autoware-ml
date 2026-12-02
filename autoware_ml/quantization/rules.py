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

"""A model's quantization declaration.

Every model imports this module, so it must not import modelopt or the modules that do.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from autoware_ml.quantization.config import VALID_MODULE_KINDS, Precision


@dataclass(frozen=True)
class QuantRules:
    """Which module kinds may be quantized in which submodules of a model.

    The kinds are facts of the architecture, so the model declares them in code; the
    config's ``skip_quantize`` only subtracts from them.

    Attributes:
        quantize_submodules: Dotted submodule path -> module kinds to quantize inside it:
            either ``("conv", "linear")`` at the config's ``default_precision``, or
            ``{"conv": "int8", "linear": "fp8"}`` with a precision per kind (``None`` for
            the default).
    """

    quantize_submodules: Mapping[str, tuple[str, ...] | Mapping[str, str | None]]

    def __post_init__(self) -> None:
        """Reject an unknown module kind or precision.

        Raises:
            ValueError: When a submodule declares a kind or a precision that does not exist.
        """
        for submodule_name, kinds in self.quantize_submodules.items():
            unknown = set(kinds) - set(VALID_MODULE_KINDS)
            if unknown:
                raise ValueError(
                    f"QuantRules submodule {submodule_name!r} declares unknown module kind(s) "
                    f"{sorted(unknown)}; valid kinds: {list(VALID_MODULE_KINDS)}."
                )
        for submodule_name in self.quantize_submodules:
            self.resolved_kinds(submodule_name, Precision.INT8)

    def resolved_kinds(
        self, submodule_name: str, default_precision: Precision
    ) -> Mapping[str, Precision]:
        """Give each kind of a submodule its precision.

        Args:
            submodule_name: A key of ``quantize_submodules``.
            default_precision: Precision of the kinds that declare none.

        Returns:
            Module kind -> precision.
        """
        kinds = self.quantize_submodules[submodule_name]
        if isinstance(kinds, Mapping):
            return {
                kind: (Precision(name) if name is not None else default_precision)
                for kind, name in kinds.items()
            }
        return {kind: default_precision for kind in kinds}
