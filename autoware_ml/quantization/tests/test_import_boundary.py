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

"""Tests that a model can be imported without loading the quantization library."""

from __future__ import annotations

import subprocess
import sys
import unittest


class TestImportBoundary(unittest.TestCase):
    """The model base, the rules and the config load without modelopt; the plan loads it."""

    def loads_modelopt(self, statement: str) -> bool:
        """Run ``statement`` in a fresh interpreter and report whether modelopt got imported.

        Args:
            statement: The import statement to run.

        Returns:
            Whether ``modelopt`` is in ``sys.modules`` afterwards.
        """
        result = subprocess.run(
            [sys.executable, "-c", f"{statement}\nimport sys\nprint('modelopt' in sys.modules)\n"],
            capture_output=True,
            check=True,
            text=True,
        )
        return result.stdout.splitlines()[-1] == "True"

    def test_importing_the_model_base_does_not_load_modelopt(self) -> None:
        """Test that the base class of every model loads without modelopt.

        Input: ``import autoware_ml.models.module_base_model`` in a fresh interpreter.
        Expected: ``modelopt`` is not imported.
        Check: ``sys.modules`` of the interpreter.
        """
        self.assertFalse(self.loads_modelopt("import autoware_ml.models.module_base_model"))

    def test_the_rules_and_config_modules_do_not_load_modelopt(self) -> None:
        """Test that the rules and the config schema load without modelopt.

        Input: imports of ``QuantRules`` and ``QuantizationConfig`` in fresh interpreters.
        Expected: ``modelopt`` is not imported by either.
        Check: ``sys.modules`` of each interpreter.
        """
        self.assertFalse(
            self.loads_modelopt("from autoware_ml.quantization.rules import QuantRules")
        )
        self.assertFalse(
            self.loads_modelopt("from autoware_ml.quantization.config import QuantizationConfig")
        )

    def test_the_plan_loads_modelopt(self) -> None:
        """Test that the module building the quantized tree is where modelopt gets loaded.

        Input: an import of ``prepare_quantized_tree`` in a fresh interpreter.
        Expected: ``modelopt`` is imported.
        Check: ``sys.modules`` of the interpreter.
        """
        self.assertTrue(
            self.loads_modelopt("from autoware_ml.quantization.plan import prepare_quantized_tree")
        )
