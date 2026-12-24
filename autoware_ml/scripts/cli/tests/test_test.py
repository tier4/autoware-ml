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

"""Unit tests for the test entrypoint."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from lightning.pytorch.callbacks import Timer
from omegaconf import OmegaConf
from pydantic import ValidationError

from autoware_ml.deployment.evaluation.deployed_test_callback import DeployedTest
from autoware_ml.scripts.cli import test as test_script


class TestDeployedTestSection(unittest.TestCase):
    """A ``deployed_test`` section makes the entrypoint score the deployed function."""

    def setUp(self) -> None:
        """Replace everything the entrypoint builds from a config."""
        self.built = {
            name: self._replace(name)
            for name in (
                "build_datamodule",
                "build_data_preprocessor",
                "build_model",
                "instantiate_trainer",
            )
        }

    def _replace(self, name: str) -> MagicMock:
        """Replace a function of the entrypoint for the test.

        Args:
            name: The function.

        Returns:
            The mock that stands for it.
        """
        patcher = patch.object(test_script, name)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _run(self, sections: Mapping[str, Mapping[str, str]]) -> None:
        """Run the evaluation of a config with one callback.

        Args:
            sections: The sections added to the config.
        """
        callback = {"_target_": "lightning.pytorch.callbacks.Timer"}
        cfg = OmegaConf.create(
            {
                "trainer": {},
                "callbacks": {"timer": callback},
                "experiment_run_dir": "work",
                **sections,
            }
        )
        test_script.run_evaluation(cfg, [Path("best.ckpt")], run=None, trainer_logger=None)

    def test_the_section_adds_the_callback_to_the_configured_ones(self) -> None:
        """Test that the trainer gets the callback for a config with the section only.

        Input: a config with one callback, without and with a ``deployed_test`` section.
        Expected: the trainer gets the configured callback, and :class:`DeployedTest` after it
            when the config has the section.
        Check: the types of the callbacks handed to the trainer.
        """
        for sections, expected in (
            ({}, [Timer]),
            ({"deployed_test": {"backend": "deployed_torch"}}, [Timer, DeployedTest]),
        ):
            with self.subTest(sections=sections):
                self._run(sections)
                _, callbacks, _, _ = self.built["instantiate_trainer"].call_args.args
                self.assertEqual([type(callback) for callback in callbacks], expected)

    def test_a_wrong_section_stops_the_run_before_anything_is_built(self) -> None:
        """Test that a mistake in the section does not cost the time to load the split.

        Input: the TensorRT backend without a directory of engines.
        Expected: a validation error, before the data module and the model are built.
        Check: the raised error and that nothing was built.
        """
        with self.assertRaisesRegex(ValidationError, "artifacts_dir"):
            self._run({"deployed_test": {"backend": "tensorrt"}})
        for name, mock in self.built.items():
            with self.subTest(name=name):
                mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
