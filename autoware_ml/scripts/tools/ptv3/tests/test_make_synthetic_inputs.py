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

"""Tests for the synthetic PTv3 inputs entrypoint."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch


class TestEntrypoint(unittest.TestCase):
    """Unit tests for the module entrypoint."""

    def test_module_runs_hydra_main(self) -> None:
        """
        Input: ``python -m autoware_ml.scripts.tools.ptv3.make_synthetic_inputs --help``.
        Expected: the module starts its Hydra main.
        Check: exit code 0 and Hydra's help text.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "autoware_ml.scripts.tools.ptv3.make_synthetic_inputs",
                "--help",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Powered by Hydra", result.stdout)

    @unittest.skipUnless(torch.cuda.is_available(), "the tool builds the model on CUDA")
    def test_writes_the_inputs_of_every_graph(self) -> None:
        """
        Input: the bundled nuScenes multi-task PTv3 config with random weights and 512 to 1 voxels
            per stage.
        Expected: the module builds the model, derives the export specs and writes each graph's
            inputs, so a change to what ``build_export_specs`` requires breaks this test.
        Check: exit code 0 and a ``shapes.txt`` per deployment graph.
        """
        with tempfile.TemporaryDirectory() as out:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "autoware_ml.scripts.tools.ptv3.make_synthetic_inputs",
                    "--config-name",
                    "tasks/multi/ptv3/nuscenes/voxel005_b16_100e_nuscenes_51m",
                    "+target_neighbors=[8,8,8,8,8]",
                    "+voxel_counts=[512,64,8,2,1]",
                    f"+out={out}",
                    f"hydra.run.dir={Path(out) / 'hydra'}",
                ],
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            for graph in ("ptv3_encoder", "ptv3_seg3d_head", "ptv3_det3d_head"):
                self.assertTrue((Path(out) / graph / "shapes.txt").is_file(), graph)


if __name__ == "__main__":
    unittest.main()
