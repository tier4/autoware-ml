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

"""Unit tests for the checkpoint locator and the run pointer."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

from autoware_ml.resume.checkpoint_locator import (
    CheckpointLocator,
    NoLoadableCheckpointError,
    RunPointer,
)

_COMPLETE_STATE = {"state_dict": {}, "optimizer_states": [], "loops": {}}


class TestCheckpointLocator(unittest.TestCase):
    """Unit tests for CheckpointLocator."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)

    def _save(self, name: str, payload: dict, mtime: float) -> Path:
        """Write a checkpoint with a given modification time."""
        path = self.root / name
        torch.save(payload, path)
        os.utime(path, (mtime, mtime))
        return path

    def test_missing_directory_has_no_checkpoint(self) -> None:
        """Test that a directory that does not exist yields nothing."""
        locator = CheckpointLocator(self.root / "missing")

        self.assertEqual(locator.candidates(), [])
        self.assertIsNone(locator.find_latest())

    def test_directory_without_checkpoint_files_has_no_checkpoint(self) -> None:
        """Test that an existing directory without any checkpoint file yields nothing.

        Input: A directory holding only a file of another type, as before a run's first save.
        Expected: No checkpoint, so the launch starts a fresh run.
        Check: The return value of find_latest.
        """
        (self.root / "notes.txt").write_text("not a checkpoint\n")

        self.assertIsNone(CheckpointLocator(self.root).find_latest())

    def test_checkpoint_files_that_do_not_load_raise(self) -> None:
        """Test that checkpoint files of which none loads fail the search instead of a fresh start.

        Input: A directory with a truncated last.ckpt and a file missing the optimizer state,
            then one with only a last.ckpt link whose target is gone.
        Expected: An error naming the directory, never None.
        Check: The raised error.
        """
        self._save("incomplete.ckpt", {"state_dict": {}}, time.time())
        (self.root / "last.ckpt").write_bytes(b"truncated by a kill")
        with self.assertRaisesRegex(NoLoadableCheckpointError, str(self.root)):
            CheckpointLocator(self.root).find_latest()

        dangling = self.root / "dangling"
        dangling.mkdir()
        (dangling / "last.ckpt").symlink_to("gone.ckpt")
        with self.assertRaisesRegex(NoLoadableCheckpointError, str(dangling)):
            CheckpointLocator(dangling).find_latest()

    def test_read_errors_other_than_a_corrupt_file_propagate(self) -> None:
        """Test that a filesystem error is raised instead of skipping the file.

        Input: A complete checkpoint whose read fails with a permission error.
        Expected: The permission error, the file is not treated as corrupt.
        Check: The raised error.
        """
        path = self._save("periodic.ckpt", _COMPLETE_STATE, time.time())
        with mock.patch(
            "autoware_ml.resume.checkpoint_locator.torch.load", side_effect=PermissionError(path)
        ):
            with self.assertRaises(PermissionError):
                CheckpointLocator(self.root).find_latest()

    def test_candidates_try_last_first_then_newest_first(self) -> None:
        """Test that last.ckpt's target leads and is not repeated, the rest by age."""
        now = time.time()
        old = self._save("old.ckpt", _COMPLETE_STATE, now - 30)
        linked = self._save("linked.ckpt", _COMPLETE_STATE, now - 20)
        new = self._save("new.ckpt", _COMPLETE_STATE, now - 10)
        (self.root / "last.ckpt").symlink_to("linked.ckpt")

        candidates = CheckpointLocator(self.root).candidates()

        self.assertEqual(candidates, [linked.resolve(), new.resolve(), old.resolve()])

    def test_find_latest_skips_truncated_files(self) -> None:
        """Test that unreadable or incomplete files are skipped."""
        now = time.time()
        good = self._save("good.ckpt", _COMPLETE_STATE, now - 20)
        self._save("newer.ckpt", {"state_dict": {}}, now - 10)
        (self.root / "last.ckpt").write_bytes(b"truncated by a kill")

        self.assertEqual(CheckpointLocator(self.root).find_latest(), good.resolve())

    def test_interrupted_pointer_update_resumes_the_newer_periodic_file(self) -> None:
        """Test that a kill between a periodic save and the last.ckpt update loses no progress.

        Input: last.ckpt pointing at a complete file of step 6, a newer complete file of step 9
            that last.ckpt was not moved to, and a best-model file of step 3 written last.
        Expected: The file of step 9.
        Check: The path find_latest returns.
        """
        now = time.time()
        self._save("periodic-step6.ckpt", {**_COMPLETE_STATE, "global_step": 6}, now - 30)
        newer = self._save("periodic-step9.ckpt", {**_COMPLETE_STATE, "global_step": 9}, now - 20)
        self._save("best.ckpt", {**_COMPLETE_STATE, "global_step": 3}, now - 10)
        (self.root / "last.ckpt").symlink_to("periodic-step6.ckpt")

        self.assertEqual(CheckpointLocator(self.root).find_latest(), newer.resolve())

    def test_equal_progress_prefers_the_last_target(self) -> None:
        """Test that last.ckpt's target wins over a newer file of the same step.

        Input: last.ckpt pointing at a file of step 9 and a newer file of the same step.
        Expected: last.ckpt's target.
        Check: The path find_latest returns.
        """
        now = time.time()
        linked = self._save("periodic.ckpt", {**_COMPLETE_STATE, "global_step": 9}, now - 20)
        self._save("other.ckpt", {**_COMPLETE_STATE, "global_step": 9}, now - 10)
        (self.root / "last.ckpt").symlink_to("periodic.ckpt")

        self.assertEqual(CheckpointLocator(self.root).find_latest(), linked.resolve())

    def test_is_loadable(self) -> None:
        """Test whether complete, incomplete and broken files count as loadable."""
        cases = (
            ("complete.ckpt", _COMPLETE_STATE, True),
            ("incomplete.ckpt", {"state_dict": {}, "loops": {}}, False),
        )
        for name, payload, expected in cases:
            with self.subTest(name=name):
                path = self._save(name, payload, time.time())
                self.assertEqual(CheckpointLocator.is_loadable(path), expected)
        broken = self.root / "broken.ckpt"
        broken.write_bytes(b"not a checkpoint")
        self.assertFalse(CheckpointLocator.is_loadable(broken))


class TestRunPointer(unittest.TestCase):
    """Unit tests for RunPointer."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.pointer = RunPointer(self.root / "pointers" / "job.txt")
        self.checkpoints_dir = self.root / "run" / "checkpoints"

    def test_from_env(self) -> None:
        """Test that the pointer is read from the environment, None when unset."""
        with mock.patch.dict(os.environ, {RunPointer.ENV: str(self.pointer.path)}):
            self.assertEqual(RunPointer.from_env().path, self.pointer.path)
        with mock.patch.dict(os.environ, {RunPointer.ENV: ""}):
            self.assertIsNone(RunPointer.from_env())

    @staticmethod
    def _environment(ranks: dict[str, str]) -> dict[str, str]:
        """Return the current environment with only the given rank variables set."""
        environment = {
            name: value for name, value in os.environ.items() if name not in RunPointer.RANK_ENVS
        }
        return {**environment, **ranks}

    def test_rank_zero_writes_the_checkpoints_dir(self) -> None:
        """Test that global rank 0 writes the pointer and leaves no temporary file.

        Input: Rank 0 under each launcher, and a process without any rank variable.
        Expected: The pointer holds the checkpoint directory, no temporary file is left.
        Check: The pointer's content and the files of its directory.
        """
        cases = ({}, {"LOCAL_RANK": "0"}, {"SLURM_PROCID": "0"}, {"RANK": "0", "LOCAL_RANK": "0"})
        for ranks in cases:
            with self.subTest(ranks=ranks):
                with mock.patch.dict(os.environ, self._environment(ranks), clear=True):
                    self.pointer.write(self.checkpoints_dir)

                self.assertEqual(self.pointer.path.read_text().strip(), str(self.checkpoints_dir))
                self.assertEqual(
                    [path.name for path in self.pointer.path.parent.iterdir()], ["job.txt"]
                )
                self.pointer.path.unlink()

    def test_non_zero_rank_does_not_write(self) -> None:
        """Test that no process but global rank 0 writes the pointer.

        Input: Nonzero ranks of each launcher, among them a slurm task without LOCAL_RANK and
            NODE_RANK, and a subprocess-launched rank that inherited SLURM_PROCID=0.
        Expected: No pointer is written.
        Check: The pointer's directory does not exist.
        """
        cases = (
            {"LOCAL_RANK": "1", "NODE_RANK": "0"},
            {"LOCAL_RANK": "0", "NODE_RANK": "1"},
            {"SLURM_PROCID": "3"},
            {"SLURM_PROCID": "0", "LOCAL_RANK": "2"},
            {"RANK": "8", "LOCAL_RANK": "0"},
        )
        for ranks in cases:
            with self.subTest(ranks=ranks):
                with mock.patch.dict(os.environ, self._environment(ranks), clear=True):
                    self.pointer.write(self.checkpoints_dir)

                self.assertFalse(self.pointer.path.parent.exists())
