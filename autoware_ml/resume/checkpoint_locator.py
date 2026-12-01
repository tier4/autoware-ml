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

"""Find the checkpoint a relaunched job resumes from, and the run it belongs to."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckpointCandidate:
    """Loadable checkpoint file and the training progress it holds.

    Attributes:
        path: Resolved checkpoint file.
        global_step: Optimizer steps trained when the file was written.
    """

    path: Path
    global_step: int


class CheckpointLocator:
    """Most advanced loadable checkpoint of one checkpoint directory.

    Every ``*.ckpt`` file is read and the one with the most optimizer steps wins.
    On a tie ``last.ckpt``'s target (following a symlink) wins, then the newer file
    by modification time. Files that do not load are skipped, so a checkpoint
    truncated by a kill never blocks the resume, and a kill between writing a new
    periodic file and moving ``last.ckpt`` to it does not send the resume back to
    the older file.
    """

    LAST_NAME = "last.ckpt"
    REQUIRED_KEYS = ("state_dict", "optimizer_states", "loops")

    def __init__(self, checkpoints_dir: Path, last_name: str = LAST_NAME) -> None:
        """Initialize the locator.

        Args:
            checkpoints_dir: Directory to search.
            last_name: Name of the pointer checkpoint written by the periodic callback.
        """
        self.checkpoints_dir = checkpoints_dir
        self.last_name = last_name

    def candidates(self) -> list[Path]:
        """Return the checkpoint files in the order that breaks a tie of training progress.

        Returns:
            Resolved paths, ``last.ckpt``'s target first and the others newest first;
            empty when the directory does not exist.
        """
        if not self.checkpoints_dir.is_dir():
            return []
        candidates: list[Path] = []
        last = self.checkpoints_dir / self.last_name
        if last.exists():
            candidates.append(last.resolve())
        others = [
            path.resolve()
            for path in self.checkpoints_dir.glob("*.ckpt")
            if path.name != self.last_name and path.is_file()
        ]
        others.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        candidates.extend(path for path in others if path not in candidates)
        return candidates

    def find_latest(self) -> Path | None:
        """Return the loadable checkpoint with the most training, or ``None`` when there is none."""
        latest: CheckpointCandidate | None = None
        for path in self.candidates():
            candidate = self.read(path)
            if candidate is None:
                continue
            if latest is None or candidate.global_step > latest.global_step:
                latest = candidate
        return None if latest is None else latest.path

    @staticmethod
    def read(checkpoint_path: Path) -> CheckpointCandidate | None:
        """Read the training progress of a checkpoint file holding a complete training state.

        A job killed while a file was being written can leave a truncated checkpoint
        behind; this reads it through and checks the keys a resume needs.

        Args:
            checkpoint_path: Candidate checkpoint file.

        Returns:
            The file and its global step, ``None`` when the file does not load or misses
            the training state.
        """
        try:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
        except Exception as error:  # noqa: BLE001 - any read error means "not this file"
            logger.warning("Checkpoint '%s' is not loadable (%s).", checkpoint_path, error)
            return None
        missing = [key for key in CheckpointLocator.REQUIRED_KEYS if key not in payload]
        if missing:
            logger.warning("Checkpoint '%s' misses %s; skipping it.", checkpoint_path, missing)
            return None
        return CheckpointCandidate(
            path=checkpoint_path, global_step=int(payload.get("global_step", 0))
        )

    @staticmethod
    def is_loadable(checkpoint_path: Path) -> bool:
        """Return whether a checkpoint file holds a complete, readable training state.

        Args:
            checkpoint_path: Candidate checkpoint file.

        Returns:
            ``True`` when the file loads and carries the training state.
        """
        return CheckpointLocator.read(checkpoint_path) is not None


class RunPointer:
    """File that receives the checkpoint directory of the current run.

    A slurm launch script sets :attr:`ENV` to a path derived from the stable job id;
    the training entrypoint writes the checkpoint directory of its run there, and the
    relaunch after a requeue reads it back to pass ``--resume-latest``.
    """

    ENV = "AUTOWARE_ML_RUN_POINTER_FILE"
    # Rank variables of the launchers Lightning supports: torchrun (RANK), its own subprocess
    # launcher (LOCAL_RANK, NODE_RANK), slurm (SLURM_PROCID) and LSF (JSM_NAMESPACE_RANK).
    RANK_ENVS = ("RANK", "LOCAL_RANK", "NODE_RANK", "SLURM_PROCID", "JSM_NAMESPACE_RANK")

    def __init__(self, path: Path) -> None:
        """Initialize the pointer.

        Args:
            path: Pointer file.
        """
        self.path = path

    @classmethod
    def from_env(cls) -> RunPointer | None:
        """Return the pointer named by :attr:`ENV`, or ``None`` when it is not set."""
        pointer = os.environ.get(cls.ENV)
        return cls(Path(pointer)) if pointer else None

    @classmethod
    def is_writer_process(cls) -> bool:
        """Return whether this process is global rank 0.

        The pointer is written before the trainer exists, so the rank comes from the
        launcher's environment. A process is rank 0 when every rank variable that is set
        is 0: under slurm the global rank is ``SLURM_PROCID`` while ``LOCAL_RANK`` and
        ``NODE_RANK`` are absent, and the processes Lightning's subprocess launcher starts
        inherit the parent's ``SLURM_PROCID`` but carry their own ``LOCAL_RANK``.
        """
        return all(int(os.environ.get(name) or 0) == 0 for name in cls.RANK_ENVS)

    def write(self, checkpoints_dir: Path) -> None:
        """Write the checkpoint directory of the current run to the pointer file.

        Args:
            checkpoints_dir: Directory the run's checkpoints are written to.
        """
        # Every rank runs this entrypoint; only global rank 0 writes, and through a temp name
        # of its own: eight ranks replacing one shared ".tmp" on a network filesystem lost the
        # file under each other.
        if not self.is_writer_process():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
        tmp_path.write_text(f"{checkpoints_dir}\n")
        os.replace(tmp_path, self.path)
        logger.info("Wrote the run pointer '%s' -> '%s'.", self.path, checkpoints_dir)
