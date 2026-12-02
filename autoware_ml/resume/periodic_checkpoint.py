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

"""Intra-epoch checkpoints that let a preempted run resume with little rework.

On a shared slurm cluster a job can be requeued at any moment with no grace
period, so an end-of-epoch checkpoint can cost a whole epoch of GPU time. This
callback saves the full training state a fixed number of times per epoch (plus
at the end of the epoch), keeps only the newest few files, and points ``last.ckpt``
at the newest one. A relaunch resumes from ``last.ckpt``; together with the
resumable training dataloader the interrupted epoch continues with the batch after
the one that was saved.
"""

from __future__ import annotations

import logging
import math
import os
import warnings
from pathlib import Path
from typing import Any

import lightning as L
from lightning.pytorch.utilities.exceptions import SIGTERMException
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from autoware_ml.resume.checkpoint_locator import CheckpointLocator

logger = logging.getLogger(__name__)


class PeriodicCheckpoint(L.Callback):
    """Save rotating full checkpoints several times per epoch.

    The save period is derived at the start of training from the number of
    optimizer steps in an epoch, so ``saves_per_epoch`` reads the same whatever
    the corpus, the device count or the gradient accumulation. Saves happen from
    ``on_train_batch_end`` right after an optimizer step, at the end of every
    training epoch, and when the job is asked to stop. Every save happens at an
    optimizer step: with gradient accumulation, the gradients of the batches since
    the last step exist only in memory, and a checkpoint that counted those batches
    as trained would make the resume skip them.

    A stop request is a file: the launcher creates the path named by the
    :attr:`STOP_FILE_ENV` environment variable (or ``stop_file``) when the time
    limit approaches, or a user creates it to stop the run by hand. Every rank
    checks for it after every optimizer step, the ranks agree on the decision
    through one all-reduce, save a checkpoint together and set
    ``trainer.should_stop``. Signals are not used for this: Lightning's SIGTERM
    handler broadcasts from inside the signal handler, which deadlocks against the
    collective the ranks are already running (an eight GPU run hung
    for its whole 15 minute grace period and was hard-killed without a requeue).
    """

    LAST_NAME = CheckpointLocator.LAST_NAME
    STOP_FILE_ENV = "AUTOWARE_ML_STOP_FILE"

    def __init__(
        self,
        dirpath: str | None = None,
        saves_per_epoch: int = 4,
        keep_last: int = 2,
        save_on_train_epoch_end: bool = True,
        filename: str = "periodic-epoch{epoch:03d}-step{step:08d}.ckpt",
        stop_file: str | None = None,
    ) -> None:
        """Initialize the callback.

        Args:
            dirpath: Directory receiving the checkpoints. Defaults to
                ``<default_root_dir>/checkpoints`` at setup.
            saves_per_epoch: Number of intra-epoch saves.
            keep_last: Number of periodic files kept; older ones are deleted.
            save_on_train_epoch_end: Whether to also save at the end of every epoch.
            filename: Format of the periodic files, with ``epoch`` and ``step``.
            stop_file: Path whose existence asks the run to save and stop; defaults to
                the :attr:`STOP_FILE_ENV` environment variable.

        Raises:
            ValueError: Raised for a non-positive count.
        """
        super().__init__()
        if saves_per_epoch < 1:
            raise ValueError(f"saves_per_epoch must be at least 1, got {saves_per_epoch}.")
        if keep_last < 1:
            raise ValueError(f"keep_last must be at least 1, got {keep_last}.")
        self.dirpath = dirpath
        self.saves_per_epoch = int(saves_per_epoch)
        self.keep_last = int(keep_last)
        self.save_on_train_epoch_end = bool(save_on_train_epoch_end)
        self.filename = filename
        self.stop_file = stop_file or os.environ.get(self.STOP_FILE_ENV) or None
        self.stop_requested = False
        self.every_n_steps: int | None = None
        self.saved_paths: list[str] = []
        self._last_saved_step = -1
        self._last_seen_step = -1
        self._saves_this_run = 0
        # Whether the trained state matches the loader position: no batch started since the
        # last optimizer step.
        self._at_optimizer_step = True

    @property
    def last_path(self) -> Path | None:
        """Return the path of ``last.ckpt`` once the directory is known."""
        return Path(self.dirpath) / self.LAST_NAME if self.dirpath is not None else None

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        """Resolve the checkpoint directory on every rank identically."""
        if self.dirpath is None:
            self.dirpath = os.path.join(trainer.default_root_dir, "checkpoints")
        self.dirpath = trainer.strategy.broadcast(self.dirpath)

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Derive the save period from the epoch length and catch up lagging epoch schedulers."""
        num_batches = trainer.num_training_batches
        if num_batches == float("inf"):
            raise ValueError(
                "PeriodicCheckpoint needs a sized training dataloader to derive its period; "
                "use ModelCheckpoint(every_n_train_steps=...) with an iterable dataset."
            )
        steps_per_epoch = math.ceil(num_batches / trainer.accumulate_grad_batches)
        self.every_n_steps = max(1, math.ceil(steps_per_epoch / self.saves_per_epoch))
        self._last_seen_step = trainer.global_step
        self._at_optimizer_step = True
        if trainer.is_global_zero:
            logger.info(
                "PeriodicCheckpoint: %d optimizer steps per epoch, saving every %d steps into %s.",
                steps_per_epoch,
                self.every_n_steps,
                self.dirpath,
            )
        self._catch_up_epoch_schedulers(trainer)

    def _catch_up_epoch_schedulers(self, trainer: L.Trainer) -> None:
        """Step every epoch-interval scheduler a resumed checkpoint left behind its epoch.

        Lightning steps them after the last batch of an epoch, behind the hooks that save.
        A checkpoint written on that batch (a periodic save, or a stop request) holds the
        epoch as finished but the scheduler one epoch late, and a resume from it would train
        the whole next epoch at the previous epoch's rate.
        """
        for config in trainer.lr_scheduler_configs:
            if config.interval != "epoch" or config.reduce_on_plateau:
                continue
            scheduler = config.scheduler
            missing = trainer.current_epoch // config.frequency - scheduler.last_epoch
            if missing <= 0:
                continue
            if trainer.is_global_zero:
                logger.warning(
                    "PeriodicCheckpoint: %s is at epoch %d in epoch %d; stepping it %d time(s).",
                    type(scheduler).__name__,
                    scheduler.last_epoch,
                    trainer.current_epoch,
                    missing,
                )
            with warnings.catch_warnings():
                # stepping before this process's first optimizer step is the point here
                warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step")
                for _ in range(missing):
                    scheduler.step()

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        """Mark the trained state as behind the loader until the next optimizer step.

        Args:
            trainer: The running trainer.
            pl_module: The trained module.
            batch: The training batch.
            batch_idx: Index of the batch in the epoch.
        """
        self._at_optimizer_step = False

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Save after every ``every_n_steps``-th optimizer step, or stop on request.

        Nothing happens between optimizer steps: a stop request waits for the step that
        commits the accumulated gradients. A save step on the epoch's last batch is left
        to the end-of-epoch save, which runs after the epoch's validation and scheduler
        step.

        Args:
            trainer: The running trainer.
            pl_module: The trained module.
            outputs: Outputs of the training step.
            batch: The training batch.
            batch_idx: Index of the batch in the epoch.
        """
        step = trainer.global_step
        if step == self._last_seen_step:
            return  # gradient accumulation, the batch's gradients exist only in memory
        self._last_seen_step = step
        self._at_optimizer_step = True
        if self._stop_requested(trainer):
            self._save_and_stop(trainer, batch_idx)
            return
        if not self._is_save_step(step):
            return
        if self.save_on_train_epoch_end and batch_idx + 1 >= trainer.num_training_batches:
            # The epoch's validation and scheduler step come after this hook; a save here
            # would hold the epoch as finished without them, and the end-of-epoch save that
            # follows them would be skipped as a duplicate of this step.
            return
        self._save(trainer)

    def _has_unsaved_progress(self, trainer: L.Trainer) -> bool:
        """Return whether optimizer steps were taken since the last save.

        Args:
            trainer: The running trainer.

        Returns:
            ``True`` when the current step is past zero and not saved yet.
        """
        return trainer.global_step > 0 and trainer.global_step != self._last_saved_step

    def _is_save_step(self, step: int) -> bool:
        """Return whether the periodic schedule saves at this optimizer step.

        Args:
            step: Current global optimizer step.

        Returns:
            ``True`` on a multiple of the period that was not saved yet.

        Raises:
            RuntimeError: Raised when the period has not been derived by
                :meth:`on_train_start`.
        """
        if self.every_n_steps is None:
            raise RuntimeError(
                "PeriodicCheckpoint has no save period; on_train_start derives it from the "
                "length of the training epoch before the first batch."
            )
        return step % self.every_n_steps == 0 and step != self._last_saved_step

    def _save_and_stop(self, trainer: L.Trainer, batch_idx: int) -> None:
        """Save any unsaved progress and ask the trainer to stop at the end of this batch.

        Lightning runs a full validation pass after any batch that sets
        ``trainer.should_stop``, which can outlast the time a launcher leaves before its
        limit. Mid-epoch that validation is skipped: the run exits right after the save.
        On the epoch's last batch the epoch's own validation still runs.

        Args:
            trainer: The running trainer.
            batch_idx: Index of the batch in the epoch.
        """
        if self._has_unsaved_progress(trainer):
            self._save(trainer)
        trainer.should_stop = True
        if batch_idx + 1 < trainer.num_training_batches:
            # Private Lightning API (lightning==2.6.1): the epoch loop checks this flag right
            # after on_train_batch_end and skips the validation that should_stop would start
            # (_TrainingEpochLoop._should_check_val_fx). Guarded by
            # test_stop_file_mid_epoch_exits_without_validation.
            trainer.fit_loop.epoch_loop._skip_next_val = True

    def _stop_requested(self, trainer: L.Trainer) -> bool:
        """Return whether the launcher asked the job to stop, agreed on by every rank.

        The file check runs on every rank and the answers are combined with one
        all-reduce, so the ranks take the same branch at the same batch boundary even
        when the file appears between two ranks' checks.
        """
        if self.stop_requested:
            return True
        if self.stop_file is None:
            return False
        seen = os.path.exists(self.stop_file)
        if trainer.world_size > 1:
            seen = bool(trainer.strategy.reduce_boolean_decision(seen, all=False))
        self.stop_requested = seen
        if seen and trainer.is_global_zero:
            logger.info(
                "PeriodicCheckpoint: stop requested through %s, saving and ending the run.",
                self.stop_file,
            )
        return seen

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Save at the end of the epoch so the next one resumes from a clean boundary."""
        if self.save_on_train_epoch_end and trainer.global_step != self._last_saved_step:
            self._save(trainer)

    def on_exception(
        self, trainer: L.Trainer, pl_module: L.LightningModule, exception: BaseException
    ) -> None:
        """Save on Ctrl-C or SIGTERM of a single-process run; other cases are left alone.

        The save is collective, and with several ranks nothing guarantees that every rank
        reaches it: Ctrl-C or a signal can arrive on one rank only while the others are
        inside a collective of the training step. Those runs stop through the stop file
        and otherwise resume from the newest periodic checkpoint. The save is also skipped
        when the exception arrived between optimizer steps, where the loader position is
        ahead of the trained state.

        Args:
            trainer: The running trainer.
            pl_module: The trained module.
            exception: The exception that ended the run.
        """
        if not isinstance(exception, (SIGTERMException, KeyboardInterrupt)):
            return
        if trainer.world_size > 1:
            if trainer.is_global_zero:
                logger.warning(
                    "PeriodicCheckpoint: %s with %d ranks, not saving; use the stop file to "
                    "stop a multi-process run with a checkpoint.",
                    type(exception).__name__,
                    trainer.world_size,
                )
            return
        if not self._at_optimizer_step:
            logger.warning(
                "PeriodicCheckpoint: %s between optimizer steps, not saving; the relaunch "
                "resumes from the newest periodic checkpoint.",
                type(exception).__name__,
            )
            return
        if self._has_unsaved_progress(trainer):
            self._save(trainer)

    def state_dict(self) -> dict[str, Any]:
        """Return the rotation bookkeeping.

        The save period is not part of it: :meth:`on_train_start` derives it again
        from the resumed run's epoch length.
        """
        return {
            "saved_paths": list(self.saved_paths),
            "last_saved_step": self._last_saved_step,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the rotation bookkeeping.

        The restored paths may belong to another checkpoint directory, when the resumed run
        writes elsewhere; :meth:`_rotate` never deletes those.

        Args:
            state_dict: Mapping produced by :meth:`state_dict`.

        Raises:
            KeyError: Raised when the state misses one of its keys.
        """
        self.saved_paths = list(state_dict["saved_paths"])
        self._last_saved_step = int(state_dict["last_saved_step"])

    def _save(self, trainer: L.Trainer) -> None:
        """Write the checkpoint on every rank's strategy, then rotate on rank zero."""
        if self.dirpath is None:
            raise RuntimeError("PeriodicCheckpoint has no dirpath; setup() runs before any save.")
        filepath = os.path.join(
            self.dirpath,
            self.filename.format(epoch=trainer.current_epoch, step=trainer.global_step),
        )
        # Bookkeeping first, so the checkpoint being written lists itself and the
        # step it was written at; a failed write leaves a path the rotation skips.
        self._last_saved_step = trainer.global_step
        self.saved_paths.append(filepath)
        trainer.save_checkpoint(filepath)
        self._saves_this_run += 1
        self._rotate(trainer)
        trainer.strategy.barrier("PeriodicCheckpoint.save")

    @rank_zero_only
    def _rotate(self, trainer: L.Trainer) -> None:
        """Point ``last.ckpt`` at the newest file and delete files beyond ``keep_last``.

        Only files of this callback's directory are rotated: paths restored from a run
        that wrote into another directory are dropped from the list and never deleted,
        they belong to that run. The file this run resumed from is protected until
        ``keep_last`` newer saves have completed: before that it is the only state proven
        to load, after that the rotation treats it like any other file.
        """
        own_dir = os.path.realpath(str(self.dirpath))
        self.saved_paths = [
            path
            for path in self.saved_paths
            if os.path.realpath(os.path.dirname(path)) == own_dir
        ]
        self._link_last(self.saved_paths[-1])
        resume_path = None
        if trainer.ckpt_path is not None and self._saves_this_run < self.keep_last:
            resume_path = os.path.realpath(trainer.ckpt_path)
        excess = len(self.saved_paths) - self.keep_last
        kept: list[str] = []
        for path in self.saved_paths:
            if excess > 0 and os.path.realpath(path) != resume_path:
                if os.path.exists(path):
                    os.remove(path)
                excess -= 1
            else:
                kept.append(path)
        self.saved_paths = kept

    def _link_last(self, target: str) -> None:
        """Make ``last.ckpt`` a relative symlink to ``target``.

        The link is created under a temporary name and renamed over ``last.ckpt``, so
        a kill in between never leaves the directory without ``last.ckpt``.

        Args:
            target: Newest checkpoint file.

        Raises:
            OSError: Raised when the filesystem cannot create the link; the checkpoint
                directory has to support symlinks.
        """
        last = str(self.last_path)
        tmp = f"{last}.{os.getpid()}.tmp"
        if os.path.lexists(tmp):
            os.remove(tmp)
        os.symlink(os.path.relpath(target, os.path.dirname(last)), tmp)
        os.replace(tmp, last)
