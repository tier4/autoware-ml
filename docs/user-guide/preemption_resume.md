# Preemptible training and mid-epoch resume

Shared slurm clusters requeue a job whenever a higher priority job needs its
GPUs, often without any grace period. This page describes the pieces that make
a long training run survive that: rotating intra-epoch checkpoints, atomic
checkpoint writes, a training dataloader that continues where it stopped, and a
launch script that resumes automatically.

## What a checkpoint restores

A full Lightning checkpoint carries the model, the optimizer and scheduler
states, the gradient scaler of mixed precision, the loop counters (epoch, global
step, batches of the current epoch) and the callbacks. On its own, Lightning
resumes a mid-epoch checkpoint by running the *remaining number* of batches from
a fresh iterator, so the head of the epoch is trained twice and its tail never.

The framework's training dataloader closes that gap. Its sampler derives the
order of every epoch from the seed and the epoch index alone, the loader counts
the batches it handed out, and the datamodule stores that count in the
checkpoint. On resume the loader skips exactly the batches already trained, so
the interrupted epoch finishes with the batches it still owed, in the order it
would have used. This holds for uniform shuffling, sequential order and the
repeat factor frame sampling, on one GPU or under DDP, with the same batch size
and number of GPUs (a resume with others is refused unless allowed, see
[below](#resuming-with-another-number-of-gpus-or-batch-size)). A mid-epoch checkpoint
without a loader position (written by a run without the resumable sampler) fails the
resume instead of restarting the epoch.

Not restored: the running validation of an interrupted validation pass (it
restarts).

### Resuming with another number of GPUs or batch size

A relaunch is expected to use the checkpoint's number of GPUs, batch size and
gradient accumulation. When one of them differs, the resume fails before training
and names the option below. Relaunch with the same settings when you can, for
example with more accumulation when fewer GPUs are free, so the global batch (GPUs
times batch size times accumulation) stays the same.

When the layout has to change, set `datamodule.allow_resume_layout_change=true` on
the relaunch. This is not recommended, and it is not meant as a way to plan a run: it
exists to finish an interrupted training with as little damage as possible when its
original layout is no longer available. A run whose global batch changes halfway is
no longer the experiment it started as, and its result is not comparable with a run
that kept it. With the option on, four things keep the training consistent:

- The dataloader converts the saved position to the new layout through the samples
  already trained, rounding down, so it repeats a few samples rather than skipping any.
- The trainer's position in the epoch is moved to the batch the dataloader continues
  at. Lightning counts the restored position in batches of the old layout; without
  the correction the epoch would run out of batches before Lightning saw its last
  one, so the end-of-epoch validation and the epoch's scheduler step were skipped and
  an epoch-wise learning rate lagged one epoch for the rest of the run.
- `SchedulerHorizon` refits schedulers sized from the number of optimizer steps of the
  run (`OneCycleLR` and every scheduler whose `total_steps` the framework fills). The
  checkpoint restores the horizon of the old layout: with a larger global batch the
  schedule would never reach its end, with a smaller one `OneCycleLR` raises once it
  steps past it. Even at an equal horizon the restored step can be off, when the
  dataloader continues at a converted position. The callback rebuilds the scheduler
  for the new layout and moves it to the step that leaves exactly the optimizer steps
  the resumed run still takes, so it ends on the run's last step. The run ends at the
  first of `trainer.max_steps` and the end of `trainer.max_epochs`, as Lightning sizes
  it; when neither limit gives the remaining steps, the resume fails instead.
- `BatchSizeLearningRateScaling` multiplies the learning rate of every optimizer step
  by a factor of the ratio of the global batch to the one of the run's first launch:
  its square root by default (`rule: sqrt`, the rule for AdamW), the ratio itself with
  `rule: linear` (SGD), or 1 with `rule: none`. The factor is applied around the
  optimizer step only, so the schedulers, the checkpoints and the logged learning rate
  keep the tuned values, and the first launch's global batch is kept in the checkpoint,
  so successive relaunches do not compound their factors. The factor is logged as the
  `learning_rate_scale_factor` metric at the first step of every launch, so the run's
  record shows which learning rate was actually used.

Known limitation: Lightning's `trainer.global_step` is not converted. It keeps counting
optimizer steps across the change, so it no longer equals the step the run would have
reached in the new layout, and the run's step count at the end differs from the
schedule's. The learning-rate schedulers are refit, as above, but anything else that
reads `global_step` or `estimated_stepping_batches` (an EMA momentum ramp, a step-based
loss warm-up or curriculum, step-keyed logging) continues on the old count and drifts by
the ratio of the two layouts for the rest of the run. Check such components before
relying on a resumed run, or restart them from the run's new layout.

Every checkpoint stores the layout of the launch that wrote it (GPUs, batch size and
accumulation), and a relaunch is checked against that layout: a relaunch from a
checkpoint of an allowed resize needs the option only if it changes the layout again.
Changing only the per-GPU layout while keeping the global batch (fewer GPUs, more
accumulation) needs the option as well, but then only the first two points act. A
checkpoint written before `BatchSizeLearningRateScaling` existed has no tuned global
batch and no stored layout; its first relaunch takes its own global batch as the tuned
one, and a change of only the accumulation cannot be detected for it.

## Checkpoint cadence

`/defaults/preemption` adds two components to a task config:

```yaml
defaults:
  - /tasks/multi/ptv3/t4dataset/base_voxel012_122m
  - /defaults/preemption
  - _self_
```

- `PeriodicCheckpoint` saves the full state `saves_per_epoch` times per epoch
  (default 4, the period is derived from the epoch length in optimizer steps)
  and at the end of every epoch, keeps the newest `keep_last` files (default 2)
  and points `last.ckpt` at the newest one through a relative symlink (the checkpoint
  directory must support symlinks; a failing link fails the save). It also saves when
  the run is asked to stop through the stop file (see [Stopping a run by hand](#stopping-a-run-by-hand)), and on
  Ctrl-C or Lightning's SIGTERM exception of a single-process run. It does not save after
  other errors, nor on Ctrl-C or SIGTERM with several ranks: one rank may stop alone, and a
  save needs every rank. Every save happens at an optimizer step; with gradient
  accumulation the gradients of the batches since the last step exist only in memory, so a
  stop request waits for the next optimizer step, and an exception between two steps saves
  nothing.
- `AtomicCheckpointIO` writes every checkpoint to a temporary file and renames it
  into place, so a kill during a write never leaves a truncated file behind.

The `best.ckpt` of the default `model_checkpoint` callback is unchanged; the
default epoch-end `last.ckpt` writer is disabled because the periodic callback
owns that file.

The pieces live in the `autoware_ml/resume/` package: `periodic_checkpoint.py`
(`PeriodicCheckpoint`), `atomic_checkpoint_io.py` (`AtomicCheckpointIO`),
`data_loader.py` (the resumable sampler and dataloader and the datamodule hooks
that store their position) and `checkpoint_locator.py` (`CheckpointLocator`
behind `--resume-latest`, and `RunPointer`).

## Resuming

```bash
# Explicit file, continues the checkpoint's MLflow run
autoware-ml train --config-name <config> --resume-checkpoint <run>/artifacts/checkpoints/last.ckpt

# Newest loadable checkpoint of a directory, or a fresh run when there is no checkpoint file
autoware-ml train --config-name <config> --resume-latest <run>/artifacts/checkpoints
```

`--resume-latest` reads every checkpoint of the directory, skips corrupt files and files
without the training state, and resumes the one with the most optimizer steps; on a tie
`last.ckpt` wins, then the newer file. A kill between writing a periodic file and moving
`last.ckpt` to it therefore still resumes from the newer file. A fresh run starts only when
the directory does not exist or holds no `*.ckpt` file (a first launch, or one preempted
before its first save). When checkpoint files exist and none of them loads, or a file
cannot be read at all (a permission or filesystem error), the launch fails instead of
starting over and orphaning the earlier run. It is meant for
relaunch scripts: the same command works for the first launch and for every
relaunch. `--weights` may be given alongside it; the weights initialize the
fresh start and are ignored once a checkpoint exists.

The training entrypoint writes the checkpoint directory of its run to the file
named by `AUTOWARE_ML_RUN_POINTER_FILE`, when that variable is set, so a
relaunch can find the run of its own job.

## Scheduler wrappers

A batch-scheduler wrapper (slurm or similar) needs three hooks, all generic:

- relaunch with `--resume-latest <checkpoint dir>`, so the first launch and every relaunch
  run the same command;
- set `AUTOWARE_ML_RUN_POINTER_FILE` to a per-job path, so a relaunch finds the
  checkpoint directory of its own run;
- set `AUTOWARE_ML_STOP_FILE` and create that file shortly before the time limit: every
  rank sees it at the next optimizer step, the run saves a checkpoint and exits cleanly
  without a validation pass (unless the step is the epoch's last, whose validation still
  runs), and the wrapper requeues the job. A signal handler cannot do this safely in a DDP run because
  it would need a collective. A preemption needs none of it: the relaunch resumes from the
  newest periodic file.

## Stopping a run by hand

To free the GPUs and continue later without losing any step, stop the run through its stop
file instead of killing it:

```bash
# The file named by AUTOWARE_ML_STOP_FILE for this run
touch "$AUTOWARE_ML_STOP_FILE"
```

Every rank sees the file at the next optimizer step, `PeriodicCheckpoint` saves a full
checkpoint at that step and the run exits cleanly, without the validation pass Lightning
would otherwise run before stopping. A relaunch with `--resume-latest`
continues from exactly that step, with the dataloader at the same batch. A slurm wrapper that
maps a signal to the stop file (as for the time limit above) can be stopped the same way with
`scancel --signal=USR1 --batch <job id>`.

A plain `scancel` or `kill` sends SIGTERM instead. On one GPU, Lightning turns it into an
exception at a batch boundary and the callback still saves when that batch ended with an
optimizer step. With several GPUs, Lightning's
SIGTERM handler runs a collective inside the signal handler and can hang until the job is
killed, so nothing is saved: the relaunch resumes from the newest periodic checkpoint and
repeats up to `1 / saves_per_epoch` of an epoch. The same holds for a preemption without a
grace period and for a crash.

## Memory of a large PTv3 model at 6 cm

A large PTv3 model (`encoder_large`) at 6 cm over the 122 m range holds up to about a
million voxels per frame (three frames: the current one, one past and one future sweep). With
bf16, the MLP in fp32 and activation checkpointing (`model.encoder.activation_checkpointing:
true`), one frame peaks at 13 to 16 GB on a 96 GB GPU, and a joint segmentation and detection
run on eight H100 used about 42 GB per GPU, with one frame per GPU and four accumulation steps
for a global batch of 32. Checkpointing recomputes the
attention and MLP of every block in the backward pass, roughly a third more compute per
step; it is kept on so that a heavy frame cannot run out of memory and stall a resumed run
on the same frame.
