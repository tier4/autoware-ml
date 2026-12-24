---
icon: lucide/graduation-cap
---

# Training

This guide covers training models with Autoware-ML.

## Basic Training

```bash
autoware-ml train --config-name <task>/<model>/<config>
```

Hydra scratch outputs are saved automatically under
`mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/hydra/`.
MLflow-owned artifacts are saved under
`mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/`, including checkpoints,
resolved config snapshots, and run metadata.

Example:

```bash
autoware-ml train --config-name segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m
```

## Long-Running Training

For long jobs inside Docker or remote environments, prefer managed background sessions over `nohup`:

```bash
autoware-ml session start --name ptv3-train --cwd /workspace -- \
    train --config-name segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m
```

Later you can open the live viewer with `session attach`:

```bash
autoware-ml session attach --name ptv3-train
```

If you want to open the viewer immediately at startup, add `--attach` to `session start`. The viewer
is read-only. Press `Ctrl+C` to return to your shell while keeping the training process running.
To terminate the training job, use:

```bash
autoware-ml session stop --name ptv3-train
```

## Resuming Training

Continue from a checkpoint:

```bash
autoware-ml train --config-name <task>/<model>/<config> \
    --resume-checkpoint mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/checkpoints/last.ckpt
```

## Testing

Evaluate a trained checkpoint with the same task config:

```bash
autoware-ml test --config-name <task>/<model>/<config> \
    --weights mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/checkpoints/best.ckpt
```

The test command creates a dedicated MLflow run linked to the source training run. With
`--deployed` it scores the engines exported from the checkpoint instead, see
[Scoring an Existing Export](deployment.md#scoring-an-existing-export).

## Common Overrides

Override any config value via command line:

```bash
# Training duration
autoware-ml train --config-name <task>/<model>/<config> \
    trainer.max_epochs=100

# Batch size and workers
autoware-ml train --config-name <task>/<model>/<config> \
    datamodule.train_dataloader.batch_size=16 \
    datamodule.train_dataloader.num_workers=8

# Learning rate
autoware-ml train --config-name <task>/<model>/<config> \
    optimizer.lr=0.0005

# Mixed precision
autoware-ml train --config-name <task>/<model>/<config> \
    trainer.precision=16-mixed
```

## Multi-GPU Training

By default `devices=auto` and `strategy=auto` are set. Lightning uses all available GPUs and selects DDP automatically when more than one GPU is detected. Single-GPU runs stay in the main process (no subprocess overhead).

```bash
# Use a subset of GPUs
autoware-ml train --config-name <task>/<model>/<config> \
    trainer.devices=[0,1]
```

To override the strategy, see [Lightning strategy documentation](https://lightning.ai/docs/pytorch/stable/extensions/strategy.html).

## Debugging

```bash
# Fast dev run (one batch)
autoware-ml train --config-name <task>/<model>/<config> \
    +trainer.fast_dev_run=true

# Limit batches
autoware-ml train --config-name <task>/<model>/<config> \
    +trainer.limit_train_batches=10 +trainer.limit_val_batches=5

# Anomaly detection
autoware-ml train --config-name <task>/<model>/<config> \
    +trainer.detect_anomaly=true
```

## Performance Tips

- Use mixed precision (`trainer.precision=16-mixed`) for speed
- `pin_memory` and `persistent_workers` are on by default for every dataloader
  (`datamodule.train_dataloader.pin_memory=false` turns one off)
- Increase `num_workers` if many CPU cores are available
- Use SSD storage for large datasets
