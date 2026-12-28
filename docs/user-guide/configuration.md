---
icon: lucide/settings
---

# Configuration

Autoware-ML uses [Hydra](https://hydra.cc/) for configuration management. This gives you hierarchical YAML configs with powerful runtime overrides without code changes.

## Config Structure

Bundled configs live in `autoware_ml/configs/`:

```text
configs/
├── database/    # Database configs of nuScenes and T4Dataset
├── datamodule/  # Datamodule, dataset, dataloader and sampling configs
├── defaults/    # Module defaults under defaults/modules
├── ego/         # Ego vehicle configs
├── logger/      # Experiment logger configs, one per backend
├── metrics/     # Metric suites per dataset and task
└── tasks/       # Experiment configs, one tree per task and model
```

## Hydra Syntax

### `# @package _global_`

Always include this directive at the top of experiment configs to merge contents at the root
level. A model base composes the experiment root, which brings in the runtime modules:

```yaml
# @package _global_
defaults:
  - /tasks/default_task
  - _self_
```

### `_target_`

Specifies the Python class or function to instantiate:

```yaml
model:
  _target_: autoware_ml.models.my_task.MyModel
  num_classes: 10
```

Nested `_target_` keys are recursively instantiated by default.

### `_partial_`

Use `_partial_: true` when you want Hydra to create a `functools.partial` instead of calling the function immediately:

```yaml
optimizer:
  _target_: torch.optim.AdamW
  _partial_: true
  lr: 0.001
  weight_decay: 0.01
```

This creates `functools.partial(AdamW, lr=0.001, weight_decay=0.01)` which can later be called with additional arguments (like `params`).

### `_recursive_`

Controls whether nested `_target_` keys are instantiated (default: `true`). Set to `false` to receive raw configs.

## Top-Level Config Keys

A complete task config includes these sections:

### `datamodule`

Controls the dataset sources, datasets, transforms and dataloaders of every split. Task configs
select a datamodule config from `configs/datamodule/` and override what they need:

```yaml
defaults:
  - /database@database: nuscenes/nuscenes_base
  - /datamodule@datamodule: nuscenes/default_segmentation3d_datamodule
  - _self_

# Datasets of the training and test splits, the validation and predict splits read the test one
datasets:
  train:
    max_num_3d_gt_bboxes: 0
    # Only the semantic masks of the corpus supervise the run
    det3d_supervised: false
    # Transform pipeline of the training split
    transforms:
      _target_: autoware_ml.transforms.base.TransformsCompose
      _convert_: all
      pipeline:
        - _target_: autoware_ml.transforms.point_cloud.loading.LoadPointsFromFile
          use_dim: [0, 1, 2, 3]

datamodule:
  # Dataset sources by name, several sources mix their corpora
  sources:
    main:
      repeat: 1

  train_dataloader:
    batch_size: 8
    num_workers: 4
    shuffle: true
```

A split (`train`, `validation`, `test`, `predict`) is served by the sources declaring a dataset
for it:

- `datasets.train` and `datasets.test` are the dataset configs the datamodule config composes at
  the top level, instantiated without records. They name the database they read
  (`database_root_path`, `lidar_intensity_scale`, both from `${database}`), whether its boxes
  (`det3d_supervised`) and semantic masks (`seg3d_supervised`) supervise the run, and carry the
  task datasets (`dataset_tasks`) and the transforms of the split. The validation and predict
  splits read the test one. The detection3d, segmentation3d and det3d_seg3d T4 datasets also
  carry the lanelet `map_provider` of their database, resolved against their own
  `database_root_path`. The dataset writes every frame's lanelet map path into the frame
  metadata, so the map-backed evaluation filters read each frame's map from the corpus that
  served it, whichever sources a run evaluates.
- `datamodule.sources.<name>` is a `DatasetSource` that Hydra instantiates. It names a database,
  the dataset of every split it serves (`train_dataset`, `validation_dataset`, `test_dataset`,
  `predict_dataset`, `null` for a split it stays out of), and how many times its frames appear
  in one training epoch (`repeat`). Every dataset of a source must read the database of that
  source, so a source over a second database composes its own copy of the split dataset config.
  The default source `main` reads `${database}` with `${datasets.train}` for training and
  `${datasets.test}` for the other splits. In `setup()` the datamodule binds a copy of each
  dataset to the records of its database and concatenates the sources of a split in declaration
  order.
- `<split>_dataloader` holds the dataloader settings (batch size, workers, shuffling, pin_memory).

The dataset configs leave `transforms` required. Every model writes the pipeline of the training
and test datasets in its own task config, so two models never share a pipeline and a fine tuning
config changes only the values it needs.

For custom components, point `_target_` at the concrete implementation module,
for example `autoware_ml.transforms.my_transforms.my_transform.MyTransform` or
`autoware_ml.models.common.backbones.my_backbone.MyBackbone`.

### `data_preprocessor`

Defines runtime preprocessing that runs after batch transfer and before
`forward()`. The experiment root declares an empty `DataPreprocessor`, a model base lists the
modules it needs, and the builders hand the instance to the model:

```yaml
data_preprocessor:
  preprocessor_modules:
    - _target_: autoware_ml.preprocessing.my_preprocessing.my_preprocessing.MyPreprocessingLayer
      param: value
```

Output-side shaping (logits -> probabilities, voxel-to-point scatter, etc.)
is **not** a configurable framework pipeline - it lives inside the model's
own `forward()`, `compute_metrics()` and `decode_outputs()` methods.

### `model`

Defines model architecture and optimization:

```yaml
model:
  _target_: autoware_ml.models.my_task.MyModel

  backbone:
    _target_: autoware_ml.models.common.backbones.my_backbone.MyBackbone
    in_channels: 3

  optimizer:
    _target_: torch.optim.AdamW
    _partial_: true
    lr: 0.001
    weight_decay: 0.01

  scheduler:
    _target_: torch.optim.lr_scheduler.CosineAnnealingLR
    _partial_: true
    T_max: ${trainer.max_epochs}
```

### `trainer`

PyTorch Lightning Trainer settings:

```yaml
trainer:
  _target_: lightning.Trainer
  max_epochs: 30
  accelerator: auto
  devices: auto
  precision: 16-mixed
  gradient_clip_val: 10.0
  gradient_clip_algorithm: norm
  accumulate_grad_batches: 1
  check_val_every_n_epoch: 1
  log_every_n_steps: 10
```

### `callbacks`

Lightning callbacks for checkpointing, early stopping, etc.:

```yaml
callbacks:
  model_checkpoint:
    _target_: lightning.pytorch.callbacks.ModelCheckpoint
    dirpath: ${hydra:run.dir}/checkpoints
    filename: "epoch={epoch}-step={step}"
    save_top_k: 3
    monitor: val/loss
    mode: min
    save_last: true

  early_stopping:
    _target_: lightning.pytorch.callbacks.EarlyStopping
    monitor: val/loss
    patience: 10
    mode: min

  dynamic_validation:
    _target_: autoware_ml.callbacks.dynamic_validation.DynamicValidation
    # [start_epoch, check_val_every_n_epoch] pairs: validate every 5 epochs, then every epoch
    # from epoch 20 onwards. The root leaves this at ??? and every leaf sets it next to its
    # trainer.max_epochs, since the schedule follows the epoch count.
    epoch_intervals: [[0, 5], [20, 1]]
```

`DynamicValidation` rewrites `trainer.check_val_every_n_epoch` at the start of every epoch
according to its schedule, so the validation frequency can change as training progresses. It
requires `trainer.val_check_interval: 1.0` and an integer `trainer.check_val_every_n_epoch`,
which is the initial value before the first epoch. It never modifies `trainer.log_every_n_steps`.

Every leaf follows one rule: validate every 5 epochs, then every epoch over the last 10 epochs
of its schedule, so the best checkpoint is picked at epoch resolution where it matters. A
30-epoch leaf sets `[[0, 5], [20, 1]]`, a 50-epoch leaf `[[0, 5], [40, 1]]`, a 100-epoch leaf
`[[0, 5], [90, 1]]`, and a run of 10 epochs or fewer validates every epoch with `[[0, 1]]`.
Tasks validated by steps rather than epochs, or whose loss is the only training signal, set
`dynamic_validation: null` in their base config and keep Lightning's own cadence.

The root turns on the `RichProgressBar` and the `IterationTimer` and `DataProcessingTimer`
callbacks for every task. The timers log the step and data loading times of every training batch,
written out at `trainer.log_every_n_steps` like every other step metric, and only their epoch mean
and max at validation and test. The `GradNormMonitor` callback logs `train/grad_norm_l2`, the
norm of the gradients on every optimizer step, taken after AMP unscaling and before
`trainer.gradient_clip_val` clips them, so the curve shows how often clipping is active.
`grad_norm_monitor.norm_type` picks the order, `l1`, `l2` or `inf`, and names the logged key. The
norm is local to each rank, so the callback fails fit at start under the sharded strategies
(FSDP, DeepSpeed, model parallel). Set `grad_norm_monitor: null` there.

The `GradScalerMonitor` callback logs `train/loss_scale`, the loss scale of the AMP gradient
scaler, under `precision: 16-mixed`. Every drop of the curve is at least one optimizer step the
scaler skipped for non-finite gradients. `bf16-mixed` and the full precisions train without a
scaler and log nothing. Set `grad_scaler_monitor: null` to turn it off.

The `ModelSummaryExampleInput` callback sets the first training sample as the module's example
input at fit start, so the model summary reports the FLOPs of one sample. The summary runs that
forward pass once on every rank. Set `model_summary_example_input: null` to skip it. The callback
fails fit when the datamodule serves no training sample.

The root also turns on the `NonFiniteGuard` callback for every task. It raises
`NonFiniteTrainingError`, so the run exits non-zero instead of training on with a NaN loss;
this catches overflows and model bugs in any precision. Without a gradient scaler (`32-true`,
`bf16-mixed`) it raises at the first batch whose loss is non-finite on any rank, since that
batch's optimizer step has already written NaN into the weights. Under `16-mixed` the gradient
scaler skips the step of such a batch, so the guard raises only after
`max_consecutive_non_finite` (20) such batches in a row; the option has no effect in the other
precisions. Under `16-mixed` it also raises when the gradient scaler skips
`max_consecutive_skipped_steps` (50) optimizer steps in a row or its scale reaches zero; a low
scale alone is not fatal, since the scaler grows it back after clean steps.
Set `non_finite_guard: null` to turn it off.

A task that trains with an exponential moving average of its weights adds the
`ExponentialMovingAverage` callback in its base config:

```yaml
callbacks:
  ema:
    _target_: autoware_ml.callbacks.ema.ExponentialMovingAverage
    decay: 0.9999
    warmup_steps: 2000
```

The average follows every optimizer step with a decay that rises from 0 towards `decay` with a
time constant of `warmup_steps` steps: 63% of `decay` after `warmup_steps` steps, 99% after five
times as many. `warmup_steps: 0` keeps the decay constant. Validation runs with the average, so
`val/loss` and the best checkpoint measure it; a checkpoint saves it as its `state_dict` and the
model weights as `current_model_state`, so evaluating or exporting a checkpoint uses the average
and resuming continues from the model. A `ModelCheckpoint` with `save_weights_only: true` skips
the callbacks and saves the model weights instead. The average holds a second copy of the model
on its device.

Two cases differ, both from Lightning's `WeightAveraging`:

- `trainer.test(ckpt_path=...)` on the trainer that has just run `fit` tests the model weights. A
  new trainer, as `autoware-ml test` builds, tests the average.
- A checkpoint saved after training has ended holds the average in both entries, so resuming from
  it continues from the average.

Fitting fails at start under a sharded strategy, in a precision other than `32-true`,
`bf16-mixed` and `16-mixed`, and when a `PeriodicCheckpoint` comes before `ema` in the callbacks. Adding `ema` in the base config,
before `/defaults/preemption`, keeps it first.

### `logger`

Experiment logger that records the train, test and deploy runs. It is a config group, and
`default_task.yaml` selects `mlflow`. Every logger config extends `logger/base.yaml`, which
cannot be selected on its own, and `mlflow` composes to:

```yaml
logger:
  _target_: autoware_ml.loggers.mlflow_logger.MlflowExperimentLogger
  _convert_: all
  tags: {}
  trainer_logger:
    tracking_uri: sqlite:///mlruns/mlflow.db
```

- `tags`: added to every run, common to all loggers. The tags Autoware-ML sets on every run
  (`config_name`, `task`, `model`, `config_variant`, `stage`, `hydra_dir`, `artifact_dir`,
  `hostname`, `git_sha`), the lineage tags of a test or deploy run (`checkpoint_path`,
  `source_run_id`, `source_checkpoint_count`, `source_run_ids`) and the tags of the backend
  (`param_drift`, `mlflow.*`) are refused.
- `trainer_logger`: arguments of the Lightning logger of the backend, here
  `lightning.pytorch.loggers.MLFlowLogger`. Autoware-ML sets the experiment, the name, the id,
  the tags and the artifact location of every run itself, so the logger refuses them here.

Select another logger with `logger=<name>` on the command line or with
`override /logger: <name>` in the defaults list of a config. Remove it with `~logger` to run
without an experiment logger. The bundled task and model configs set nothing about the logger.

### `deploy`

ONNX and TensorRT export settings:

```yaml
deploy:
  onnx:
    opset_version: 21
    modify_graph: null  # Optional graph modifier

  tensorrt:
    workspace_size: 8589934592  # 8 GiB
    modules:
      end_to_end:
        input_shapes:
          input:
            min_shape: [1, 5, 1080, 1920]
            opt_shape: [1, 5, 1440, 2560]
            max_shape: [1, 5, 2160, 3840]
```

## Config Inheritance

Configs inherit using the `defaults` key:

```yaml
# @package _global_
defaults:
  - /tasks/my_task/my_model/base  # Inherit base config
  - _self_                        # Apply this file's overrides

# Override specific values
datamodule:
  train_dataloader:
    batch_size: 4
```

## Variable Interpolation

Reference other config values with `${...}`:

```yaml
batch_size: 8

datamodule:
  train_dataloader:
    batch_size: ${batch_size}
  validation_dataloader:
    batch_size: ${batch_size}
```

Hydra resolvers:

```yaml
output_dir: ${hydra:run.dir}          # Hydra's output directory
experiment: ${hydra:job.config_name}  # Config name
```

## Runtime Overrides

Override any value from the command line:

```bash
# Override existing parameter (no + prefix)
autoware-ml train --config-name <task>/<model>/<config> \
    trainer.max_epochs=100

# Nested override, the model reads the top-level optimizer
autoware-ml train --config-name <task>/<model>/<config> \
    optimizer.lr=0.0005

# Add new parameter (use + prefix)
autoware-ml train --config-name <task>/<model>/<config> \
    +callbacks.my_callback._target_=lightning.pytorch.callbacks.MyCallback
```

!!! warning "Override vs Add"
    Use `+` prefix only when adding a **new** parameter that doesn't exist in the config. For overriding existing parameters, use the path directly without `+`.

## Creating Custom Configs

Create a new YAML file inheriting from a base config:

```yaml title="configs/tasks/my_task/my_model/my_experiment.yaml"
# @package _global_
defaults:
  - /tasks/my_task/my_model/base
  - _self_

trainer:
  max_epochs: 50

model:
  optimizer:
    lr: 0.0001
```

Run with your config:

```bash
autoware-ml train --config-name my_task/my_model/my_experiment
```

## External Configs and Scenario Lists

Configs that do not ship with the package and the scenario lists of the databases live outside
the repository. Point two settings of `.env` at them, see
[Settings](../getting-started/installation.md#settings):

```bash
# External configs, laid out like autoware_ml/configs/.
AUTOWARE_ML_CONFIGS_PATH=/path/to/configs

# Root of the scenario lists of custom databases.
AUTOWARE_ML_SCENARIOS_PATH=/path/to/scenarios
```

The external configs only add configs. They use the bundled ones by the same names, relative
defaults included, and run by name like a bundled config. A config path that exists in both is an
error.

The bundled configs ship the T4Dataset model bases and the generic database config
`t4dataset/t4dataset_common`. A T4Dataset experiment lives in the external configs together with
its database, scenario config, vocabulary, taxonomy and ego. The database extends
`t4dataset/t4dataset_common`, which requires the vocabulary of the raw box labels, and adds its
scenarios:

```yaml title="/path/to/configs/database/t4dataset/my_database.yaml"
defaults:
  - t4dataset/t4dataset_common@_here_
  - t4dataset/scenarios@scenarios.my_scenarios: detection3d_segmentation3d/my_scenarios
  - override t4dataset/taxonomy/vocabulary@vocabulary: my_vocabulary
  - _self_

version: T4Dataset-my-database-v1.0.0
cache_path: ${cache_root_path}/t4dataset/
```

The scenario config `database/t4dataset/scenarios/detection3d_segmentation3d/my_scenarios.yaml`
reads its scenario list below `AUTOWARE_ML_SCENARIOS_PATH` and the scenes under
`t4dataset/<dataset_name>/` of the data directory. Every detection and segmentation T4Dataset
base declares the classes the model trains under `taxonomy` and requires the taxonomy that folds
the labels of the database onto those classes, and a base that evaluates collisions or crops the
ego body requires the ego of the platform. The experiment binds a base, selects its database and
overrides the taxonomy and the ego:

```yaml title="/path/to/configs/tasks/segmentation3d/ptv3/t4dataset/my_experiment.yaml"
# @package _global_
defaults:
  - base_voxel012_122m
  - /database@database: t4dataset/my_database
  - override /database/t4dataset/taxonomy/segmentation3d@taxonomy.segmentation3d: my_taxonomy
  - override /ego@ego: my_ego
  - _self_

batch_size: 16
num_workers: 8
experiment_group_name: ptv3_seg3d/${database.version}/t4dataset
experiment_name: my_experiment

trainer:
  max_epochs: 50

callbacks:
  dynamic_validation:
    epoch_intervals: [[0, 5], [40, 1]]
```

```bash
autoware-ml train --config-name segmentation3d/ptv3/t4dataset/my_experiment
```

A config file path given to `--config-name` must lie inside the bundled or the external configs.

## Learn More

- [Hydra Documentation](https://hydra.cc/docs/intro/)
- [OmegaConf Reference](https://omegaconf.readthedocs.io/)
