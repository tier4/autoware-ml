---
icon: lucide/plus-circle
---

# Adding Models

This guide walks you through adding a new model to Autoware-ML. You'll implement a model class, pick the data it trains on, and wire everything together with a config.

## The ModuleBaseModel Interface

New models inherit from `ModuleBaseModel`. [Framework Design](../framework/design.md#model) lists
its methods, which of them are abstract and the defaults of the hooks. This page builds one model
step by step.

## Requirements

Every model in Autoware-ML meets two requirements:

- **ONNX export** - `autoware-ml deploy` exports the model to ONNX, so every layer and operation
  stays exportable, see [Deployment](../user-guide/deployment.md).
- **Stable deployment interface** - The deployed graphs run outside this repository. Describe
  every change to their inputs or outputs, names, shapes or dtypes, in the pull request.

## Step 1: Implement the Model

Create a new file in `autoware_ml/models/`:

```python title="autoware_ml/models/my_task/my_model.py"
from types import MappingProxyType
from typing import Any

import torch
import torch.nn as nn
from jaxtyping import Float32

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.dataclasses.models.segmentation3d.head_outputs import Segmentation3DHeadOutputs
from autoware_ml.dataclasses.models.segmentation3d.predictions import Segmentation3DPredictions
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel


class MyModel(ModuleBaseModel):
    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        num_classes: int,
        ignore_index: int,
        log_dict_configs: LogDictConfigs,
        **kwargs: Any,  # data_preprocessor, optimizer, scheduler, metric_suites
    ):
        super().__init__(log_dict_configs=log_dict_configs, **kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.num_classes = num_classes
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
        points = multi_task_batch_inputs.multi_task_gt_batch.point_cloud_gt_batch.points
        logits = self.decoder(self.encoder(points))
        return ModelOutputs(segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=logits))

    def compute_metrics(
        self, multi_task_batch_inputs: ModelBatchInputs, multi_task_outputs: ModelOutputs
    ) -> MappingProxyType[str, Float32[torch.Tensor, " num_losses"]]:
        gt_batch = multi_task_batch_inputs.multi_task_gt_batch
        labels = gt_batch.segmentation3d_gt_batch.gt_semantic_masks
        loss = self.loss_fn(multi_task_outputs.segmentation3d().logits, labels)
        return MappingProxyType({"loss": loss})

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        points = multi_task_batch_inputs.multi_task_gt_batch.point_cloud_gt_batch.points
        # The metrics decode outside autocast, where the softmax would keep half precision.
        probs = torch.softmax(outputs.segmentation3d().logits, dim=1, dtype=torch.float32)
        return ModelPredictions(
            segmentation3d_predictions=Segmentation3DPredictions(
                pred_labels=probs.argmax(dim=1),
                pred_probs=probs,
                # This model predicts for every point of the batch.
                point_mask=torch.ones(points.shape[0], dtype=torch.bool, device=points.device),
            )
        )
```

### Key Points

1. **`forward()` reads the typed model inputs** - A `ModelBatchInputs` holds the collated
   `ModelGTBatch` as `multi_task_gt_batch`, the collated images as `image_data`, and one field
   per kind of feature the preprocessor modules computed (`voxels_data`, `range_view_data`).
   Read what the network needs from it, for example the points of
   `multi_task_gt_batch.point_cloud_gt_batch` or the voxels of `voxels_data`.

2. **`compute_metrics()` receives the model inputs and outputs** - The first argument is the
   `ModelBatchInputs` of the batch, and the second is the `ModelOutputs` from `forward()`. Read
   the targets from its ground truth batches, for example the point labels of
   `segmentation3d_gt_batch`.

3. **Return `'loss'`** - The metrics mapping must include a `'loss'` key for backpropagation.
   Every entry is logged under the stage prefix, `train/loss`, `val/loss` and so on.

4. **Typed outputs** - `forward()` returns a `ModelOutputs` with the head outputs of every task
   the model predicts, and `decode_outputs()` returns a `ModelPredictions` for the predict
   step. A task the model does not predict stays unset.

5. **Metrics read the predictions** - At validation and test the mixin decodes the outputs
   with `decode_outputs()` and pairs the predictions with the ground truth in
   `build_eval_output()`, whose typed `EvalOutput` goes into every attached metric suite. The
   default pairs the 3D detection and 3D segmentation predictions, so most models do not
   override it, see [Metrics](../metrics/design.md). A
   [test with `--deployed`](../user-guide/deployment.md#scoring-an-existing-export) decodes
   with `decode_deployed_outputs()` instead.

6. **Optimizer and scheduler** - Passed as factory functions to `ModuleBaseModel.__init__()`, marked
   `_partial_: true` in the YAML config. Override `build_optimizer_groups()` to expose parameter
   groups for `optimizer_group_overrides`.

7. **The data preprocessor comes from the builders** - `build_model()` instantiates the model
   with the `data_preprocessor` of the config as a keyword argument, so forward `**kwargs` to
   the base class.

8. **Use hooks when needed** - If your model needs custom batch size inference,
   prediction formatting, or its own deployed function, override the
   appropriate `ModuleBaseModel` hook instead of bypassing the shared training and
   deployment flow. A temporal model that carries a memory across batches sets the
   `requires_streaming` class variable to `True`; `ModuleBaseModel.setup()` then refuses a
   trainer whose datamodule is not a `StreamingDataModule`
   (`autoware_ml.datamodule.streaming_data_module`), the datamodule that serves the frames
   of every scene in time order to each batch position. The plain `DataModule` and bare
   dataloaders give no such order. The model config composes
   `/datamodule/streaming@datamodule: default_streaming_datamodule` after its database
   datamodule to get one. A model whose losses leave out the frames between key frames, which
   carry no annotations, sets `skips_unsupervised_frames` to `True`, for example a segmentation
   loss that honours the ignore index the dataset writes on their points. `_core_step` refuses a
   batch holding such a frame for every other model outside of prediction. Models that override an epoch-start hook
   (`on_train_epoch_start`, `on_validation_epoch_start`, `on_test_epoch_start`,
   `on_predict_epoch_start`) call `super()` first; the validation and test hooks of the base
   model reset the metric suites.
   A head that starts from anchors derived from the data, such as k-means anchors of the
   training boxes, takes them as an `Anchors` submodule (`autoware_ml.models.common.anchors`)
   and reads its `anchors` tensor:
   - Trainable anchors are a parameter of the module and the others a buffer, so weights and
     checkpoints carry them either way. The `ready` flag of the module tells whether they are
     filled, and weights holding the anchors without their flag, or the reverse, fail to load.
   - An `AnchorBuilder` (`autoware_ml.anchors.anchor_builder`) derives the anchors from bound
     datasets through their dataset tasks. It knows no model and no trainer.
   - The `AnchorFilling` callback (`autoware_ml.callbacks.anchor_filling`) maps the module path
     of every `Anchors` of the model to its builder. Before training it builds the anchors still
     empty from the training split into `anchors/` of the cache directory, keyed by the builder
     settings, the split, the splitter and the data, and fills them on every rank, before a
     weight averaging callback listed after it copies the model. Anchors filled by weights read
     no data. A resumed run takes its anchors from the checkpoint, so the callback config passes
     `resume_checkpoint: ${oc.select:resume_checkpoint,null}`.

## Step 2: Choose the Data

Models do not bring their own data module. Every task config uses the shared `DataModule`
(`autoware_ml.datamodule.data_module.DataModule`), which reads the record table of a database,
splits it by scenario lists and builds one dataset per dataset source of a split. A model picks:

- a database config from `autoware_ml/configs/database/`, which names the record table and its
  vocabulary
- a datamodule config from `autoware_ml/configs/datamodule/<database>/`, which selects the task
  datasets of
  every split, for example `t4dataset/default_segmentation3d_datamodule`
- the transforms of every split, written in its own task config

The dataset of a split is `T4Dataset` (or `NuScenesDataset`) with one task dataset per task,
such as `Detection3DTask` or `T4Segmentation3DTask`. A task dataset reads the annotations of a
record and returns them as a `ModelGTSample`.

### Data Flow

```text
get_data_sample() -> transforms -> collate_fn() -> ModuleBaseModel.on_after_batch_transfer() -> forward()
forward() -> compute_metrics()                        # losses
forward() -> decode_outputs() -> build_eval_output()  # predictions, then the metric suites
```

1. `get_data_sample()`: return the sensor file paths, calibration and annotations of a record
   as a `ModelGTSample`
2. `transforms`: load files and apply per sample augmentations (in the dataset)
3. `collate_fn()`: stack the samples into a typed `ModelGTBatch`
4. `ModuleBaseModel.on_after_batch_transfer()`: run the `DataPreprocessor` of the model, which
   turns the batch into the typed `ModelBatchInputs`
5. `forward()`: model inference/training forward pass
6. `compute_metrics()` returns the losses and `decode_outputs()` gives the predictions, which
   the predict step returns. The model owns any output shaping (e.g., voxel-to-point scatter
   for segmentation) directly inside these two methods
7. `build_eval_output()` pairs the predictions with the ground truth for the metric suites at
   validation and test

### Supporting a New Database or Annotation

A new database family subclasses `BaseDatabase` to write its record table, see
[Database Design](../databases/design.md). Its dataset subclasses `BaseDataset`, or `T4Dataset`
when the record table follows the T4 layout. A new kind of annotation gets a task dataset
deriving `BaseDatasetTask`, listed under `dataset_tasks` of the dataset config.

## Step 3: Create Config

Create a task config:

```yaml title="autoware_ml/configs/tasks/my_task/my_model/base.yaml"
# @package _global_
defaults:
  - /tasks/default_task
  - _self_

database: ???
point_cloud_range: ???

# Every model family writes its own optimizer. Leave a value at ??? when the leaves differ.
optimizer:
  _target_: torch.optim.AdamW
  _partial_: true
  lr: 0.001
  weight_decay: 0.01

model:
  _target_: autoware_ml.models.my_task.my_model.MyModel
  num_classes: ${class_count:${taxonomy.segmentation3d.class_names}}
  ignore_index: ${taxonomy.segmentation3d.ignore_index}
  metric_suites: ${metric_suites}
  log_dict_configs:
    _target_: autoware_ml.models.module_base_model.LogDictConfigs
    _convert_: all
    on_step: false
    on_epoch: true
    prog_bar: true
    sync_dist: true

  encoder:
    _target_: torch.nn.Linear
    in_features: 4  # x, y, z, intensity (use_dim: [0, 1, 2, 3])
    out_features: 64

  decoder:
    _target_: torch.nn.Linear
    in_features: 64
    out_features: ${model.num_classes}

  optimizer: ${optimizer}
  scheduler:
    _target_: torch.optim.lr_scheduler.CosineAnnealingLR
    _partial_: true
    T_max: ${trainer.max_epochs}

trainer:
  max_epochs: ???

data_preprocessor:
  preprocessor_modules: []
```

The dataset base declares the classes the model trains under `taxonomy` and the metric suites
from the `metrics` group of the evaluated database. Every model family writes its own optimizer
in its base, as above. The experiment
root declares `metric_suites`, `metric_ranges`, `database` and the experiment name as mandatory, so a
leaf cannot run until it names them.

Create a range base per database that composes its metric suites and datamodule, declares the
classes the model trains, requires the taxonomy that folds the labels of the database onto them
and writes the pipelines under `datasets.train` and `datasets.test`:

```yaml title="autoware_ml/configs/tasks/my_task/my_model/t4dataset/base_122m.yaml"
# @package _global_
defaults:
  - ../base
  - /metrics/t4dataset/segmentation3d/default_segmentation3d_metrics
  - /metrics/t4dataset/segmentation3d@metric_suites: default_segmentation3d_metric_suites
  - /metrics/t4dataset/segmentation3d@metric_ranges: default_segmentation3d_120m_metric_ranges
  - /datamodule@datamodule: t4dataset/default_segmentation3d_datamodule
  # The experiment selects the taxonomy that folds the labels of its database onto the classes
  - /database/t4dataset/taxonomy/segmentation3d@taxonomy.segmentation3d: ???
  # The experiment selects the ego of the platform it evaluates on
  - /ego@ego: ???
  - _self_

taxonomy:
  segmentation3d:
    class_names:
      - car
      - pedestrian
      - driveable_flat
      - vegetation

point_cloud_range: [-122.88, -122.88, -3.0, 122.88, 122.88, 5.0]

datasets:
  train:
    transforms:
      _target_: autoware_ml.transforms.base.TransformsCompose
      _convert_: all
      pipeline:
        - _target_: autoware_ml.transforms.point_cloud.loading.LoadPointsFromFile
          use_dim: [0, 1, 2, 3]
        - _target_: autoware_ml.transforms.camera_lidar.geometry.GlobalRotScaleTrans
          yaw_rot_range: [-3.14159265, 3.14159265]
          scale_ratio_range: [0.9, 1.1]
          translation_std: [0.5, 0.5, 0.2]
        - _target_: autoware_ml.transforms.point_cloud.geometry.PointsRangeFilter
          points_range: ${point_cloud_range}
  test:
    transforms:
      _target_: autoware_ml.transforms.base.TransformsCompose
      _convert_: all
      pipeline:
        - _target_: autoware_ml.transforms.point_cloud.loading.LoadPointsFromFile
          use_dim: [0, 1, 2, 3]
        - _target_: autoware_ml.transforms.point_cloud.geometry.PointsRangeFilter
          points_range: ${point_cloud_range}

# Batch size and workers reach every dataloader from the top level, only the exceptions go here.
datamodule:
  train_dataloader:
    shuffle: true
  predict_dataloader:
    batch_size: 1
```

A leaf binds the base to a database with the batch size, epochs and experiment name. A nuScenes
leaf ships with the package. A T4Dataset leaf lives in an external config root next to its
database and taxonomy and also selects the taxonomy, see
[Configuration](../user-guide/configuration.md#external-configs-and-scenario-lists):

```yaml title="/path/to/configs/tasks/my_task/my_model/t4dataset/my_model_b8_50e_t4dataset_122m.yaml"
# @package _global_
defaults:
  - base_122m
  - /database@database: t4dataset/my_database
  - override /database/t4dataset/taxonomy/segmentation3d@taxonomy.segmentation3d: my_taxonomy
  - override /ego@ego: my_ego
  - _self_

batch_size: 8
num_workers: 4
experiment_group_name: my_model/${database.version}/t4dataset
experiment_name: my_model_b8_50e_t4dataset_122m

trainer:
  max_epochs: 50

callbacks:
  dynamic_validation:
    epoch_intervals: [[0, 5], [40, 1]]
```

The dataset configs leave `transforms` required, so every experiment writes the pipeline of the
training and test datasets under `datasets`. Validation and predict use the test pipeline. Models
never share a pipeline, a model that needs the same steps copies them.

A run can mix several corpora. Every entry of `datamodule.sources` is a `DatasetSource` that
Hydra instantiates. It names a database, the dataset of every split it serves, and how many
times its frames appear in one training epoch (`repeat`). A dataset config names the database
it reads (`database_root_path`, `lidar_intensity_scale`) and whether the boxes and semantic
masks of that corpus supervise the run (`det3d_supervised`, `seg3d_supervised`), so a source
over another database composes its own copy of the split dataset config with that database's
values. The default source `main` serves every split with the composed `datasets.train` and
`datasets.test`:

```yaml
defaults:
  # A copy of the training dataset config for a second database composed into the task
  - /datamodule/t4dataset/datasets/det3d_seg3d@datasets.extra_train: default_det3d_seg3d_train_dataset

datasets:
  extra_train:
    database_root_path: ${extra_database.root_path}
    lidar_intensity_scale: ${extra_database.lidar_intensity_scale}
    # Only the semantic masks of this corpus supervise the run
    det3d_supervised: false
    transforms: ${datasets.train.transforms}

datamodule:
  sources:
    extra:
      _target_: autoware_ml.datamodule.sources.DatasetSource
      database: ${extra_database}
      train_dataset: ${datasets.extra_train}
      repeat: 2
```

!!! note
    The trainer, callbacks, deploy and path settings come from the modules under
    `autoware_ml/configs/defaults/modules/` and the experiment logger from the `logger` config
    group in `autoware_ml/configs/logger/`, composed by
    `autoware_ml/configs/tasks/default_task.yaml`.

Runtime preprocessing lives at the top level of the composed config and is
attached to the model by the entrypoints.

## Step 4: Add Transforms (Optional)

Transforms take a `ModelGTSample` and return the updated sample. The sample is a named tuple,
so a transform returns a copy with `_replace()`:

```python title="autoware_ml/transforms/point_cloud/my_transform.py"
import numpy as np

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.base import BaseTransform


class MyAugmentation(BaseTransform):
    _required_keys = ["point_cloud_data"]

    def __init__(self, probability: float = 0.5, intensity: float = 0.1):
        # BaseTransform skips the transform with the remaining probability
        super().__init__(probability=probability)
        self.intensity = intensity

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        point_cloud_data = model_gt_sample.point_cloud_data
        # Your augmentation logic on point_cloud_data
        return model_gt_sample._replace(point_cloud_data=point_cloud_data)
```

Add the transform to the training pipeline of your range base:

```yaml title="autoware_ml/configs/tasks/my_task/my_model/t4dataset/base_122m.yaml"
datasets:
  train:
    transforms:
      _target_: autoware_ml.transforms.base.TransformsCompose
      _convert_: all
      pipeline:
        - _target_: autoware_ml.transforms.point_cloud.loading.LoadPointsFromFile
          use_dim: [0, 1, 2, 3]
        - _target_: autoware_ml.transforms.point_cloud.my_transform.MyAugmentation
          probability: 0.5
          intensity: 0.1
```

## Step 5: Add Runtime Data Preprocessing (Optional)

Runtime preprocessing runs on the target device after batch transfer and
before the forward pass. It is configured at the top level as `data_preprocessor`, a
`DataPreprocessor` holding `DataPreprocessorModule` instances, and handed to the model by the
builders.

If your task needs custom preprocessing:

```python title="autoware_ml/preprocessing/my_preprocessing/my_preprocessing.py"
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.preprocessing.data_preprocessor_modules import DataPreprocessorModule


class MyPreprocessingLayer(DataPreprocessorModule):
    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def __call__(self, batch_inputs: ModelBatchInputs, *, is_training: bool) -> ModelBatchInputs:
        batch = batch_inputs.multi_task_gt_batch
        points = batch.point_cloud_gt_batch
        scaled = points._replace(points=points.points * self.scale)
        return batch_inputs.replace(multi_task_gt_batch=batch._replace(point_cloud_gt_batch=scaled))
```

Add to config:

```yaml
data_preprocessor:
  preprocessor_modules:
    - _target_: autoware_ml.preprocessing.my_preprocessing.my_preprocessing.MyPreprocessingLayer
      scale: 1.0
```

!!! warning
    Preprocessing modules derive `DataPreprocessorModule`, accept `ModelBatchInputs` and the
    keyword `is_training`, and return `ModelBatchInputs` with the features they compute added or
    the data they change replaced.

Output-side shaping (logits -> probabilities, decoder scatter, voxel-to-point mapping, etc.) belongs
**inside the model** - in `forward()`, `compute_metrics()` or `decode_outputs()`.

## Step 6: Train and Deploy

### Config Naming Convention

Task configs should follow:

```text
<task>/<model>/<dataset>/<variant>_<dataset>_<range>
```

Use these rules when creating `<variant>`:

- include only future-distinguishing choices such as backbone, modality, voxel size, or range
- do not encode properties that are inherent to the model family
- normalize voxel sizes as `voxel020`, `voxel005`
- encode ranges as human-readable suffixes such as `51m`, `54m`, `120m`, `122m`
- keep dataset names explicit and stable, for example `nuscenes` and `t4dataset`

Examples:

```text
segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m
detection3d/centerpoint/nuscenes/voxel020_second_secfpn_b16_30e_nuscenes_51m
my_task/my_model/my_dataset/my_variant_my_dataset_51m
```

Before deploying, add your model's export modules to the config, see
[Export Modules](../user-guide/deployment.md#export-modules).

```bash
# Train
autoware-ml train --config-name my_task/my_model/my_config

# Deploy
autoware-ml deploy \
    --config-name my_task/my_model/my_config \
    --weights mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/checkpoints/last.ckpt
```

## Common Patterns

### Multiple Inputs

```python
def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
    voxels_data = multi_task_batch_inputs.voxels_data
    image_data = multi_task_batch_inputs.image_data
    lidar_features = self.lidar_encoder(voxels_data.voxels, voxels_data.coords)
    img_features = self.image_encoder(image_data.images)
    fused = torch.cat([img_features, lidar_features], dim=1)
    return self.head(fused)
```

Every input is a field of `ModelBatchInputs`: the voxels come from the voxelizer module of the
`data_preprocessor`, the images from the collated `ImageGTBatch`. A field nothing filled is
`None`, so a model states its needs by the fields it reads.

### Multiple Tasks

```python
def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
    features = self.backbone(multi_task_batch_inputs.voxels_data)
    return ModelOutputs(
        detection3d_head_outputs=Detection3DHeadOutputs(
            center_head_outputs=None, transfusion_head_outputs=self.bbox_head(features)
        ),
        segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=self.seg3d_head(features)),
    )

def compute_metrics(self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs):
    gt_batch = multi_task_batch_inputs.multi_task_gt_batch
    gt_detections = gt_batch.detection3d_gt_batch
    box_losses = self.bbox_head.loss(
        outputs=outputs.detection3d(),
        gt_bboxes_3d=gt_detections.gt_bboxes_3d,
        gt_labels_3d=gt_detections.gt_labels_3d,
        gt_valid_bboxes=gt_detections.gt_valid_bboxes,
    )
    seg3d_loss = self.seg3d_loss(
        outputs.segmentation3d().logits, gt_batch.segmentation3d_gt_batch.gt_semantic_masks
    )
    return {"loss": box_losses["loss"] + seg3d_loss, "seg3d_loss": seg3d_loss}
```
