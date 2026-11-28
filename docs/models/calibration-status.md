---
icon: lucide/camera
---

# Calibration Status Classifier

The Calibration Status Classifier is a camera-LiDAR binary classification model for calibration health monitoring. It predicts whether the current sensor calibration is valid or whether recalibration is required.

## Summary

| Property     | Value                                                  |
| ------------ | ------------------------------------------------------ |
| Task         | Calibration status classification                      |
| Modality     | Camera and LiDAR                                       |
| Input        | Fused five-channel BGRDI image                         |
| Output       | Binary calibration status                              |
| Architecture | ResNet18 backbone with global average pooling and head |
| Datasets     | NuScenes, T4Dataset                                    |

## Available Configurations

Experiment configs live under `autoware_ml/configs/tasks/calibration_status/calibration_status_classifier/` and are passed to the CLI as the path relative to `tasks/`.

| Config Name                                                                          | Dataset   | Purpose                         |
| ------------------------------------------------------------------------------------ | --------- | ------------------------------- |
| `calibration_status/calibration_status_classifier/nuscenes/resnet18_b8_30e_nuscenes` | NuScenes  | Standard training configuration |
| `calibration_status/calibration_status_classifier/t4dataset/base`                    | T4Dataset | Standard training configuration |

The T4Dataset row is a base. A T4Dataset experiment binds it together with its database in an external config root, see [Configuration](../user-guide/configuration.md#external-configs-and-scenario-lists).

## Input Representation

The model consumes a fused image with five channels.

| Channel | Content                    |
| ------- | -------------------------- |
| `0-2`   | BGR image                  |
| `3`     | LiDAR depth projection     |
| `4`     | LiDAR intensity projection |

## Training

```bash
autoware-ml train --config-name calibration_status/calibration_status_classifier/nuscenes/resnet18_b8_30e_nuscenes
```

For a pipeline validation run:

```bash
autoware-ml train \
    --config-name calibration_status/calibration_status_classifier/nuscenes/resnet18_b8_30e_nuscenes \
    +trainer.fast_dev_run=true
```

## Evaluation

```bash
autoware-ml test \
    --config-name calibration_status/calibration_status_classifier/nuscenes/resnet18_b8_30e_nuscenes \
    --weights mlruns/calibration_status/NuScenesDataset-base-v1.0.0/nuscenes/resnet18_b8_30e_nuscenes/<run_id>/artifacts/checkpoints/best.ckpt
```

## Deployment

```bash
autoware-ml deploy \
    --config-name calibration_status/calibration_status_classifier/nuscenes/resnet18_b8_30e_nuscenes \
    --weights mlruns/calibration_status/NuScenesDataset-base-v1.0.0/nuscenes/resnet18_b8_30e_nuscenes/<run_id>/artifacts/checkpoints/best.ckpt
```

The exported model keeps the original calibration-status behavior and emits a
single probability tensor. Class labels can be derived downstream with
`argmax` when needed.

## Data Pipeline

The training pipeline includes image undistortion, synthetic calibration perturbation and channel-first tensor conversion. Calibration perturbation is used to generate positive training samples representing miscalibrated sensor pairs.

The LiDAR depth and intensity channels are drawn on the device once a batch arrives, by the `LidarCameraFusionPreprocessor` of the base config's `data_preprocessor`, instead of in the data loader workers. The channels are pixel-identical to the `LidarCameraFusion` transform, which drawing them per sample on the CPU made the most expensive step of a sample. The images must be undistorted when they reach it, as the pipelines' `UndistortImage` leaves them.

The perturbation is the `calibration_misalignment` node of the base config, which the training and test pipelines share. It is a `TieredCalibrationMisalignment`: half of the miscalibrated cameras are wrong on one axis and the others on a random subset of axes, 80 % of them by a small error of 0.1-0.3 degrees and 5-15 cm and the others by 0.3-8 degrees and 0.15-1 m, so the classifier learns to catch a single small drift as well as a gross error. An experiment changes the noise once for both pipelines, for example:

```yaml
calibration_misalignment:
  small_tier_probability: 0.9
```

`CalibrationMisalignment`, which perturbs every activated axis of a miscalibrated camera at once, remains available as a transform.

A fine-tune of trained weights, or a run at a high learning rate, can warm the learning rate up over its first epochs with `model.scheduler.warmup_epochs` and `model.scheduler.warmup_start_lr`.

## Implementation

| Path                                                                          | Description                                      |
| ----------------------------------------------------------------------------- | ------------------------------------------------ |
| `autoware_ml/models/calibration_status/`                                      | Model implementation                             |
| `autoware_ml/datamodule/t4dataset/dataset.py`                                 | T4Dataset records as a dataset                   |
| `autoware_ml/datamodule/nuscenes/dataset.py`                                  | nuScenes dataset                                 |
| `autoware_ml/transforms/camera_lidar/camera_lidar.py`                         | Calibration perturbation and LiDAR-camera fusion |
| `autoware_ml/configs/datamodule/`                                             | Datamodule, dataset and transform configurations |
| `autoware_ml/configs/tasks/calibration_status/calibration_status_classifier/` | Experiment configurations                        |
