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

Training draws the same tiers through the `train_calibration_misalignment` node, a `RigTieredCalibrationMisalignment`. Before the error, every camera, calibrated or not, is turned by a random rig rotation of up to 1 degree per axis, with tilt and pan capped at 32 pixels: the image is warped as the turned camera would see it and the extrinsics turn with it, so the two stay aligned. Half of the small rotation errors then go to the image instead of the extrinsics, as a real camera drift under an unchanged stored calibration looks. The `joint_crop` node, a `JointCrop`, finally cuts every training image to a fixed size at a random position, 96 pixels from every border plus a jitter of 0-64 pixels, without rescaling. Without the rig and the crop, a fixed sensor layout puts the LiDAR points of every calibrated sample at the same positions on the network's 32-pixel grid, and the classifier can learn that LiDAR-only pattern instead of comparing the points with the image. Validation and test keep the plain perturbation on the full image.

In training, the preprocessor's ego occlusion places the camera with the extrinsics the points are drawn with (`occlusion_from_drawing_transform`), as a deployed node does; evaluation uses the noise-free extrinsics.

`CalibrationMisalignment`, which perturbs every activated axis of a miscalibrated camera at once, remains available as a transform.

`model.channels_last: true` keeps the backbone in the channels-last memory format, which trains faster on recent GPUs. The export copies the backbone back to the default format, so the exported graph does not change.

A fine-tune of trained weights, or a run at a high learning rate, can warm the learning rate up over its first epochs with `model.scheduler.warmup_epochs` and `model.scheduler.warmup_start_lr`.

## Implementation

| Path                                                                          | Description                                      |
| ----------------------------------------------------------------------------- | ------------------------------------------------ |
| `autoware_ml/models/calibration_status/`                                      | Model implementation                             |
| `autoware_ml/datamodule/t4dataset/dataset.py`                                 | T4Dataset records as a dataset                   |
| `autoware_ml/datamodule/nuscenes/dataset.py`                                  | nuScenes dataset                                 |
| `autoware_ml/transforms/camera_lidar/camera_lidar.py`                         | Calibration perturbation and LiDAR-camera fusion |
| `autoware_ml/transforms/camera/resize.py`                                     | Joint crop of the training images                |
| `autoware_ml/configs/datamodule/`                                             | Datamodule, dataset and transform configurations |
| `autoware_ml/configs/tasks/calibration_status/calibration_status_classifier/` | Experiment configurations                        |
