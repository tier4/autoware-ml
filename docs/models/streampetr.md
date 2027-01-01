---
icon: lucide/cctv
---

# StreamPETR

<!-- cspell:ignore fcos3d imgbackbone -->

StreamPETR is a camera-based 3D object detection model integrated under the `detection3d` task namespace. It uses a multiview image backbone, a feature pyramid neck, and a native query-based detection head with a streaming memory queue for temporal modeling.

## Summary

| Property     | Value                                                       |
| ------------ | ----------------------------------------------------------- |
| Task         | 3D object detection                                         |
| Modality     | Camera                                                      |
| Input        | Synchronized multiview images                               |
| Output       | 3D bounding boxes and class scores                          |
| Architecture | Multiview VoVNet/FinestLevelRefinedFPN + query decoder head |
| Datasets     | NuScenes, T4Dataset                                         |

## Available Configurations

Experiment configs live under `tasks/detection3d/streampetr/<dataset>/` of a config root and are passed to the CLI as the path relative to `tasks/`. The nuScenes pretrain is bundled. For T4Dataset the bundled configs stop at the base `t4dataset/base_51m.yaml`: it declares the classes the model trains and requires the taxonomy that folds the labels of the database onto them and the ego of the platform, so the T4 stages live in an external config root, see [Configuration](../user-guide/configuration.md#external-configs-and-scenario-lists). The leaves below are the three stages of the production training flow; `autoware_ml/utils/config/tests/external_configs/` holds a T4Dataset leaf of the same shape that keeps the base composing in CI.

| Leaf                                                                 | Database                                          | Weights                                               |
| -------------------------------------------------------------------- | ------------------------------------------------- | ----------------------------------------------------- |
| `nuscenes/vov99_flrfpn_320x800_b8_30e_nuscenes_51m_pretrain`         | nuScenes                                          | RGB-stem DD3D/FCOS3D VoVNet-99 given with `--weights` |
| `t4dataset/vov99_flrfpn_480x640_b8_35e_t4dataset_51m_gen1_gen2_base` | T4Dataset gen1 + gen2 base (external config root) | Fine-tuned from the stage-1 checkpoint (`--weights`)  |
| `t4dataset/vov99_flrfpn_480x640_b16_35e_t4dataset_51m_j6gen2_base`   | T4Dataset j6gen2 (external config root)           | Fine-tuned from the stage-2 checkpoint (`--weights`)  |

The leaf name spells out its variant: the backbone and neck, the image size, the batch size, the epoch count, the detection range and, last, its stage of the training flow: `pretrain`, or the T4 databases the stage trains on. The configs are layered so that each file owns one concern:

| File                          | Owns                                                                                                                                                                                                     |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `base.yaml`                   | Model architecture and head recipe, image normalization and grid mask, optimizer, LR schedule, trainer settings, ONNX modules                                                                            |
| `focal2d_head.yaml`           | The auxiliary 2D head block (`model.auxiliary_2d_head`), composed by the dataset bases                                                                                                                   |
| `<dataset>/base_<range>.yaml` | Trained classes, detection range, image size, camera order, gradient clipping and LR floor of a recipe that differs from the base, metrics, partial annotations, transforms and the streaming datamodule |
| `<dataset>/<leaf>.yaml`       | Database, taxonomy and ego selection, GPU count, batch size, experiment name, epochs, learning rates and the pretrained weights                                                                          |

## Training

The production model is trained in three stages, each one initialized from the `best.ckpt` of the previous one:

| Stage | Leaf                                                                 | Database                                      | Epochs | Total batch / LR | Init from                      |
| ----- | -------------------------------------------------------------------- | --------------------------------------------- | ------ | ---------------- | ------------------------------ |
| 1     | `nuscenes/vov99_flrfpn_320x800_b8_30e_nuscenes_51m_pretrain`         | `nuscenes_base`                               | 30     | 32 / 8e-4        | RGB-stem DD3D/FCOS3D VoVNet-99 |
| 2     | `t4dataset/vov99_flrfpn_480x640_b8_35e_t4dataset_51m_gen1_gen2_base` | `t4dataset_gen1_base` + `t4dataset_gen2_base` | 35     | 32 / 2e-4        | stage-1 `best.ckpt`            |
| 3     | `t4dataset/vov99_flrfpn_480x640_b16_35e_t4dataset_51m_j6gen2_base`   | `t4dataset_j6gen2_base`                       | 35     | 64 / 4e-4        | stage-2 `best.ckpt`            |

Every leaf pins the recipe of its accepted run: the GPU count, the per-GPU batch and the learning rates. There is no `auto_scale_lr`, so for another total batch size rescale both learning rates linearly (the header of every leaf states its base). The `img_backbone` learning rate is always a tenth of the base one, set via `model.optimizer_group_overrides.img_backbone.lr`, and the LR schedule is bound to `trainer.max_epochs`. Validation runs every 5 epochs and then every epoch over the last 10 (`callbacks.dynamic_validation.epoch_intervals`); `best.ckpt` is selected by `val/det3d/mAP`.

Every dataloader streams the frames of its scenes in the order of their sample time: the range base composes `/datamodule/streaming@datamodule: default_streaming_datamodule` after the database datamodule, which makes it a `StreamingDataModule`. Its sampler joins the scenes and cuts their frames into one lane per batch position of every rank, and a lane cut inside a scene starts a new stream there. A shorter lane ends with a padding slot that the model leaves out of the loss and the metrics, so every split serves every frame exactly once on any number of GPUs. The training split reshuffles the order of the scenes every epoch from the experiment `seed`.

During training the auxiliary 2D head (`FocalHead2D`, `focal2d_head.yaml`) supervises the image features with the 2D boxes that `LoadAnnotations2DFromBoxes3D` projects from the augmented 3D boxes. The projection runs before the range filter, so the 2D targets keep the objects outside the 3D range, as those of the reference do. The T4 stages also project before they drop the boxes recorded with fewer than two lidar points, so the 2D targets keep those boxes too. Evaluation and the exported graphs never run it.

`--weights` accepts the Lightning checkpoint of the previous stage directly, and stage 2 -> 3 needs nothing else. Every stage trains the same 7 classes, but stage 1 -> 2 crosses taxonomies whose last two classes are swapped: the nuScenes taxonomy lists `car, truck, bus, bicycle, pedestrian, traffic_cone, barrier`, and the T4 base declares `barrier, traffic_cone`, the order the other T4 detectors train, and the T4 stages select the `default_dynamic` taxonomy of the external config root that folds the T4 labels onto it. `--weights` loads by shape, so a stage-1 checkpoint loads into stage 2 without a warning, with the rows of class 5 and 6 of the `bbox_head.cls_branches.*` final Linear layers (one per decoder layer) and of the `auxiliary_2d_head.cls` and `auxiliary_2d_head.heatmap` convs swapped: the decoder would start stage 2 scoring barriers as traffic cones. Permute those rows of the stage-1 checkpoint into the T4 order first (no other tensor depends on the class order):

```python
import torch

NUSCENES = ["car", "truck", "bus", "bicycle", "pedestrian", "traffic_cone", "barrier"]
T4 = ["car", "truck", "bus", "bicycle", "pedestrian", "barrier", "traffic_cone"]
rows = [NUSCENES.index(name) for name in T4]  # [0, 1, 2, 3, 4, 6, 5]

checkpoint = torch.load("stage1_best.ckpt", map_location="cpu", weights_only=False)
state = checkpoint["state_dict"]
for key, value in list(state.items()):
    is_decoder_cls = key.startswith("bbox_head.cls_branches.") and value.shape[0] == len(T4)
    if is_decoder_cls or key.startswith(("auxiliary_2d_head.cls.", "auxiliary_2d_head.heatmap.")):
        state[key] = value[rows].clone()
torch.save(checkpoint, "stage1_best_t4_order.ckpt")
```

`autoware_ml/models/detection3d/tests/test_streampetr_class_permutation.py` checks this permutation: the per-class logits of the permuted model are those of the source model with the columns reordered. The model package of a T4-trained graph lists the classes in the T4 order too (see Deployment).

The T4 stages train `traffic_cone` and `barrier` with partial annotations (`model.partial_annotations`, as the other T4 detectors): a frame whose scenario is flagged as annotated without them does not supervise those two classes in either head, so the detector is not taught they are absent. The flag comes from the scenario lists through the record table (`traffic_cone_barrier_bbox_status`) and the batch (`gt_traffic_cone_barrier_bbox_status`); a scenario without a status (`<scene>/<version>`, or `none` as its last segment) counts as annotated, so list a scenario annotated without cones and barriers with `false`. The nuScenes stage supervises every class (`partial_annotations: null`). Stage 2 reads the gen1 and the gen2 base corpora as two dataset sources of one datamodule, both under the same taxonomy.

The cameras of a T4 vehicle see parts of the vehicle itself, its body or mirrors, always at the same place in the image. The T4 training pipelines paint these regions black (`MaskEgoVehicle`) and drop the boxes they hide from every camera that sees them (`BBoxesEgoVehicleFilter`), both before the crop and flip of the image augmentation, as the polygons are normalized to the whole image. The regions are set by `ego_vehicle_polygons`, normalized `[[x0, y0], [x1, y1], ...]` polygons for every database, named without its version for all versions (`db_j6gen2`) or with it for one version (`db_j6gen2_v11`, which replaces the unversioned one as a whole), and every camera; a database or a camera without a polygon is not masked. Every T4 experiment sets them, `{}` for one without an ego vehicle in view. The two steps sit before the stream-consistent augmentations, which seed their draws with their index in the pipeline, so the two steps count in that index even when no polygon is set. The T4 test pipelines paint the same regions (`MaskEgoVehicle` only), as the deployed node `autoware_camera_streampetr` masks its input images too, so the metrics are taken on the images the model gets in the car; they keep every box. T4 images are stored undistorted, so with `camera_target_intrinsics: null` the polygons here and the node's, which it draws after undistorting its input, sit on the same image geometry; with a target geometry set they are those of the target geometry, see below. The node reads its own polygons per camera id from its parameter file, so the two sets have to be kept in sync by hand. Evaluation was unmasked before, which matched the earlier test results; masked and unmasked metrics are not comparable.

The T4 pipelines load the cameras with `cover_size: ${image_size}` (`LoadImagesFromFile`): right after decoding, an image is downscaled with an antialiased bilinear filter, its aspect ratio kept, until it just covers 480x640 (a 2880x1860 image becomes 744x480), and `ResizeCropFlipRotImage` then resizes by a factor within 2% of one. Without it the dataloader workers allocate every camera at its stored resolution as float32, which slows a training step several times. The downscale comes before the ego vehicle mask, so the regions are painted and the boxes are tested on the downscaled image; the polygons are normalized, so they cover the same part of the image. A model trained this way expects images downscaled with the same kind of filter at inference: a downscale without antialiasing costs accuracy, so a deployment has to use an antialiased one too. The nuScenes stage loads the images as stored, as its resize range is an absolute one.

The stored images of a T4 database are pinhole images, but the vehicles of a platform do not have to share their intrinsics: the projection matrix of the calibration file of each vehicle decides them when a scene is converted, so one vehicle can keep the full field of view with pixels that are not square while another uses square pixels. `camera_target_intrinsics` and `camera_target_image_size` name one pinhole geometry that every camera is served in, 3x3 intrinsics and the `[height, width]` of the image they are written for; the two are set together. `LoadImagesFromFile(target_intrinsics=..., target_image_size=...)` resamples a camera whose intrinsics differ by more than a hundredth of a pixel, or whose stored image has another size, into an image of the target size, before `cover_size`, and its intrinsics and lidar2image become those of the target; a camera that has the target intrinsics and size already is served as stored. So a database stored at another resolution, such as the 1440x1080 images next to the 2880x1860 ones, is rendered into the same geometry. What the target geometry sees and the stored image does not hold is black, and a box that falls there still counts as seen; what the stored image holds outside the target view is lost. The resampling has no anti-aliasing filter, so a target that shrinks the stored image aliases. The stored images have to be undistorted already: `UndistortImage` after the loader does not raise for a camera that is only resampled, it replaces the target intrinsics of a camera with distortion coefficients. The resampled image is the raw image of the pipeline: `ego_vehicle_polygons` are then those of the target geometry, one set per platform instead of one per vehicle, and the deployed node has to be given its images in the same geometry. `null`, the default for both, serves every camera as stored.

### Stage 1 — nuScenes pretrain

```bash
autoware-ml train \
    --config-name detection3d/streampetr/nuscenes/vov99_flrfpn_320x800_b8_30e_nuscenes_51m_pretrain \
    --weights <rgb_stem_vovnet_backbone.pth>
```

Stage 1 trains at the ±51.2 m range of the reference recipe and of the T4 stages: the head normalizes its learned reference points by the range, so they carry over to stage 2. In z the two frames differ: the nuScenes boxes are kept in the `lidar_forward` frame, with its origin at LIDAR_TOP about 1.84 m above the ground, so stage 1 spans -5 to 3 m, while the T4 stages measure z from the ground (base_link) and span -3 to 5 m. Both cover the same slab above the road.

The backbone init is the upstream StreamPETR DD3D/FCOS3D-pretrained VoVNet-99 (`fcos3d_vovnet_imgbackbone-remapped.pth`, BGR); without it the recipe underperforms. The detector keeps its backbone inside its image feature extractor, so the file's `img_backbone.*` tensors are renamed to `image_feature_extractor.img_backbone.*` (under the original names no tensor matches and `--weights` fails) and the stem conv is flipped to RGB:

```python
import torch

state = torch.load("fcos3d_vovnet_imgbackbone-remapped.pth", map_location="cpu")
state = state.get("state_dict", state)
backbone = {
    f"image_feature_extractor.{key}": value
    for key, value in state.items()
    if key.startswith("img_backbone.")
}
stem = "image_feature_extractor.img_backbone.stem.stem_1/conv.weight"
backbone[stem] = backbone[stem][:, [2, 1, 0]].contiguous()  # BGR -> RGB
torch.save({"state_dict": backbone}, "rgb_stem_vovnet_backbone.pth")
```

The training log should report `Loaded matching weight tensors: 626/894` for this init. Watch the first few hundred iterations: at lr 8e-4 with grad-clip 35 a loss spike or NaN means both learning rates should back off (for example to 6e-4 / 6e-5).

### Stage 2 — T4 gen1 + gen2 base

```bash
autoware-ml train \
    --config-name detection3d/streampetr/t4dataset/vov99_flrfpn_480x640_b8_35e_t4dataset_51m_gen1_gen2_base \
    --weights stage1_best_t4_order.ckpt
```

`stage1_best_t4_order.ckpt` is the stage-1 `best.ckpt` with its classification rows permuted into the T4 class order (see the snippet above). Cross-stage checkpoint loads must report `Loaded matching weight tensors: 894/894`: the nuScenes and T4 stages share the same 7-class head shapes, so nothing is dropped.

### Stage 3 — j6gen2 fine-tune

```bash
autoware-ml train \
    --config-name detection3d/streampetr/t4dataset/vov99_flrfpn_480x640_b16_35e_t4dataset_51m_j6gen2_base \
    --weights <stage-2 best.ckpt>
```

Checkpoints are written to `mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/checkpoints/` as `best.ckpt` and `last.ckpt`. For a pipeline validation run add `+trainer.fast_dev_run=true`. For a short real run instead (for example `trainer.max_epochs=1`) also set `callbacks.dynamic_validation.epoch_intervals=[[0,1]]`: validation defaults to every 5 epochs, and a run that finishes without ever validating fails at teardown. Every leaf pins `trainer.devices: 4`, so on a machine with fewer GPUs add `trainer.devices=1` to either run.

Resuming an interrupted run: `--resume-checkpoint <last.ckpt>` (mutually exclusive with `--weights`; repeat every other CLI override, they are not restored from the checkpoint; add `--new-run` only to fork a new MLflow run).

## Evaluation

```bash
autoware-ml test \
    --config-name detection3d/streampetr/t4dataset/vov99_flrfpn_480x640_b16_35e_t4dataset_51m_j6gen2_base \
    --weights <stage-3 best.ckpt>
```

The headline number is the `0-121m` bucket mAP, directly comparable to AWML T4MetricV2's `mAP_center_distance_bev` in the `bev_center_0.0-121.0` evaluator:

1. **`gt_num_points` reaches the metric**, so the evaluation drops the boxes with fewer than `min_num_points` lidar points as T4MetricV2 does; the training pipelines drop them from the 3D targets with `BBoxesMinPointsFilter` reading the same recorded count (`use_bbox_num_lidar_points`). The filter runs after the 2D projection, so these boxes stay targets of the auxiliary 2D head.
2. **No radial `eval_class_range` cap inside the pc_range square.** The GT is already limited to the ±51.2 m square by the pipeline `BBoxesRangeFilter`. A radial cap at 51.2 m would remove the corners of the square from the GT while the corner predictions stayed and became false positives, which T4MetricV2 (radial on both GT and predictions) cannot reproduce. The `default_dynamic` taxonomy therefore evaluates every class up to 121 m, a no-op inside the square, and the T4 distance buckets mirror those of T4MetricV2 (0-50 / 50-90 / 90-121 / 0-121 m).

Evaluation runs on a single device by default so metrics are deterministic. Pass `--use-config-devices` to keep the `trainer.devices` from the config. Validation during training and `autoware-ml test` stream one lane per rank, so every frame is scored exactly once on any number of GPUs.

## Deployment

```bash
autoware-ml deploy \
    --config-name detection3d/streampetr/t4dataset/vov99_flrfpn_480x640_b16_35e_t4dataset_51m_j6gen2_base \
    --weights <stage-3 best.ckpt> \
    --release v1.0.0
```

The model declares the three graphs the runtime node binds (`extract_img_feat`, `position_embedding`, `pts_head_memory`) in `deployment_graphs()`, and `deployment_forward()` runs them one frame at a time: it keeps the memory bank between frames, ages it by the time to the next frame and binds the motion since the previous frame as the ego pose. The export traces the graphs on the first frame of the predict split. They take one frame, so the predict dataloader keeps `batch_size: 1`. A model has one deployed stream, so two backends that run the same frames run them one after the other, not in turns. `extract_img_feat` takes images normalized with the ImageNet statistics: the node normalizes the camera images itself, so the `BatchNormalizeImages` layer of the training preprocessing is not part of the graph.

`pts_head_memory` emits the predictions of the last decoder layer only: `all_cls_scores` is `(1, 7, 900)` and `all_bbox_preds` is `(1, 10, 900)`, one column per query (644 learned and 256 propagated). The model package that ships a graph of this export to the autoware.universe node must therefore set `num_proposals: 900`, and list `model_params.class_names` in the order of the trained taxonomy: `BARRIER` before `TRAFFIC_CONE` for the T4 stages. A stream starts from an all-zero memory bank, so the node must clear the memory tensors when it allocates and resets them (autoware.universe #13267), and it should bind the motion since the previous frame as the ego pose (autoware.universe #13549).

Exports land in `mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/exports/` of a dedicated deploy run linked to the training run. Every module is stamped with its provenance and the `--release` version. Omit `--release` only for throwaway exports, which are stamped `unversioned`. TensorRT engine generation is disabled in the base config (`deploy.tensorrt.enabled=false`); it has not been validated for these graphs yet.

## Implementation

| Path                                                                 | Description                                                                    |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `autoware_ml/models/detection3d/streampetr.py`                       | StreamPETR model wrapper                                                       |
| `autoware_ml/models/detection3d/heads/streampetr.py`                 | Query-based detection head                                                     |
| `autoware_ml/models/detection2d/heads/focal2d.py`                    | Auxiliary 2D head (FocalHead2D)                                                |
| `autoware_ml/models/detection3d/task_modules/partial_annotations.py` | Annotated class masks of the partial annotations                               |
| `autoware_ml/models/common/backbones/vovnet.py`                      | Multiview image backbone                                                       |
| `autoware_ml/models/common/multiview_image_encoder.py`               | Per-camera image encoder shared with BEVFusion                                 |
| `autoware_ml/models/common/necks/fpn.py`                             | `FinestLevelRefinedFPN` neck (CPFPN in the StreamPETR code base), on `BaseFPN` |
| `autoware_ml/models/detection3d/task_modules/`                       | Shared assigners, costs, coders, streaming memory                              |
| `autoware_ml/datamodule/streaming_data_module.py`                    | `StreamingDataModule`, the streaming datamodule                                |
| `autoware_ml/datamodule/samplers.py`                                 | `GroupStreamingSampler`, the scene lanes                                       |
| `autoware_ml/datamodule/base_dataset.py`                             | Scene grouping of the record table                                             |
| `autoware_ml/dataclasses/batch/frame_meta.py`                        | Per-frame pose, scene and sample time                                          |
| `autoware_ml/dataclasses/batch/detection2d.py`                       | 2D boxes padded to `max_num_2d_gt_bboxes`                                      |
| `autoware_ml/transforms/camera/annotations2d.py`                     | 2D targets projected from the 3D boxes                                         |
| `autoware_ml/transforms/camera/loading.py`                           | `LoadImagesFromFile`, with the target geometry and `cover_size` of T4 stages   |
| `autoware_ml/transforms/camera/permutation.py`                       | `ShuffleCameraOrder`, T4 training only                                         |
| `autoware_ml/transforms/camera/masking.py`                           | `MaskEgoVehicle`, `BBoxesEgoVehicleFilter`, T4 training only                   |
| `autoware_ml/transforms/camera/resize.py`                            | `ResizeCropFlipRotImage`, the image augmentation                               |
| `autoware_ml/transforms/camera_lidar/geometry.py`                    | `GlobalRotScaleTrans`, camera-only here                                        |
| `autoware_ml/preprocessing/camera/normalize.py`                      | Batched image normalization                                                    |
| `autoware_ml/utils/schedulers/iter_warmup_epoch_cosine.py`           | Warmup + epoch-cosine LR schedule                                              |
| `autoware_ml/configs/tasks/detection3d/streampetr/`                  | Task configurations                                                            |
| `autoware_ml/utils/config/tests/external_configs/`                   | T4Dataset leaf, database and taxonomy of CI                                    |

## Acknowledgment

<!-- cspell:ignore exiawsh -->
The Autoware-ML StreamPETR implementation was ported from the official streampetr
project by exiawsh.

<!-- cspell:ignore Shihao -->
- Repository: <https://github.com/exiawsh/streampetr>
- License: Apache License 2.0
- Paper: Wang, Shihao, et al. "Exploring Object-Centric Temporal Modeling for Efficient Multi-View 3D Object Detection" ICCV, 2023.
