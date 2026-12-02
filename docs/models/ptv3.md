---
icon: lucide/dice-5
---

# PointTransformerV3

PointTransformerV3 is a LiDAR encoder for LiDAR 3D semantic segmentation and
3D object detection. The shared component is the hierarchical PTv3 **encoder**
(`PointTransformerV3Encoder`); each task owns its head:

- Segmentation: `PTv3Seg3DDecoderHead` unpools the deepest encoder stage back to
  full resolution through the encoder skip chain and classifies each point.
- Detection: `PTv3Det3DBEVNeck` fuses the two coarsest encoder stages
  (`PTv3Det3DFeatureFusion`), scatters them onto a dense BEV canvas at the
  detection-head resolution, and feeds a `TransFusionHead`.

The models read single lidar frames, every point as `(x, y, z, intensity)`. The voxel feature
encoder turns each voxel into the mean x, y, z and intensity of its points, 4 features per voxel,
and the detection heads predict no velocity. The 6 cm teacher reads the current frame and one
past sweep, every point with a time lag. Its voxel feature encoder places each voxel at its
current frame points and describes the past and future points relative to that position, 17
features per voxel, and its detection head predicts velocity. Segmentation is scored on the
current frame points only.

Because the detection branch taps the encoder only, finetuning the
segmentation head with a frozen encoder cannot change detection outputs - the
segmentation and detection checkpoints of a joint model stay independently
finetunable and stackable at deploy time.

The training path uses `flash-attn` for serialized attention. The export path
automatically disables flash attention and falls back to the standard attention
implementation so ONNX export remains supported.

## Summary

| Property     | Value                                                                                             |
| ------------ | ------------------------------------------------------------------------------------------------- |
| Task         | 3D semantic segmentation, 3D object detection                                                     |
| Modality     | LiDAR                                                                                             |
| Input        | Single point cloud of x, y, z and intensity, the 6 cm teacher adds one past sweep with a time lag |
| Output       | Point-wise semantic labels or 3D boxes/scores/classes                                             |
| Architecture | PointTransformerV3 with sparse convolution stem and task heads                                    |
| Datasets     | nuScenes, T4Dataset                                                                               |

## Available Configurations

| Config Name                                                  | Task                         | Dataset   | Head        | Range | Purpose                        |
| ------------------------------------------------------------ | ---------------------------- | --------- | ----------- | ----- | ------------------------------ |
| `segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m` | segmentation3d               | nuScenes  | Seg decoder | 51 m  | nuScenes segmentation          |
| `segmentation3d/ptv3/t4dataset/base_voxel012_122m`           | segmentation3d               | T4Dataset | Seg decoder | 122 m | T4Dataset segmentation         |
| `detection3d/ptv3/nuscenes/voxel005_b16_30e_nuscenes_51m`    | detection3d                  | nuScenes  | TransFusion | 51 m  | nuScenes detection             |
| `detection3d/ptv3/t4dataset/base_voxel012_122m`              | detection3d                  | T4Dataset | TransFusion | 122 m | T4Dataset detection            |
| `multi/ptv3/nuscenes/voxel005_b16_100e_nuscenes_51m`         | segmentation3d + detection3d | nuScenes  | TransFusion | 51 m  | Joint segmentation + detection |
| `multi/ptv3/t4dataset/base_voxel012_122m`                    | segmentation3d + detection3d | T4Dataset | TransFusion | 122 m | Joint segmentation + detection |

The T4Dataset rows are bases. They declare the classes the model trains and require the taxonomy
that folds the labels of the database onto them, so a T4Dataset experiment that binds one lives in
an external config root, see
[Configuration](../user-guide/configuration.md#external-configs-and-scenario-lists).

## Training

```bash
autoware-ml train --config-name segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m
autoware-ml train --config-name detection3d/ptv3/nuscenes/voxel005_b16_30e_nuscenes_51m
autoware-ml train --config-name multi/ptv3/nuscenes/voxel005_b16_100e_nuscenes_51m
```

For a pipeline validation run:

```bash
autoware-ml train \
    --config-name segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m \
    +trainer.fast_dev_run=true
```

### Mixed precision

The PTv3 and LitePT configs train and test under `trainer.precision=bf16-mixed`.
Override it with `trainer.precision=32-true` for an fp32 run.

`spconv` has no autocast support, so under autocast its convolutions run in
fp32. If `t4sparse` is installed (see
[Installation](../getting-started/installation.md)), sparse convolutions run
16-bit t4sparse kernels under autocast instead. Checkpoints are interchangeable.
The two libraries' `indice_key` caches are incompatible, so disable autocast
around whole stages only.

### Activation checkpointing

`model.encoder.activation_checkpointing=true` makes every encoder and decoder block keep only
its input during the forward pass and recompute its attention and MLP in the backward pass.
The activations of those sublayers are most of a PTv3 model's training memory, so this saves
most of it, at the price of running the attention and MLP forward a second time in every
training step. It is off by default and has no effect in evaluation or export.

As a reference, a large PTv3 at 6 cm voxels with one frame per GPU took 0.47 s per training
step with checkpointing instead of 0.42 s (about 12% slower), while its peak memory per frame
dropped from 20–36 GB to 8–15 GB.

Turn it on when training runs out of GPU memory, or when it lets you fit a larger batch, more
sweeps or a larger model that would not fit otherwise. Leave it off when the model already fits:
the run would then only be slower.

## Evaluation

```bash
autoware-ml test \
    --config-name segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m \
    --weights mlruns/ptv3_seg3d/NuScenesDataset-base-v1.0.0/nuscenes/voxel005_b16_50e_nuscenes_51m/<run_id>/artifacts/checkpoints/best.ckpt

autoware-ml test \
    --config-name detection3d/ptv3/nuscenes/voxel005_b16_30e_nuscenes_51m \
    --weights mlruns/ptv3/NuScenesDataset-base-v1.0.0/nuscenes/voxel005_b16_30e_nuscenes_51m/<run_id>/artifacts/checkpoints/best.ckpt
```

## Deployment

PointTransformerV3 ONNX export is available. The PTv3 configs keep
`deploy.tensorrt.enabled=false`: the `ptv3_encoder` and `ptv3_seg3d_head` engines
need the sparse convolution and `SegmentCSR` plugins
(`autoware::GetIndicePairsImplicitGemm`, `ImplicitGemm`, `SegmentCSR`) of
`autoware_tensorrt_plugins`, which the image does not include. A deploy lists the
libraries that hold them (see
[TensorRT Settings](../user-guide/deployment.md#tensorrt-settings)).

The T4 bases on the 12 cm grid (`segmentation3d`, `detection3d` and `multi`) carry
the TensorRT profile of every graph, in
`encoder_tensorrt_voxel012_122m.yaml`, `seg3d_head_tensorrt_voxel012_122m.yaml`
and `det3d_head_tensorrt_voxel012_122m.yaml`. With the libraries built, a deploy of
one of their PTv3 experiments builds the engines as well:

```bash
autoware-ml deploy \
    --config-name <T4 experiment on a base_voxel012_122m> \
    --weights <checkpoint> \
    deploy.tensorrt.enabled=true \
    'deploy.tensorrt.plugin_libraries=[/path/to/libautoware_tensorrt_plugins.so,/path/to/libautoware_tensorrt_plugins_spconv.so]'
```

The voxel counts of the profiles are those of the `autoware_ptv3` node
(`encoder.voxels_num` and `encoder.pooled_voxels_num_max` of its
`ptv3.param.yaml`): 16,000 to 354,000 voxels, and at most 214,000, 100,000,
40,000 and 17,000 on the four pooled levels. The engines accept the frames the
node's engines accept and nothing beyond. The preprocessing keeps up to
`max_voxels` (524,288) voxels, so a frame can exceed a range: the engine runner
then stops with an error naming the input and the range, where the node clips
the frame. No frame is truncated or skipped here. When the node's parameters
change, change the profiles with them; `test_tensorrt_profiles.py` derives every
dynamic axis from the two parameters.

The LitePT configs built on these bases inherit the profiles, but the encoder they
export has fewer inputs than the encoder profile names (see the export contract in
[LitePT](litept.md)), and the engine build refuses a profile entry that is not an
input. They export the ONNX graphs only.

The same bases set how the [verification](../user-guide/deployment.md#verifying-the-export)
compares each graph, in `encoder_verification_voxel012_122m.yaml`,
`seg3d_head_verification_voxel012_122m.yaml` and
`det3d_head_verification_voxel012_122m.yaml`, from differences measured on the
j6gen2 checkpoint: the encoder features within 0.1 (TF32), the segmentation
probabilities within 0.2 with 0.1 % of the labels free to flip, and the detection
head's `dense_heatmap` within 0.03 after the sigmoid. The detection head runs in
fp16, and its logits differ by up to about 10 where they are far below 0; the
scores do not. The head's other outputs are the proposals a TopK with
`sorted=False` selects, so they are skipped.

The nuScenes configs have no TensorRT profile, so they export the ONNX graphs
only:

```bash
autoware-ml deploy \
    --config-name segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m \
    --weights mlruns/ptv3_seg3d/NuScenesDataset-base-v1.0.0/nuscenes/voxel005_b16_50e_nuscenes_51m/<run_id>/artifacts/checkpoints/best.ckpt \
    deploy.tensorrt.enabled=false

autoware-ml deploy \
    --config-name detection3d/ptv3/nuscenes/voxel005_b16_30e_nuscenes_51m \
    --weights mlruns/ptv3/NuScenesDataset-base-v1.0.0/nuscenes/voxel005_b16_30e_nuscenes_51m/<run_id>/artifacts/checkpoints/best.ckpt \
    deploy.tensorrt.enabled=false
```

The deployment command switches PTv3 attention blocks into non-flash export
mode automatically.

Every shipped detection config, including the LitePT ones that inherit from
`multi/ptv3`, exports the detection head with TensorRT-fusable attention. Bf16 is
required for numerically stable operator fusion, so the configs pair the head flag
with an fp16 precision for the detection-head module:

```yaml
model:
  bbox_head:
    use_bf16_cross_attention: true
deploy:
  onnx:
    modules:
      ptv3_det3d_head:
        precision: fp16
```

Both settings are required to enable the fused path, and the resulting engine requires
an SM80 or newer GPU. Export refuses to run with only one of them set. To fall back to
the stable but slower non-fused attention path, disable both:

```bash
autoware-ml deploy \
    --config-name detection3d/ptv3/nuscenes/voxel005_b16_30e_nuscenes_51m \
    --weights <checkpoint> \
    model.bbox_head.use_bf16_cross_attention=false \
    deploy.onnx.modules.ptv3_det3d_head.precision=fp32
```

The exported ONNX model returns both `pred_labels` and `pred_probs`. The
probability output is produced by a final softmax layer, while training and
evaluation continue to use logits inside the Lightning model.

Deployment runs through export modules (`PTv3EncoderExportModule`,
`PTv3Seg3DHeadExportModule`, `PTv3Det3DHeadExportModule` in `ptv3_base.py` and
`detection3d/ptv3.py`), each holding the export copy its `prepare_for_export()`
makes and declaring its graph, so the training model is not mutated when
export-only sparse-convolution and serialization settings are applied.

The `height` channel of the detection head's `bbox_pred` output is the z of the
box gravity center. Earlier releases regressed the top face (`z + 0.5 * h`), and
the `autoware_ptv3` node still undoes that shift with `z = height - box_h * 0.5`
in `detection3d_postprocess.cu`. A model trained with this release therefore
needs the node updated to `z = height` (no half-height subtraction) before it is
deployed. Models trained before this release keep working with the current node.

### ONNX Preprocessing Contract

The exported PTv3 encoder ONNX expects all pooling-shape metadata to be
generated by preprocessing outside the engine. `N_0` is the input voxel count, `P` the
number of points a voxel keeps (`max_num_points` of the data preprocessing), and `O` is the
number of serialization orders.

| Base input             | Shape         | Meaning                                                                                                                                                                                                                                                                              |
| ---------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `voxels`               | `[N_0, P, C]` | Points of every voxel, zero padded. `C = 4` with `(x, y, z, intensity)` for the single frame models, `C = 5` with `(x, y, z, intensity, time_lag)` for the 6 cm teacher. `time_lag` is in seconds, 0 for the current frame, positive for a past sweep and negative for a future one. |
| `num_points_per_voxel` | `[N_0]`       | Number of points every voxel holds.                                                                                                                                                                                                                                                  |
| `grid_coord`           | `[N_0, 3]`    | Integer voxel coordinates.                                                                                                                                                                                                                                                           |
| `patch_order`          | `[O, Npad_0]` | The order padded to whole attention windows (see below).                                                                                                                                                                                                                             |
| `serialized_inverse`   | `[O, N_0]`    | Inverse of the serialization order per curve (argsort of the codes).                                                                                                                                                                                                                 |

`Npad_k = ceil(N_k / patch_size_k) * patch_size_k` is the padded length of level `k`. The
fill is described in [Attention window fill at export](#attention-window-fill-at-export);
the runtime must build `patch_order` with the per-level `patch_sizes` stamped into the
encoder's ONNX metadata.

For every encoder pooling stage `i`, with input voxel count `N_i` and pooled
output voxel count `M_i`, preprocessing also provides:

| Pooling metadata                          | Shape             | Meaning                                                                     |
| ----------------------------------------- | ----------------- | --------------------------------------------------------------------------- |
| `serialized_pooling_i_indices`            | `[N_i]`           | ONNX `Gather` indices grouping features before CSR reduction.               |
| `serialized_pooling_i_indptr`             | `[M_i + 1]`       | CSR row pointer consumed by `autoware::SegmentCSR`.                         |
| `serialized_pooling_i_cluster`            | `[N_i]`           | Input voxel to pooled voxel id mapping for unpooling.                       |
| `serialized_pooling_i_head_indices`       | `[M_i]`           | Representative input voxel for each pooled voxel.                           |
| `serialized_pooling_i_grid_coord`         | `[M_i, 3]`        | Integer coordinates of pooled voxels.                                       |
| `serialized_pooling_i_patch_order`        | `[O, Npad_{i+1}]` | The pooled level's (level `i + 1`) order padded to whole attention windows. |
| `serialized_pooling_i_serialized_inverse` | `[O, M_i]`        | Inverse serialization order for pooled voxels.                              |

Because preprocessing resolves every pooling shape ahead of time, the exported
graph contains no data-dependent pooling shape discovery. Pooled feature
reduction is implemented with native ONNX `Gather` and the
`autoware::SegmentCSR` plugin.

### Attention window fill at export

Serialized attention runs on fixed-size windows of `K = patch_size` tokens, so a
sample of `n` voxels needs its last window filled unless `n` is a multiple of `K`:

- `n % K == 0` - the windows are exact, nothing to fill.
- otherwise, `n > K` - the last window borrows tokens from the preceding one to
  reach `K`, which is what training does.
- otherwise, `n < K` - there is nothing to borrow from, so the sample's own
  tokens are cycled round-robin to equalize their weight in the softmax as far as
  possible.

Dynamic window sizes and masking are both awkward to express in TensorRT without
a performance penalty, hence this fill.
Preprocessing computes the fill into `patch_order` with `build_patch_order`
(`encoders/ptv3.py`), which the deployed runtime reimplements.

### Split-export module contract

The split export produces one graph per `deploy.onnx.modules` entry, declared
by the model's `deployment_graphs()`:

- `ptv3_encoder` - the encoder; outputs per-stage features `point_feat_0` …
  `point_feat_{S-1}` (finest to deepest, `S` encoder stages). It consumes the
  per-stage pooling metadata **except** `serialized_pooling_i_cluster`, which
  only drives head-side unpooling and enters the head graphs as
  `pooling_cluster_i` instead.
- `ptv3_seg3d_head` - consumes all per-stage features plus the per-pooling
  `pooling_cluster_i` tensors (the `serialized_pooling_i_cluster` metadata)
  and outputs `pred_labels`/`pred_probs`. For every decoder stage `i` with
  attention blocks (`dec_depths[i] > 0`) the graph additionally consumes that
  stage's serialization metadata, under the same names as the encoder
  inputs: `serialized_pooling_{i-1}_patch_order`,
  `serialized_pooling_{i-1}_serialized_inverse` and
  `serialized_pooling_{i-1}_grid_coord` (stage 0 instead takes the base
  `patch_order`, `serialized_inverse` and `grid_coord`). The rule is implemented once in
  `seg3d_head_export_input_names` and must be mirrored by deployment consumers
  from the artifact's `dec_depths`.
- `ptv3_det3d_head` - consumes `point_feat_{S-2}`, `point_feat_{S-1}`,
  `pooling_cluster_{S-2}`, and `point_grid_coord_{S-2}` and outputs the raw
  detection head tensors under the names `TransFusionHead.export_output_names`
  declares: `dense_heatmap`, `query_heatmap_score`, `query_labels`, `heatmap`,
  `center`, `height`, `dim`, `rot`, and `vel` when the head regresses velocity.

## Implementation

| Path                                                                    | Description                                        |
| ----------------------------------------------------------------------- | -------------------------------------------------- |
| `autoware_ml/models/segmentation3d/ptv3.py`                             | PTv3 Lightning model wrapper                       |
| `autoware_ml/models/segmentation3d/heads/ptv3.py`                       | PTv3 segmentation decoder head                     |
| `autoware_ml/models/detection3d/ptv3.py`                                | PTv3 BEV neck and detection model wrapper          |
| `autoware_ml/models/detection3d/heads/transfusions/transfusion_head.py` | TransFusion detection head                         |
| `autoware_ml/models/segmentation3d/encoders/ptv3.py`                    | Reusable PTv3 encoder components                   |
| `autoware_ml/models/segmentation3d/encoders/voxel.py`                   | Voxel feature encoders of single frames and sweeps |
| `autoware_ml/utils/point_cloud/`                                        | Shared point-cloud utilities and serialization     |
| `autoware_ml/ops/segment/segment_csr.py`                                | Segment reduction export operator                  |
| `autoware_ml/losses/segmentation3d/`                                    | Segmentation losses used by PTv3                   |
| `autoware_ml/datamodule/t4dataset/dataset.py`                           | T4Dataset records as a dataset                     |
| `autoware_ml/datamodule/nuscenes/dataset.py`                            | nuScenes dataset                                   |
| `autoware_ml/datamodule/t4dataset/segmentation3d.py`                    | Semantic masks of a T4Dataset record               |
| `autoware_ml/datamodule/common/detection3d.py`                          | 3D boxes of a record                               |
| `autoware_ml/transforms/point_cloud/`                                   | Shared point-cloud transforms used by PTv3         |
| `autoware_ml/configs/tasks/segmentation3d/ptv3/`                        | Segmentation experiment configurations             |
| `autoware_ml/configs/tasks/detection3d/ptv3/`                           | Detection experiment configurations                |

## Acknowledgment

The Autoware-ML PointTransformerV3 implementation was ported from the official PointTransformerV3
project by Pointcept.

<!-- cspell:ignore Xiaoyang -->
- Repository: <https://github.com/Pointcept/PointTransformerV3>
- License: MIT
- Paper: Wu, Xiaoyang, et al. "Point Transformer V3: Simpler, Faster, Stronger." CVPR, 2024.
