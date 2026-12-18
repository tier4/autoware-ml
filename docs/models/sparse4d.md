---
icon: lucide/route
---

# Sparse4D

Sparse4D (experimental) is a temporal lidar model built on sparse instances. `Sparse4DModel` runs the [PointTransformerV3](ptv3.md) encoder once per frame and feeds its stages to the heads:

- Detection and tracking: `PTv3Det3DFeaturePyramid` fuses the deepest encoder stage top-down into finer ones and feeds a `Sparse4DHead`. Its queries sample the sparse voxels at keypoints around their anchors (`lidar_sampling: sparse`), or dense BEV maps of the stages next to them (`sparse_bev`) or instead of them (`bev`), predict velocity, and carry the most confident instances from one frame of a scenario to the next.
- Segmentation: the PTv3 decoder head `PTv3Seg3DDecoderHead` labels every point.

The model streams the frames of every scenario in order, so it trains and runs on scenes at a steady frame rate, such as 10 Hz scenes, see `StreamingDataModule`.

[SparseDrive](sparsedrive.md) builds its heads on this model.

## Summary

| Property     | Value                                                               |
| ------------ | ------------------------------------------------------------------- |
| Task         | 3D object detection and tracking, 3D semantic segmentation          |
| Modality     | LiDAR                                                               |
| Input        | Stream of single point clouds of x, y, z and intensity              |
| Output       | Tracked 3D boxes/scores/classes and point-wise semantic labels      |
| Architecture | PTv3 encoder, Sparse4D detection head and PTv3 segmentation decoder |
| Datasets     | T4Dataset                                                           |

## Available Configurations

| Config Name                                   | Task                         | Dataset   | Head     | Range | Purpose                                 |
| --------------------------------------------- | ---------------------------- | --------- | -------- | ----- | --------------------------------------- |
| `multi/sparse4d/t4dataset/base_voxel012_122m` | segmentation3d + detection3d | T4Dataset | Sparse4D | 122 m | Joint segmentation + temporal detection |

The table lists bases. A base declares the classes the model trains and requires the taxonomy that folds the labels of the database onto them, so an experiment that binds one lives in an external config root, see [Configuration](../user-guide/configuration.md#external-configs-and-scenario-lists).

The settings of the bases:

- `model.bbox_head.lidar_sampling` selects `sparse`, `bev` or `sparse_bev`. The bases use `sparse_bev`: the head samples the sparse voxels and one coarse encoder stage projected onto a BEV map. `model.bbox_head.bev` sets the projected stages.
- `track_birth_score` is one value used in training and at inference. In training, only a query scoring at least this score keeps its matched instance in its temporal slot, so the next frame matches that slot to the same object. At inference a query starts a track from this score.
- `min_observed_points` is the number of points a box needs in one frame for the head to supervise its object and for the temporal metric suites to count it from then on.
- The head, its export metadata, which the runtime reads, and every metric suite that scores the tracks take the top level `track_birth_score` and `min_observed_points`, so an experiment sets them there and a deployment keeps the values it was trained with.
- The model summary lists the modules without FLOPs, since a summary forward pass would feed the instance bank one frame outside its stream.

## Training

The Sparse4D head starts from k-means anchors of the training boxes. The `AnchorFilling` callback of the task config names the builder of every anchor module, and [Adding Models](../contributing/adding-models.md#key-points) describes how training builds them into the anchor cache and how weights carry them.

The encoder and the segmentation head train in bf16 mixed precision. From the stage fusion on, autocast is off and the heads compute in the root `compute_dtype`, `bfloat16` in every shipped config, in training and export alike. Positions, keypoints, sampling weights, matching costs, losses and every head output stay in fp32, so far objects keep their metric resolution.

## Deployment

The `lidar_encoder` and `seg3d_head` graphs are the PTv3 encoder and segmentation head graphs under the Sparse4D names, see [PointTransformerV3](ptv3.md#split-export-module-contract). The other graphs are:

- `det3d_head` - the temporal Sparse4D graph.
  - Inputs: the stage features from the finest pyramid stage to the deepest one with the pooling clusters and voxel coordinates in between, and the instance memory of the last frame (`temp_instance_feature`, `temp_anchor`, `temp_confidence`) with the continuity gate `temp_valid`, the frame gap `time_interval` and the transform `prev2current` from the last frame into the current one. The runtime opens the gate only for a frame gap within the `min_time_interval` and `max_time_interval` of the artifact metadata and passes `default_time_interval` otherwise.
  - Outputs: the last decoder layer of every query (`classification`, `prediction`, `quality`), the memory of the next frame (`temp_*_out`) and `temp_query_index_out`, the query every memory slot was selected from, which lets the runtime carry the track of a query into its slot.
  - Runtime decoding: every query becomes one box of its best class, scored by the class probability times the centerness, and the top `num_output` boxes are kept, nothing is suppressed, as `Sparse4DHead.decode_outputs` does for the metrics.
  - Sampling nodes: every decoder layer samples the stages with one `autoware::SparseDeformableAggregation` node, which reads the keypoints, the sampling weights and the padded features and dense int32 voxel lookups of every stage, and is served by the TensorRT plugin of the same name. With `lidar_sampling: sparse_bev` or `bev` the graph also projects the stages of `model.bbox_head.bev` onto dense BEV maps and every decoder layer reads every BEV level with four ONNX row gathers, the bilinear taps, and with `bev` it holds no plugin node.
  - Precision: the graph keeps the dtypes of training, the layers in `compute_dtype` and the anchors, keypoints and outputs in fp32, and is exported at the default fp32 precision. Its engine must be built strongly typed (`trt_precision: strongly-typed` in Autoware), and a bf16 graph needs an SM80 or newer GPU. The aggregation node reads fp32 keypoints, weights and features and int32 lookups, as its plugin has no bf16 input.

## Implementation

| Path                                              | Description                                               |
| ------------------------------------------------- | --------------------------------------------------------- |
| `autoware_ml/models/sparse4d/model.py`            | Sparse4D Lightning model wrapper                          |
| `autoware_ml/models/sparse4d/lidar_stages.py`     | Fused PTv3 stages and BEV maps the detection head samples |
| `autoware_ml/models/sparse4d/sparse4d_head.py`    | Sparse4D temporal query detection head                    |
| `autoware_ml/anchors/`                            | Builders of the anchors derived from the data             |
| `autoware_ml/ops/deformable_aggregation/`         | Sparse4D keypoint sampling export operators               |
| `autoware_ml/datamodule/streaming_data_module.py` | Datamodule streaming the frames of every scenario         |
| `autoware_ml/configs/tasks/multi/sparse4d/`       | Sparse4D experiment configurations                        |

## Acknowledgment

The Sparse4D head was ported from the official Sparse4D project by Horizon Robotics.

<!-- cspell:ignore Xuewu -->
- Repository: <https://github.com/HorizonRobotics/Sparse4D>
- License: MIT
- Paper: Lin, Xuewu, et al. "Sparse4D v3: Advancing End-to-End 3D Detection and Tracking." arXiv, 2023.
