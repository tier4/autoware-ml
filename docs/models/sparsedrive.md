---
icon: lucide/route
---

# SparseDrive

SparseDrive (experimental) is a temporal lidar model built on sparse instances. `SparseDriveModel` runs the [PointTransformerV3](ptv3.md) encoder once per frame and feeds its stages to the heads:

- Detection and tracking: `PTv3Det3DFeaturePyramid` fuses the deepest encoder stage top-down into finer ones and feeds a `Sparse4DHead`. Its queries sample the sparse voxels and one dense BEV level at keypoints around their anchors, predict velocity, and carry the most confident instances from one frame of a scenario to the next.
- Segmentation: the PTv3 decoder head `PTv3Seg3DDecoderHead` labels every point.
- Agent motion: the SparseDrive `MotionHead` predicts the trajectories of the tracked agents from the detection queries and their history. It is attached with `model.motion_head`, without it the model detects, tracks and segments only.
- Online map: the SparseDrive `OnlineMapHead` predicts lane markings, road borders and crosswalks from the lidar as polylines, decoding its own temporal queries over the fused stages of the detection head. The motion queries attend to its most confident queries.

The model streams the frames of every scenario in order, so it trains and runs on scenes at a steady frame rate, such as 10 Hz scenes, see `StreamingDataModule`.

## Summary

| Property     | Value                                                                                                        |
| ------------ | ------------------------------------------------------------------------------------------------------------ |
| Task         | 3D object detection and tracking, 3D semantic segmentation, agent motion, online map                         |
| Modality     | LiDAR                                                                                                        |
| Input        | Stream of single point clouds of x, y, z and intensity                                                       |
| Output       | Tracked 3D boxes/scores/classes, point-wise semantic labels, agent trajectories, map polylines               |
| Architecture | PTv3 encoder, Sparse4D detection head and PTv3 segmentation decoder, SparseDrive motion and online map heads |
| Datasets     | T4Dataset                                                                                                    |

## Available Configurations

| Config Name                                      | Task                                        | Dataset   | Head                    | Range | Purpose                                               |
| ------------------------------------------------ | ------------------------------------------- | --------- | ----------------------- | ----- | ----------------------------------------------------- |
| `multi/sparsedrive/t4dataset/base_voxel012_122m` | segmentation3d + detection3d + map          | T4Dataset | Sparse4D + map          | 122 m | Joint segmentation, temporal detection and online map |
| `multi/sparsedrive/t4dataset/base_motion`        | segmentation3d + detection3d + map + motion | T4Dataset | Sparse4D + map + motion | 122 m | Agent motion add-on of a SparseDrive experiment       |

The table lists bases. A base declares the classes the model trains and require the taxonomy that folds the labels of the database onto them, so an experiment that binds one lives in an external config root, see [Configuration](../user-guide/configuration.md#external-configs-and-scenario-lists).

The settings of the bases:

- `model.bbox_head.lidar_sampling` selects `sparse`, `bev` or `sparse_bev`. The bases use `sparse_bev`: the head samples the sparse voxels and one coarse encoder stage projected onto a BEV map. `model.bbox_head.bev` sets the projected stages.
- `track_birth_score` is one value used in training and at inference. In training, only a query scoring at least this score keeps its matched instance in its temporal slot, so the next frame matches that slot to the same object. At inference a query starts a track from this score.
- `min_observed_points` is the number of points a box needs in one frame for the head to supervise its object and for the temporal metric suites to count it from then on.
- The head, its export metadata, which the runtime reads, and every metric suite that scores the tracks take the top level `track_birth_score` and `min_observed_points`, so an experiment sets them there and a deployment keeps the values it was trained with.
- The model summary lists the modules without FLOPs, since a summary forward pass would feed the instance bank one frame outside its stream.

The base trains the online map head with the `online_map` dataset task, the lanelet2 map elements around every record, each marking once even where the map draws it twice. The top level `online_map_missing_maps` sets what a scene without a map does: `supervised` raises, `unsupervised` trains its frames on every task but the online map and leaves them out of the map metrics. The map gives the training targets only, the model predicts the map from the lidar and needs no map at runtime. `model.online_map_supervised: false` runs the map head without the map loss and metrics, for batches without map elements.

The `base_motion` add-on composes after the base and attaches the agent motion head, with the `motion` dataset task, the futures of the annotated agents. Its queries attend to the `num_map_keys` most confident map queries after the agents.

The model aligns every agent track of the `motion` dataset task, described in [Dataset Schema](../databases/schemas.md#motion-struct-fields), with its box slot by instance id.

As in SparseDrive, an experiment trains detection, segmentation and the online map first, then composes `base_motion` on top, loads those weights and trains all heads together.

## Training

The Sparse4D head starts from k-means anchors of the training boxes, the motion head from anchors of the training futures and the online map head from anchors of the training map elements. The `anchor_recipe` of every head sets how they are derived, and [Adding Models](../contributing/adding-models.md#key-points) describes how training builds them into the anchor cache and how weights carry them.

Training runs in bf16 mixed precision. Positions, keypoints, map warps, matching costs and losses stay in fp32, so far objects keep their metric resolution.

## Deployment

The `lidar_encoder` and `seg3d_head` graphs are the PTv3 encoder and segmentation head graphs under the SparseDrive names, see [PointTransformerV3](ptv3.md#split-export-module-contract). The other graphs are:

- `det3d_head` - the temporal Sparse4D graph.
  - Inputs: the stage features from the finest pyramid stage to the deepest one with the pooling clusters and voxel coordinates in between, and the instance memory of the last frame (`temp_instance_feature`, `temp_anchor`, `temp_confidence`) with the continuity gate `temp_valid`, the frame gap `time_interval` and the transform `prev2current` from the last frame into the current one. The runtime opens the gate only for a frame gap within the `min_time_interval` and `max_time_interval` of the artifact metadata and passes `default_time_interval` otherwise.
  - Outputs: the last decoder layer of every query (`classification`, `prediction`, `quality`), the memory of the next frame (`temp_*_out`) and `temp_query_index_out`, the query every memory slot was selected from, which lets the runtime carry the track of a query into its slot.
  - Runtime decoding: every query becomes one box of its best class, scored by the class probability times the centerness, and the top `num_output` boxes are kept, nothing is suppressed, as `Sparse4DHead.decode_outputs` does for the metrics.
  - Sampling nodes: every decoder layer samples the stages with one `autoware::SparseDeformableAggregation` node, which reads the keypoints, the sampling weights and the padded features and dense int32 voxel lookups of every stage, and is served by the TensorRT plugin of the same name. With `lidar_sampling: sparse_bev` or `bev` the graph also projects the stages of `model.bbox_head.bev` onto dense BEV maps and reads them with one ONNX `GridSample` per level and decoder layer, and with `bev` it holds no plugin node.
  - Precision: with `model.bbox_head.use_bf16_attention`, on in every shipped config, the attention cores of the graph run in bf16 as in the PTv3 detection head, so the graph is exported in fp16 and its engine needs an SM80 or newer GPU. The anchors and keypoints stay fp32 in that graph, so `prediction` and `temp_anchor_out` keep their metric resolution, and the aggregation node reads fp32 keypoints and weights and fp16 features.
- `motion_head` - the SparseDrive motion graph, declared when a motion head is attached. The detection graph then also returns `instance_feature`, the last layer features of its queries. The motion graph consumes `instance_feature`, `prediction` and `classification` of the detection graph, its own history of the last frame (`queue_feature`, `queue_anchor`, `queue_map`, `queue_count`, `queue_age`), `carried_index`, the `temp_query_index_out` the detection graph returned for the last frame, and the `temp_valid` gate and `prev2current` transform the detection graph takes. It returns `agent_mode_logits` and `agent_trajectories`, the mode scores and the trajectories of every query, offsets from its box center in the current frame, and the history of the next frame (`queue_*_out`). The runtime resets the history together with the detection memory. With a positive `num_map_keys` it also consumes `map_instance_feature`, `map_anchor_embed` and `map_score` of the map graph. With `model.motion_head.use_bf16_attention` it runs its attention cores in bf16 too and is exported in fp16, with `prediction`, `queue_anchor` and `prev2current` kept fp32.
- `online_map_head` - the online map graph, declared when a map head is attached. It consumes the stage inputs of the detection graph and the memory of its own queries (`map_temp_instance_feature`, `map_temp_anchor`, `map_temp_confidence`) with the `temp_valid`, `time_interval` and `prev2current` inputs of the detection graph. It returns `map_classification` and `map_prediction`, the class logits and the polylines of every query, x and y of every point in the lidar frame, then the map context when the motion graph reads it (`map_instance_feature`, `map_anchor_embed`, `map_score`) and its memory of the next frame (`map_temp_*_out`). The runtime resets the map memory together with the detection memory. With `model.online_map_head.use_bf16_attention` it runs its attention cores in bf16 too and is exported in fp16, with its polylines and keypoints kept fp32.

## Implementation

| Path                                                | Description                                                 |
| --------------------------------------------------- | ----------------------------------------------------------- |
| `autoware_ml/models/sparsedrive/model.py`           | SparseDrive Lightning model wrapper                         |
| `autoware_ml/models/sparsedrive/lidar_stages.py`    | Fused PTv3 stages and BEV maps the detection head samples   |
| `autoware_ml/models/sparsedrive/sparse4d_head.py`   | Sparse4D temporal query detection head                      |
| `autoware_ml/models/sparsedrive/motion_head.py`     | Agent motion head on the detection queries                  |
| `autoware_ml/models/sparsedrive/instance_queue.py`  | History of the motion head queries                          |
| `autoware_ml/models/sparsedrive/online_map_head.py` | Online map head predicting polylines                        |
| `autoware_ml/datamodule/common/online_map.py`       | Map elements of a record from its lanelet2 map              |
| `autoware_ml/datamodule/anchors/`                   | Anchor recipes of the Sparse4D, motion and online map heads |
| `autoware_ml/ops/deformable_aggregation/`           | Sparse4D keypoint sampling export operators                 |
| `autoware_ml/datamodule/streaming_data_module.py`   | Datamodule streaming the frames of every scenario           |
| `autoware_ml/datamodule/common/motion.py`           | Agent tracks of a record                                    |
| `autoware_ml/metrics/motion/`                       | Agent motion metrics                                        |
| `autoware_ml/metrics/online_map/`                   | Online map metrics                                          |
| `autoware_ml/configs/tasks/multi/sparsedrive/`      | SparseDrive experiment configurations                       |

## Acknowledgment

The Sparse4D head was ported from the official Sparse4D project by Horizon Robotics.

<!-- cspell:ignore Xuewu -->
- Repository: <https://github.com/HorizonRobotics/Sparse4D>
- License: MIT
- Paper: Lin, Xuewu, et al. "Sparse4D v3: Advancing End-to-End 3D Detection and Tracking." arXiv, 2023.

The motion head and the online map blocks were ported from the official SparseDrive project.

<!-- cspell:ignore Wenchao -->
- Repository: <https://github.com/swc-17/SparseDrive>
- License: MIT
- Paper: Sun, Wenchao, et al. "SparseDrive: End-to-End Autonomous Driving via Sparse Scene Representation." ICRA, 2025.
