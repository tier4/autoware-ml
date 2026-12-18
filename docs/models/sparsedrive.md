---
icon: lucide/route
---

# SparseDrive

SparseDrive (experimental) extends [Sparse4D](sparse4d.md) with the SparseDrive heads. `SparseDriveModel` runs the Sparse4D model and attaches:

- Agent motion: `MotionHead` predicts the trajectories of the tracked agents from the detection queries and their history. It is attached with `model.motion_head`.
- Online map: `OnlineMapHead` predicts lane markings, road borders and crosswalks from the lidar as polylines, decoding its own temporal queries over the fused stages of the detection head. It is attached with `model.online_map_head`. The motion queries attend to its most confident queries.

Without either head the model is the Sparse4D model.

## Summary

| Property     | Value                                                      |
| ------------ | ---------------------------------------------------------- |
| Task         | The Sparse4D tasks, agent motion and online map            |
| Modality     | LiDAR                                                      |
| Input        | Stream of single point clouds of x, y, z and intensity     |
| Output       | The Sparse4D outputs, agent trajectories and map polylines |
| Architecture | Sparse4D model, SparseDrive motion and online map heads    |
| Datasets     | T4Dataset                                                  |

## Available Configurations

| Config Name                                   | Task                | Dataset   | Head                | Purpose                                |
| --------------------------------------------- | ------------------- | --------- | ------------------- | -------------------------------------- |
| `multi/sparsedrive/t4dataset/base_online_map` | online map          | T4Dataset | online map          | Online map add-on of a Sparse4D base   |
| `multi/sparsedrive/t4dataset/base_motion`     | motion + online map | T4Dataset | motion + online map | Agent motion add-on of a Sparse4D base |

An add-on composes after a [Sparse4D base](sparse4d.md#available-configurations) and switches the model to `SparseDriveModel`. `base_online_map` attaches the online map head, with the `online_map` dataset task, the lanelet2 map elements around every record, each marking once even where the map draws it twice. The top level `online_map_missing_maps` sets what a scene without a map does: `supervised` raises, `unsupervised` trains its frames on every task but the online map and leaves them out of the map metrics. The map gives the training targets only, the model predicts the map from the lidar and needs no map at runtime. `model.online_map_supervised: false` runs the map head without the map loss and metrics, for a dataset without the `online_map` task, together with `online_map_metric_suites: []`.

`base_motion` composes after `base_online_map` and attaches the agent motion head, with the `motion` dataset task, the futures of the annotated agents. Its queries attend to the `num_map_keys` most confident map queries after the agents.

The model aligns every agent track of the `motion` dataset task, described in [Dataset Schema](../databases/schemas.md#motion-struct-fields), with its box slot by instance id.

As in SparseDrive, an experiment trains detection, segmentation and the online map first, then composes `base_motion` on top, loads those weights and trains all heads together.

## Training

The motion head starts from k-means anchors of the training futures and the online map head from anchors of the training map elements, which the `AnchorFilling` callback builds as it builds the Sparse4D anchors. Both heads compute in `compute_dtype` as the detection head does, with the map warps in fp32.

## Deployment

The graphs are those of [Sparse4D](sparse4d.md#deployment) and:

- `motion_head` - the SparseDrive motion graph, declared when a motion head is attached. The detection graph then also returns `instance_feature`, the last layer features of its queries. The motion graph consumes `instance_feature`, `prediction` and `classification` of the detection graph, its own history of the last frame (`queue_feature`, `queue_anchor`, `queue_map`, `queue_age`), `carried_index`, the `temp_query_index_out` the detection graph returned for the last frame, and the `temp_valid` gate and `prev2current` transform the detection graph takes. It returns `agent_mode_logits` and `agent_trajectories`, the mode scores and the trajectories of every query, offsets from its box center in the current frame, and the history of the next frame (`queue_*_out`). The runtime resets the history together with the detection memory. With a positive `num_map_keys` it also consumes `map_instance_feature`, `map_anchor_embed` and `map_score` of the map graph. Its layers compute in `compute_dtype` as the detection graph does, and every float input and output, the features and the history included, is fp32.
- `online_map_head` - the online map graph, declared when a map head is attached. It consumes the stage inputs of the detection graph and the memory of its own queries (`map_temp_instance_feature`, `map_temp_anchor`, `map_temp_confidence`) with the `temp_valid`, `time_interval` and `prev2current` inputs of the detection graph. It returns `map_classification` and `map_prediction`, the class logits and the polylines of every query, x and y of every point in the lidar frame, then the map context when the motion graph reads it (`map_instance_feature`, `map_anchor_embed`, `map_score`) and its memory of the next frame (`map_temp_*_out`). The runtime resets the map memory together with the detection memory. It computes in `compute_dtype` as the detection graph does, with its polylines and keypoints in fp32.

## Implementation

| Path                                                | Description                                    |
| --------------------------------------------------- | ---------------------------------------------- |
| `autoware_ml/models/sparsedrive/model.py`           | SparseDrive Lightning model wrapper            |
| `autoware_ml/models/sparsedrive/motion_head.py`     | Agent motion head on the detection queries     |
| `autoware_ml/models/sparsedrive/instance_queue.py`  | History of the motion head queries             |
| `autoware_ml/models/sparsedrive/online_map_head.py` | Online map head predicting polylines           |
| `autoware_ml/datamodule/common/online_map.py`       | Map elements of a record from its lanelet2 map |
| `autoware_ml/datamodule/common/motion.py`           | Agent tracks of a record                       |
| `autoware_ml/metrics/motion/`                       | Agent motion metrics                           |
| `autoware_ml/metrics/online_map/`                   | Online map metrics                             |
| `autoware_ml/configs/tasks/multi/sparsedrive/`      | SparseDrive add-on configurations              |

## Acknowledgment

The motion head and the online map blocks were ported from the official SparseDrive project.

<!-- cspell:ignore Wenchao -->
- Repository: <https://github.com/swc-17/SparseDrive>
- License: MIT
- Paper: Sun, Wenchao, et al. "SparseDrive: End-to-End Autonomous Driving via Sparse Scene Representation." ICRA, 2025.
