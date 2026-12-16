---
icon: lucide/route
---

# SparseDrive

SparseDrive (experimental) extends [Sparse4D](sparse4d.md) with the SparseDrive heads. `SparseDriveModel` runs the Sparse4D model and attaches:

- Agent motion: `MotionHead` predicts the trajectories of the tracked agents from the detection queries and their history. It is attached with `model.motion_head`, without it the model is the Sparse4D model.

## Summary

| Property     | Value                                                  |
| ------------ | ------------------------------------------------------ |
| Task         | The Sparse4D tasks and agent motion                    |
| Modality     | LiDAR                                                  |
| Input        | Stream of single point clouds of x, y, z and intensity |
| Output       | The Sparse4D outputs and agent trajectories            |
| Architecture | Sparse4D model and SparseDrive motion head             |
| Datasets     | T4Dataset                                              |

## Available Configurations

| Config Name                               | Task   | Dataset   | Head   | Purpose                                |
| ----------------------------------------- | ------ | --------- | ------ | -------------------------------------- |
| `multi/sparsedrive/t4dataset/base_motion` | motion | T4Dataset | motion | Agent motion add-on of a Sparse4D base |

An add-on composes after a [Sparse4D base](sparse4d.md#available-configurations) and switches the model to `SparseDriveModel`. `base_motion` attaches the agent motion head, with the `motion` dataset task, the futures of the annotated agents.

The model aligns every agent track of the `motion` dataset task, described in [Dataset Schema](../databases/schemas.md#motion-struct-fields), with its box slot by instance id.

## Training

The motion head starts from k-means anchors of the training futures, which the `AnchorFilling` callback builds as it builds the Sparse4D anchors. It computes in `compute_dtype` as the detection head does.

## Deployment

The graphs are those of [Sparse4D](sparse4d.md#deployment) and:

- `motion_head` - the SparseDrive motion graph, declared when a motion head is attached. The detection graph then also returns `instance_feature`, the last layer features of its queries. The motion graph consumes `instance_feature`, `prediction` and `classification` of the detection graph, its own history of the last frame (`queue_feature`, `queue_anchor`, `queue_map`, `queue_age`), `carried_index`, the `temp_query_index_out` the detection graph returned for the last frame, and the `temp_valid` gate and `prev2current` transform the detection graph takes. It returns `agent_mode_logits` and `agent_trajectories`, the mode scores and the trajectories of every query, offsets from its box center in the current frame, and the history of the next frame (`queue_*_out`). The runtime resets the history together with the detection memory. Its layers compute in `compute_dtype` as the detection graph does, and every float input and output, the features and the history included, is fp32.

## Implementation

| Path                                               | Description                                |
| -------------------------------------------------- | ------------------------------------------ |
| `autoware_ml/models/sparsedrive/model.py`          | SparseDrive Lightning model wrapper        |
| `autoware_ml/models/sparsedrive/motion_head.py`    | Agent motion head on the detection queries |
| `autoware_ml/models/sparsedrive/instance_queue.py` | History of the motion head queries         |
| `autoware_ml/datamodule/common/motion.py`          | Agent tracks of a record                   |
| `autoware_ml/metrics/motion/`                      | Agent motion metrics                       |
| `autoware_ml/configs/tasks/multi/sparsedrive/`     | SparseDrive add-on configurations          |

## Acknowledgment

The motion head was ported from the official SparseDrive project.

<!-- cspell:ignore Wenchao -->
- Repository: <https://github.com/swc-17/SparseDrive>
- License: MIT
- Paper: Sun, Wenchao, et al. "SparseDrive: End-to-End Autonomous Driving via Sparse Scene Representation." ICRA, 2025.
