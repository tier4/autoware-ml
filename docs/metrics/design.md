---
icon: lucide/gauge
---

# Metrics Design

A metric accumulates data over an epoch and produces a scalar report at the end. Metrics are
attached to a model from config and run during validation and test. Losses are handled by the
model itself, not by metrics.

The design separates two roles:

- A **suite** (`MetricSuite`, a `torchmetrics.Metric`) is a task state engine. It owns the
  accumulated state, its cross-GPU reduction, and the dispatch across the range and filter axes.
  It does not decide which metrics run.
- A **metric** (`Metric`) is a small, self-contained, injectable object. It computes its own
  numbers from the state the suite builds, and declares which stages it runs in and which filter
  it reads.

Which metrics run, in which stages, and over which slices is pure configuration. The suite is
just the engine that feeds them.

This page covers what every task shares. The metrics of each task have a page of their own:

| Task         | Page                               | Suites                                                                            |
| ------------ | ---------------------------------- | --------------------------------------------------------------------------------- |
| Detection    | [Detection](detection_3d.md)       | `Detection3DMetricSuite`                                                          |
| Segmentation | [Segmentation](segmentation_3d.md) | `Segmentation3DConfusionMatrixMetricSuite`, `Segmentation3DPointCloudMetricSuite` |
| Tracking     | [Tracking](tracking_3d.md)         | `TrackingMetricSuite`                                                             |
| Prediction   | [Prediction](prediction.md)        | none yet                                                                          |

## What runs in each split

| Split   | Losses  | Metrics                                |
| ------- | ------- | -------------------------------------- |
| train   | logged  | not run                                |
| val     | logged  | run, metrics whose stages include val  |
| test    | logged  | run, metrics whose stages include test |
| predict | not run | not run                                |

Each metric declares its `stages`. The convention is that cheap headline metrics run in both val
and test, while the heavier reporting runs only in test, so validation epochs stay fast. A suite
is cloned only for the stages where at least one of its components reports, so a heavy test-only
suite does not exist at validation time at all.

The frames between the key frames of a stream (a dataset with `non_key_frames: true`) carry no
annotations: the model runs on them and every metric skips them, like the padding slots. Their eval
frames carry `key_frame: false`, and `scored` combines both flags.

## Lifecycle

A suite runs the standard `torchmetrics` contract across an epoch.

- `update(eval_output)` runs once per batch on each GPU. It folds the batch into the suite's state
  and never talks to other GPUs. Everything that needs per-frame context that is not a tensor,
  such as the ego pose or the scene's lanelet map, happens here.
- sync runs once at epoch end, inside `compute`. torchmetrics combines every GPU's state using
  the reduction declared for each state. This is the only cross-GPU step.
- `compute()` runs after sync. Components are grouped by their filter, the suite builds one state
  per filter and range window, and every stage-applicable metric evaluates the state its filter
  selects.

`result(stage)` sets the reporting stage and calls `compute`. The mixin clones a suite per stage
it reports at and resets it at epoch start, so each instance reports for exactly one stage. A
suite declares what it needs from the eval output through `requirements()`, a `MetricRequirements`
model that folds in what its active components and their filters read, and the first batch fails
loud when a part is missing.

```mermaid
sequenceDiagram
    participant L as Lightning
    participant M as Model
    participant S as Suite
    participant Me as Metric
    loop each val batch
        L->>M: on_validation_batch_end(outputs, batch)
        M->>M: decode_outputs(batch, outputs)
        M->>M: build_eval_output(batch, predictions)
        M->>S: update(eval_output)
    end
    L->>M: on_validation_epoch_end()
    M->>S: result(stage)
    S->>S: compute() syncs state across GPUs
    S->>S: state_for(range, filter) builds the state
    S->>Me: evaluate(state, stage) for each metric in this stage
    Me-->>S: MetricReport with bare names
    S-->>M: MetricReport placed in filter slices and range windows
    M->>L: log under val/prefix/key
```

## Built-in suites

Each piece of state is registered with `add_state(name, default, dist_reduce_fx)`, the reduce
function torchmetrics uses to combine that state across GPUs.

| Suite                                      | `prefix`   | Reads                                   | State (`dist_reduce_fx`)                                  |
| ------------------------------------------ | ---------- | --------------------------------------- | --------------------------------------------------------- |
| `Detection3DMetricSuite`                   | `det3d`    | `EvalOutput.detection3d` frames         | per-frame box tensors as list states (`None`)             |
| `Segmentation3DConfusionMatrixMetricSuite` | `seg3d`    | `EvalOutput.segmentation3d` frames      | one confusion tensor over (filter, range) buckets (`sum`) |
| `Segmentation3DPointCloudMetricSuite`      | `seg3d_pt` | `EvalOutput.segmentation3d` with scores | per-bucket statistics of its metrics, held on one process |
| `TrackingMetricSuite`                      | `track`    | `EvalOutput.detection3d` with track ids | per-frame box and track id tensors (`None`)               |

- **Confusion counts `sum`.** A confusion matrix is a bounded sufficient statistic, so adding the
  per-rank tensors is exact.
- **Frames gather with no reduction.** Detection matching is score ordered inside each frame, so
  those states stay per-frame list elements.
- **Point metrics add frames up.** A point-level metric gets every frame of its buckets at
  `update` and adds it to its statistics, which are all the suite keeps of the frame. The
  statistics are not synced across ranks, so the suite runs on one rank; its `frame_workers`
  processes only compute the statistics of single frames for that rank. The raw points of
  the split are cached, as per-frame list states, only when a metric reads them at epoch end.
- **Filter keep-masks are tensors.** Evaluation filters need the ego pose and the scene's lanelet
  map, which are not tensors, so their keep-masks are computed per frame at `update`. The
  detection suite stores them as boolean states, since DDP gathers only tensors. The segmentation
  suites apply them at once.

The eval output is the typed `EvalOutput` of `autoware_ml/metrics/eval_output.py`. Its parts are
optional, so a model fills the one(s) its task produces.

| Type                       | Holds                                                                     | One per |
| -------------------------- | ------------------------------------------------------------------------- | ------- |
| `EvalOutput`               | `detection3d` and `segmentation3d`, each optional                         | batch   |
| `Detection3DEvalOutput`    | `frames: Sequence[Detection3DEvalFrame]`                                  | batch   |
| `Detection3DEvalFrame`     | the fields below                                                          | sample  |
| `Segmentation3DEvalOutput` | `frames: Sequence[Segmentation3DEvalFrame]`                               | batch   |
| `Segmentation3DEvalFrame`  | the fields below                                                          | sample  |
| `FrameMetaSample`          | `ego2global`, `scene_token`, `timestamp`, `key_frame`, `lanelet_map_path` | frame   |

`Detection3DEvalFrame`:

| Field             | Content                                                                                                                                               | Required when                                                                                |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `predictions`     | decoded boxes with their scores and labels, and the track id of every box (`instance_ids`, negative for a box the model does not track) for a tracker | always                                                                                       |
| `gt_boxes`        | ground truth boxes, 7 or more parameters each                                                                                                         | always                                                                                       |
| `gt_labels`       | class index of every ground truth box                                                                                                                 | always                                                                                       |
| `gt_num_points`   | lidar points inside every ground truth box                                                                                                            | a ground-truth point filter, an occlusion split, `min_observed_points` or the tracking suite |
| `gt_instance_ids` | object identity of every ground truth box, equal across the frames of a scene                                                                         | `min_observed_points` or the tracking suite                                                  |
| `is_padding`      | the frame only pads a streaming lane                                                                                                                  | always (defaults to `False`)                                                                 |
| `key_frame`       | the frame is a key frame of its scene, a frame between key frames carries no annotations                                                              | always                                                                                       |
| `frame_meta`      | the frame's `FrameMetaSample`                                                                                                                         | a region filter, a collision provider, `min_observed_points` or the tracking suite           |

`Segmentation3DEvalFrame`:

| Field           | Content                                                                                  | Required when                                     |
| --------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `coord`         | point coordinates                                                                        | always                                            |
| `pred`          | predicted class of every point                                                           | always                                            |
| `target`        | ground truth class of every point, ignore index included                                 | always                                            |
| `scores`        | softmax probability of every class per point, float32                                    | `Segmentation3DPointCloudMetricSuite` is attached |
| `is_padding`    | the frame only pads a streaming lane                                                     | always (defaults to `False`)                      |
| `key_frame`     | the frame is a key frame of its scene, a frame between key frames carries no annotations | always                                            |
| `frame_meta`    | the frame's `FrameMetaSample`                                                            | a region filter                                   |
| `gt_boxes`      | detection ground truth boxes                                                             | the partial-detection score                       |
| `gt_box_labels` | class index of every detection ground truth box                                          | the partial-detection score                       |

The "Required when" column is what `requirements()` encodes: each suite folds the flags of its
active components and filters into one `MetricRequirements`, and the first batch fails loud on a
missing part. A padding frame and a frame between key frames are kept so every rank holds as many
frames as the others for the gather, and the metrics leave them out.

A metric records its values under bare names such as `mAP_car` in a `MetricReport`. Every
value travels with a typed `MetricKey` that names the suite `prefix`, the taxonomy `view`, the
`filter_name`, the metric `name` and the `range_suffix`, and renders them as
`{prefix}/{view}/{filter_name}/{name}_{range_suffix}` with the empty levels left out. The suite
places each metric's keys in the filter slice and range window it evaluated, the model places each
suite's keys under its prefix, and the key is logged as `{split}/{rendered key}`, for example
`test/det3d/region_road/mAP_0m_50m`. A report rejects a duplicate key at every level and the log
payload rejects two keys that render to one name, so two metrics, two filters or two suites can
never silently overwrite each other. A value is read back by its key, `report.metric_value(MetricKey(...))`,
and `report.metric_names()` lists the keys. Two suites of the same class run side by side under
distinct configured prefixes, and the mixin rejects duplicate prefixes.

## Class structure

```mermaid
classDiagram
    class TorchMetric["torchmetrics.Metric"] {
        +add_state(name, default, dist_reduce_fx)
        +update(eval_out)
        +compute()
        +reset()
    }
    class MetricSuite {
        +prefix : str
        +components : list[Metric]
        +requirements()
        +update(eval_out)*
        +state_for(range, filter)*
        +compute()
        +result(stage)
    }
    class Metric {
        +stages : frozenset[EvalStage]
        +filter : MetricFilter
        +evaluate(state, stage)*
    }
    class TaskSuite["Detection3DMetricSuite / Segmentation3D...Suite"]
    class TaskMetric["MeanAP / IoU / ..."]
    TorchMetric <|-- MetricSuite
    MetricSuite <|-- TaskSuite
    Metric <|-- TaskMetric
    MetricSuite o-- "0..*" Metric : runs injected
```

Method marks:

| Mark | Meaning                              |
| ---- | ------------------------------------ |
| `*`  | abstract, the subclass implements it |
| none | concrete, provided by the base       |

A suite implements `update`, `state_for` and `requirements` and declares its `prefix`. A metric
implements `evaluate` and declares `stages` and an optional `filter`. The suite holds a list of
metrics it was given and runs each one against the state its filter selects. Adding a metric
means adding a `Metric` subclass and listing it in config, never editing the suite.

A point-level metric of the point cloud suite subclasses `FrameStatisticsMetric` and implements
`new_statistics`, `add_frame` and `report` instead of `evaluate`: the suite hands it each frame of
a bucket once, on empty statistics, and the metric adds the frame to them in place. It must not
depend on other frames or keep anything on itself. A point metric that implements `evaluate` alone
still works and reads every frame of its bucket at epoch end; the suite then caches the raw points
of the whole split for it, 24 bytes per point and 32 bytes with the grouped view. A metric that
reads no frame of its state, such as the frame count, sets `reads_frames` to False and causes no
cache.

The suite computes the statistics of each frame on its own and adds them to the totals of the
bucket in frame order with the metric's `merge_statistics`, which by default adds two statistics
field by field (arrays, numbers, lists, dictionaries and dataclasses of these). Two arrays must
have the same shape. Override `merge_statistics` for statistics that are not a sum over frames.
With `frame_workers: N` on the suite, `N` worker processes slice the frames and compute their
statistics while the model runs on the next batch; the report is the same for every `N`, and `0`,
the default, computes in the calling process. The metrics are pickled for the workers, so a metric
used with `frame_workers` has to pickle.

A filter implements `keep_points` and `keep_boxes`, one mask over the points and one over the
detection boxes of a frame, and reads what it needs off the frame's `FrameMetaSample`. A filter
that reads it sets `needs_frame_meta`, which makes its suite require the frame metadata, and may
override `available` to leave out the frames it cannot cover.

A filter that sets `accepts_tensors` gets the points of the segmentation suites as the tensor the
model produced, on its device, so it can mask them there instead of on a copy in host memory. The
built-in filters all set it; a filter that leaves it unset keeps getting a NumPy array.

## Data requirements

The baseline metrics need nothing beyond the model's predictions and the ground truth. Each
optional capability adds a concrete requirement, checked loud at the first batch.

| Capability                                       | Eval-output part                                      | External data              |
| ------------------------------------------------ | ----------------------------------------------------- | -------------------------- |
| detection metrics                                | `detection3d` frames                                  | none                       |
| segmentation metrics                             | `segmentation3d` frames, point metrics their `scores` | none                       |
| tracking metrics, `min_observed_points`          | `gt_instance_ids`, `gt_num_points`, `frame_meta`      | none                       |
| ground-truth point filter, occlusion split       | `gt_num_points` on the detection frames               | none                       |
| corridor filter (straight strip)                 | none                                                  | none                       |
| region filters and collision filter              | `frame_meta` (ego pose, lanelet map path) per frame   | one lanelet2 map per scene |
| collision metrics (critical FP/FN, weighted mAP) | `frame_meta` (ego pose, lanelet map path) per frame   | one lanelet2 map per scene |
| velocity error (TP errors, NDS)                  | boxes with velocity components                        | none                       |
| partial-detection score                          | `gt_boxes` on the segmentation frames                 | none                       |

The map-based features never read a map path directly. They pass the frame's `scene_token` to a
map provider, and an injected resolver turns that identifier into the scene's `lanelet2_map.osm`.
Any data source that can name a map file per scene and attach a per-frame ego pose in the map
frame can use them.

A missing part of the eval output fails loud at the first batch, naming the suite and the part. A missing
map is the one tolerated absence: the scene is excluded from the map-based slices and the
collision metrics, kept in the whole-scene and corridor metrics, and the per-filter coverage is
logged every epoch (see Coverage below). Boxes without velocity components score the worst-case
velocity error instead of failing.

## Evaluation axes

Every metric can be reported over orthogonal, purely configurational axes.

**Ranges.** Radial distance windows. Every key a metric emits is also emitted per range with a
distance suffix. Detection clips boxes per range, segmentation buckets points.

![Concentric radial distance bins around ego. Every object or point falls into the bin of its distance from ego, and every metric key is emitted once per bin in addition to the unbinned value.](figures/design/range.svg)

**Region filter.** `RegionFilter` keeps only the elements whose position, transformed to the map
frame by the frame's ego pose, falls inside a chosen set of lanelet regions. Detection tests the
whole box footprint, segmentation tests each point. Any metric combined with a region filter
becomes its on-road or on-walkway variant. The bundled configs define the road slice as the union
of the lanelet primitives road, road_shoulder, crosswalk, drivable_area, intersection_area and
crosswalk_polygon, and the walkway slice as the walkway primitive.

![Bird's-eye view of the lanelet regions: a road band (including a crosswalk stripe, where the car drives) and a separate walkway band; objects are assigned to road, walkway, or neither, and metrics run per region. A car whose center is off the road but whose footprint overhangs it is still included, because membership is any footprint overlap (no threshold), not the center.](figures/design/region.svg)

An optional margin erodes the outer border of the union of the mapped regions, so noisy points at
the edge of the mapped surface stop counting in the filtered slice.

![The border margin erodes only the outer border of the union of all mapped regions: strips along the top of the walkway and the bottom of the road are excluded, while the internal road-to-walkway border keeps its points on both sides - no dead gap between adjacent regions.](figures/design/margin.svg)

**Corridor filter.** `CorridorFilter` keeps only the elements inside a straight corridor ahead of
ego: a fixed-width forward strip in the ego frame. The strip carries no length bound of its own,
because every key is range-binned anyway, so the range axis already slices the corridor by
distance. It needs no map and no pose, so the slice covers every scene. A detection box counts
when any part of its footprint overlaps the strip.

![Bird's-eye view of the straight corridor: a fixed-width forward strip ahead of ego with no length bound. An object inside or overlapping the strip is kept, an object beside or behind it is dropped.](figures/design/strip.svg)

**Collision filter.** `CollisionFilter` keeps only the elements inside the ego collision area,
everything ego could collide with within the horizon under bounded steering, clipped to the
drivable lanelets so it follows the road on bends. It is a reporting slice like the region
filter, computed per frame from the same collision model the collision metrics use. A detection
box counts when any part of its footprint meets the area, a segmentation point when it lies
inside. Only ego is propagated here and every element is tested where it stands; the objects'
own reachable sets enter through the collision metrics, not through the filter.

![Bird's-eye view: the collision area is everything ego could collide with within the horizon at the lane speed limit under bounded steering, hard-clipped to the road; an object inside is kept, one off the road or beyond the horizon is dropped.](figures/design/collision.svg)

### How a filter is applied

A filter selects the elements a metric sees, before the metric matches or counts anything. The
whole-scene metrics are not touched: a component with a filter is one more slice next to them.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart LR
    masks["update()<br/>one keep mask per filter<br/>and frame"]
    select["Selection<br/>keep the elements<br/>of the filter"]
    window["Range window<br/>clip by distance"]
    metric["Metric<br/>matches and counts"]
    masks --> select --> window --> metric
```

- **At update** - The suite asks every filter of its components for a keep mask of the frame,
  from the frame metadata (ego pose, lanelet map). A filter is asked only at the stages one of
  its components runs in. The detection suite stores the masks with the state and applies them at
  compute, the segmentation suites apply them to the frame at once.
- **At compute** - The suite builds one state per filter and range window with `state_for()`,
  and every component evaluates the state of its filter.
- **Detection** - The mask selects the ground truth boxes, the ignored boxes and the predictions
  alike, each box by its own footprint, after the ground truth filters of the suite (class
  distance, point count, observation). The range window then clips both sides by distance, and
  the matching runs on what is left.
- **Boxes across the border** - Both sides are selected on their own. A prediction inside the
  slice whose ground truth box lies outside is a false positive there, and a ground truth box
  inside whose prediction lies outside is a miss, though the two match in the whole scene.
- **Segmentation** - The mask selects points, and a point keeps its prediction and its label
  together. The confusion suite adds the kept points of a frame to the bucket of the filter. The
  point cloud suite also masks the detection ground truth boxes, and hands the kept points and
  boxes of the frame to its point-level metrics. It stores the masks only next to cached raw
  points.
- **Frames** - A frame the filter cannot evaluate, such as one of a scene without a lanelet map,
  leaves the slice whole, see Coverage below.
- **Keys** - The name of the filter is a level of the key, as in
  `test/det3d/region_road/mAP_0m_50m`, see [Built-in suites](#built-in-suites).
- **Tracking** - `TrackingMetricSuite` refuses a component with a filter, it matches every
  stream whole.

**Class catalog.** Every dataset family keeps a class catalog per task in
`configs/metrics/<dataset>/<task>/class_catalog/`, one row per class name with its behaviour group,
the distance it is evaluated up to (`max_distance`), its collision `motion_model` and `max_speed`,
and whether the partial detection score checks it. A class table (`Detection3DClassTable`,
`Segmentation3DClassTable`) selects the rows of the classes a model trains and lays their settings
out in label order, and a trained class the catalog does not list stops the run. The suites and
the collision provider take that table as `class_table`.

**Behaviour groups.** The class table folds the trained classes onto the behaviour-equivalent
groups of the catalog: a detection suite and a segmentation confusion suite with `grouped: true`,
and the `grouped_components` of the point cloud suite.
Confusing a bus for a truck does not change how the vehicle drives, so inside a group it counts
as a hit. Grouping always replaces the class axis, never extends it: the same suite is configured
twice, once per class and once grouped under its own prefix, and both views share one
accumulation contract.

**Coverage.** A scene without a lanelet map cannot be map-filtered, so region and collision
slices exclude its frames while the whole-scene and corridor metrics keep them. The suites count
per-filter frame coverage and log it every epoch, so a slice computed over fewer scenes is never
silent.

### The collision model

The collision model is not a filter but mechanics. It extends the collision filter: the same
region construction (one shared ego agent, the same clipped area) with a time rule applied on
top. Configured on the suite as the `CollisionTTC` provider, it computes a time to collision
(TTC) per detection box once per frame at update time, from the ego pose, the class-specific
collision sets, and the scene's lanelet map. The metrics that declare `needs_ttc` read the
stored TTC at compute time. Providers that describe the same ego share the propagation of a
frame, so a suite that reports the same boxes under another prefix does not propagate them again.

The model answers one question: if ego never sees this object, what is the worst that can
follow? Every agent moves at its class maximum speed under its tightest turn, forward or in
reverse, so the collision set is a bound, not a prediction. A lead at matched speed is not exempt,
it may brake. A wheeled body is swept as a rectangle placed at every time step along the arc,
clipped to the drivable area and reduced to the part still connected to the driven path. The
rectangle sits around the pose's reference point: a detection box is centred, ego is measured at
its rear axle.

![Bird's-eye worst-case collision model: ego expands to everything its body can sweep at maximum speed under its tightest feasible left/right turn - constant-curvature arcs that keep their curvature right up to the road edge, where the drivable area hard-clips them with a sharp corner. Only the forward half is drawn, reverse travel mirrors it behind ego. A crossing pedestrian expands an isotropic disc; a stationary barrier stays put. TTC is the first time a set meets ego's region.](figures/design/reach.svg)

The time to collision (TTC) of an object is the first time step at which its collision set and
ego's overlap. An object that cannot reach ego within the horizon has an infinite TTC.

![A lead vehicle at the same speed: ego keeps advancing to the right while the lead may brake or reverse, so the collision sets grow towards each other and meet after about one second - matched speed gives no protection.](figures/design/lead.svg)

The model runs on the following constants. Values marked config are set in the bundled dataset
configs and tunable there, the rest are code defaults.

| Constant                              | Value                                                                                     |
| ------------------------------------- | ----------------------------------------------------------------------------------------- |
| horizon                               | 4 s (config)                                                                              |
| propagation time step                 | 0.1 s (config)                                                                            |
| max lateral acceleration (turn bound) | 3.0 m/s^2 (config)                                                                        |
| minimum turn radius floor             | ego: wheel base over tan max steer angle (config), objects: 3.0 m friction floor (config) |
| arc samples per reachable set         | at least 21, raised until neighbouring sweeps overlap at their far ends                   |
| ego body                              | vehicle description dimensions from the dataset config, measured from the rear axle       |
| object body                           | the object's own box length and width                                                     |
| wheeled speed on the map              | the lanelet speed limit at the agent's position                                           |
| off-map fallback speed                | 16.7 m/s (config)                                                                         |
| omnidirectional max speeds            | pedestrian 3.0, animal 4.0, bicycle 6.0 m/s                                               |
| wheeled classes                       | car, truck, bus, train, motorcycle                                                        |
| omnidirectional classes               | pedestrian, animal, bicycle                                                               |
| static classes (footprint only)       | barrier, traffic_cone, debris, bicycle_rack, vehicle_extension                            |
| corridor width                        | 3.0 m (config)                                                                            |

### Default slices

The bundled dataset configs attach every metric to every filter slice (whole scene, road,
walkway, corridor, collision area). Every key is also emitted per radial range bin and once more
per behaviour group through the grouped twin suite. The partial-detection score is wired in the
joint detection plus segmentation
configs only (the detection ground truth rides in seg3d_frames) and is never grouped, its box to
class mapping is bound to the trained label space.

## Attaching metrics

`model.metric_suites` is a list of metric suites, so a joint segmentation and detection model lists several.
`model.metrics` is a deprecated alias of `model.metric_suites` and logs a warning.
Each suite is given its `components`, and each component its stages and optional filter. The
suites live in the `metrics` config groups of each database and read the tunable pieces (class
names, ranges, filters, groups) from interpolation variables, because Hydra replaces a list wholesale rather than merging
it, so overriding a suite directly would mean restating every field.

```yaml
model:
  metric_suites:
    - _target_: autoware_ml.metrics.detection3d.suite.Detection3DMetricSuite
      class_names: ${taxonomy.detection3d.class_names}
      class_table: ${metric_params.detection3d.class_table}
      ranges: ${metric_ranges}
      components:
        - { _target_: autoware_ml.metrics.detection3d.mean_ap.MeanAP, stages: [val, test] }
        - { _target_: autoware_ml.metrics.detection3d.nds.Nds, stages: [test] }
        - { _target_: autoware_ml.metrics.detection3d.mean_ap.MeanAP, stages: [test],
            filter: '${metric_params.detection3d.filters.region_filters.road}' }
```

The same component listed once more with a filter is one more reported slice.

## What a model provides

Its predictions. At validation and test the mixin decodes the forward outputs with the model's
`decode_outputs()`, the method the predict step uses, and `build_eval_output()` pairs the
predictions with the ground truth of the batch into the `EvalOutput` the suites read. The
default pairs the 3D detection and the 3D segmentation predictions, each with the ground truth
of its task, and the shared builders pass through the per-frame metadata the dataset supplies
(ego pose, scene token, lanelet map path). A model that decodes its outputs needs nothing else.

A model overrides `build_eval_output()` only when its evaluation differs from its predictions.
`PTv3Det3DSeg3DModel` does, to score the boxes on the frames with detection annotations only:

```python
class ModelA(ModuleBaseModel):
    def build_eval_output(self, batch, predictions):
        scored = ...  # the boxes the detection suite should read
        return super().build_eval_output(
            batch, predictions.model_copy(update={"detection3d_predictions": scored})
        )
```

The mixin feeds this output into every attached suite. The model never calls `update`, `compute`,
or `result`.

## Writing a custom metric

A metric is the unit of extension. Subclass `Metric`, declare the stages it runs in (or accept
the default), and read the suite's state. The example adds a per-class accuracy view to
segmentation without touching the suite.

```python
class PerClassAccuracy(Metric):
    def evaluate(self, state, stage):
        report = MetricReport()
        for i in range(state.num_classes):
            if bool(state.has_support[i]):
                report.record(f"acc_class_{i}", float(state.recall[i].item()))
        return report
```

Add it to the suite's `components` list in config and its keys appear under the suite prefix. A
new metric family that needs new state is a new suite, which implements `update` and `state_for`.

## Distributed runs

| Quantity | How it combines across GPUs                                                       |
| -------- | --------------------------------------------------------------------------------- |
| Loss     | Lightning reduces the scalar with `sync_dist=True`                                |
| Metric   | torchmetrics reduces each state by its `dist_reduce_fx`, then `compute` runs once |

Losses are means, so a mean across GPUs is correct. Metrics are not always linear, so each state
declares how it combines and torchmetrics applies it before computing. After sync the state is
identical on every rank, so the result is logged without `sync_dist`.

!!! note "Distributed eval padding"
    `autoware-ml test` runs on a single device by default, so there is no padding and the metrics
    are exact. Pass `--use-config-devices` to evaluate on the config's devices. The caveat below
    only applies when evaluation runs on more than one device, for example validation during
    multi-GPU training or test with `--use-config-devices` on several GPUs.

    Under DDP the validation sampler pads the last batch with repeated frames so the dataset
    divides evenly across ranks, which double counts at most `world_size - 1` frames. On a normal
    validation set this is well under a tenth of a percent and is left uncorrected. A detection
    suite could drop the duplicates by frame id, but a segmentation suite cannot, because its
    confusion matrix has already pooled the points and a single frame can no longer be removed.
    Bit exact multi-device eval would instead use a non padding sampler at the datamodule level,
    which is out of scope for the metrics.
