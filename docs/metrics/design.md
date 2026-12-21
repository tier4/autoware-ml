---
icon: lucide/gauge
---

# Metrics Design

A metric accumulates data over an epoch and produces a scalar report at the end. Metrics are
attached to a model from config and run during validation and test. Losses are handled by the
model itself, not by metrics.

<style>
.metrics-fig {
  --ink: #1B2420; --ink2: #47524C; --muted: #68736D; --line: #DEE4DF;
  --surface: #FFFFFF; --chip-bg: #EDF1EE; --code-bg: #F0F3F0;
  --accent: #0F8A6C; --accent-text: #0A6B52; --danger: #B3261E;
  --ego: #2B5FD9; --obj: #C2410C;
  text-align: center; margin: 1rem 0; overflow-x: auto;
}
[data-md-color-scheme="slate"] .metrics-fig {
  --ink: #E4EAE5; --ink2: #A9B5AE; --muted: #7E8A83; --line: #28322C;
  --surface: #161D19; --chip-bg: #1D2621; --code-bg: #131A16;
  --accent: #2AA47B; --accent-text: #56C79C; --danger: #E5776C;
}
.metrics-fig svg { max-width: 100%; height: auto; }
.metrics-fig .svg-label { font-family: var(--md-text-font-family, system-ui), sans-serif; font-size: 12px; fill: var(--ink2); }
.metrics-fig .svg-label.small { font-size: 10.5px; fill: var(--muted); }
.metrics-fig .svg-label.strong { font-weight: 600; fill: var(--ink); }
</style>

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
        M->>M: build_eval_output(batch, outputs)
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
| `Segmentation3DPointCloudMetricSuite`      | `seg3d_pt` | `EvalOutput.segmentation3d` with scores | per-frame point tensors (`None`)                          |
| `TrackingMetricSuite`                      | `track`    | `EvalOutput.detection3d` with track ids | per-frame box and track id tensors (`None`)               |

- **Confusion counts `sum`.** A confusion matrix is a bounded sufficient statistic, so adding the
  per-rank tensors is exact.
- **Frames gather with no reduction.** Detection matching is score ordered inside each frame and
  the point-level metrics read raw points, so those states stay per-frame list elements.
- **Filter keep-masks are tensors.** Evaluation filters need the ego pose and the scene's lanelet
  map, which are not tensors, so their keep-masks are computed per frame at `update` and stored
  as boolean states. DDP gathers only tensors.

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

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-range-title">
  <title id="fig-range-title">Concentric radial distance bins around ego. Every object or point falls into the bin of its distance from ego, and every metric key is emitted once per bin in addition to the unbinned value.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Radial range bins around ego</text>
  <text x="330" y="52" class="svg-label small" text-anchor="middle">every reported key is emitted once more per bin, with a distance suffix</text>
  <line x1="60" y1="200" x2="600" y2="200" stroke="var(--line)"/>
  <path d="M 275 200 A 55 55 0 0 1 385 200" fill="none" stroke="var(--muted)" stroke-dasharray="4 4"/>
  <path d="M 231 200 A 99 99 0 0 1 429 200" fill="none" stroke="var(--muted)" stroke-dasharray="4 4"/>
  <path d="M 198 200 A 132 132 0 0 1 462 200" fill="none" stroke="var(--muted)" stroke-dasharray="4 4"/>
  <rect x="308" y="186" width="44" height="28" rx="4" fill="var(--ego)"/>
  <text x="288" y="226" class="svg-label small" text-anchor="middle">ego</text>
  <text x="330" y="166" class="svg-label small" text-anchor="middle">0-50 m</text>
  <text x="330" y="126" class="svg-label small" text-anchor="middle">50-90 m</text>
  <text x="330" y="88" class="svg-label small" text-anchor="middle">90-120 m</text>
  <rect x="336" y="169" width="24" height="14" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="380" y="147" width="24" height="14" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="426" y="153" width="24" height="14" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
</svg>
</div>

**Region filter.** `RegionFilter` keeps only the elements whose position, transformed to the map
frame by the frame's ego pose, falls inside a chosen set of lanelet regions. Detection tests the
whole box footprint, segmentation tests each point. Any metric combined with a region filter
becomes its on-road or on-walkway variant. The bundled configs define the road slice as the union
of the lanelet primitives road, road_shoulder, crosswalk, drivable_area, intersection_area and
crosswalk_polygon, and the walkway slice as the walkway primitive.

<div class="metrics-fig">
<svg viewBox="0 0 660 230" width="660" height="230" role="img" aria-labelledby="fig-region-title">
      <title id="fig-region-title">Bird's-eye view of the lanelet regions: a road band (including a crosswalk stripe, where the car drives) and a separate walkway band; objects are assigned to road, walkway, or neither, and metrics run per region. A car whose center is off the road but whose footprint overhangs it is still included, because membership is any footprint overlap (no threshold), not the center.</title>
      <rect x="10" y="96" width="640" height="70" rx="6" fill="var(--ego)" opacity="0.14"/>
      <line x1="10" y1="131" x2="650" y2="131" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="14 12" opacity="0.5"/>
      <text x="24" y="120" class="svg-label small" fill="var(--ego)">road (drivable lanelet primitives)</text>
      <rect x="418" y="96" width="30" height="70" fill="var(--ego)" opacity="0.22"/>
      <text x="433" y="90" class="svg-label small" fill="var(--ego)" text-anchor="middle">crosswalk</text>
      <rect x="10" y="60" width="640" height="26" rx="5" fill="var(--accent)" opacity="0.16"/>
      <text x="24" y="52" class="svg-label small" fill="var(--accent-text)">walkway (pedestrian-only)</text>
      <rect x="40" y="128" width="44" height="24" rx="4" fill="var(--ego)"/>
      <text x="62" y="182" class="svg-label small" text-anchor="middle">ego</text>
      <rect x="220" y="112" width="40" height="22" rx="3" fill="var(--obj)"/>
      <rect x="330" y="134" width="40" height="22" rx="3" fill="var(--obj)"/>
      <text x="290" y="182" class="svg-label small" text-anchor="middle">road slice</text>
      <circle cx="520" cy="73" r="8" fill="var(--obj)"/>
      <text x="520" y="52" class="svg-label small" text-anchor="middle">walkway slice</text>
      <rect x="560" y="14" width="40" height="18" rx="3" fill="var(--muted)" opacity="0.5"/>
      <text x="548" y="27" class="svg-label small" text-anchor="end">off-map -> whole-scene only</text>
      <!-- car with its center off the road but its footprint overhanging onto it -> included (any overlap) -->
      <rect x="452" y="159" width="52" height="28" rx="3" fill="var(--obj)" opacity="0.9" stroke="var(--ego)" stroke-width="2"/>
      <line x1="444" y1="166" x2="512" y2="166" stroke="var(--ego)" stroke-width="1.5" stroke-dasharray="4 3"/>
      <circle cx="478" cy="173" r="3" fill="var(--danger)"/>
      <text x="478" y="152" class="svg-label strong" fill="var(--obj)" text-anchor="middle">overhangs road -> included</text>
      <text x="478" y="207" class="svg-label small" fill="var(--muted)" text-anchor="middle">● center off-road</text>
    </svg>
</div>

An optional margin erodes the outer border of the union of the mapped regions, so noisy points at
the edge of the mapped surface stop counting in the filtered slice.

<div class="metrics-fig">
<svg viewBox="0 0 660 250" width="660" height="250" role="img" aria-labelledby="fig-margin-title">
      <title id="fig-margin-title">The border margin erodes only the outer border of the union of all mapped regions: strips along the top of the walkway and the bottom of the road are excluded, while the internal road-to-walkway border keeps its points on both sides - no dead gap between adjacent regions.</title>
      <!-- walkway band -->
      <rect x="10" y="50" width="640" height="42" fill="var(--accent)" opacity="0.16"/>
      <text x="24" y="78" class="svg-label small" fill="var(--accent-text)">walkway</text>
      <!-- road band, adjacent below -->
      <rect x="10" y="92" width="640" height="98" fill="var(--ego)" opacity="0.14"/>
      <text x="24" y="150" class="svg-label small" fill="var(--ego)">road</text>
      <!-- eroded strips along the OUTER border of the union -->
      <rect x="10" y="50" width="640" height="12" fill="var(--danger)" opacity="0.14"/>
      <rect x="10" y="178" width="640" height="12" fill="var(--danger)" opacity="0.14"/>
      <line x1="10" y1="62" x2="650" y2="62" stroke="var(--danger)" stroke-width="1.5" stroke-dasharray="5 4"/>
      <line x1="10" y1="178" x2="650" y2="178" stroke="var(--danger)" stroke-width="1.5" stroke-dasharray="5 4"/>
      <text x="340" y="174" class="svg-label small" fill="var(--danger)" text-anchor="middle">outer border ⊖ margin (negative margin) -> excluded</text>
      <!-- internal border: intact -->
      <line x1="10" y1="92" x2="650" y2="92" stroke="var(--ink2)" stroke-width="1.5"/>
      <text x="340" y="110" class="svg-label small" text-anchor="middle">internal border (road <-> walkway) - not eroded, no gap</text>
      <!-- margin dimension bracket -->
      <path d="M 626 178 L 634 178 L 634 190 L 626 190" fill="none" stroke="var(--danger)" stroke-width="1.5"/>
      <text x="620" y="188" class="svg-label small" fill="var(--danger)" text-anchor="end">margin</text>
      <!-- points: kept near the internal border, both sides -->
      <circle cx="460" cy="87" r="5" fill="var(--obj)"/>
      <circle cx="460" cy="98" r="5" fill="var(--obj)"/>
      <text x="472" y="90" class="svg-label small">kept - both sides</text>
      <!-- points: dropped inside the eroded strips -->
      <circle cx="150" cy="56" r="5" fill="var(--obj)" opacity="0.4"/>
      <text x="162" y="60" class="svg-label small" fill="var(--muted)">dropped</text>
      <circle cx="150" cy="184" r="5" fill="var(--obj)" opacity="0.4"/>
      <text x="162" y="188" class="svg-label small" fill="var(--muted)">dropped</text>
      <!-- kept point well inside the road -->
      <circle cx="150" cy="135" r="5" fill="var(--obj)"/>
      <text x="162" y="139" class="svg-label small">kept</text>
      <text x="330" y="236" class="svg-label small" text-anchor="middle">erosion applies to the union of ALL regions - never per region</text>
    </svg>
</div>

**Corridor filter.** `CorridorFilter` keeps only the elements inside a straight corridor ahead of
ego: a fixed-width forward strip in the ego frame. The strip carries no length bound of its own,
because every key is range-binned anyway, so the range axis already slices the corridor by
distance. It needs no map and no pose, so the slice covers every scene. A detection box counts
when any part of its footprint overlaps the strip.

<div class="metrics-fig">
<svg viewBox="0 0 660 200" width="660" height="200" role="img" aria-labelledby="fig-strip-title">
  <title id="fig-strip-title">Bird's-eye view of the straight corridor: a fixed-width forward strip ahead of ego with no length bound. An object inside or overlapping the strip is kept, an object beside or behind it is dropped.</title>
  <rect x="8" y="8" width="644" height="184" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">A fixed-width strip ahead of ego, no map involved</text>
  <rect x="96" y="86" width="548" height="44" fill="var(--ego)" opacity="0.14"/>
  <line x1="96" y1="86" x2="644" y2="86" stroke="var(--ego)" stroke-dasharray="5 4" opacity="0.7"/>
  <line x1="96" y1="130" x2="644" y2="130" stroke="var(--ego)" stroke-dasharray="5 4" opacity="0.7"/>
  <line x1="96" y1="86" x2="96" y2="130" stroke="var(--ego)" stroke-dasharray="5 4" opacity="0.7"/>
  <polygon points="628,101 646,108 628,115" fill="var(--ego)" opacity="0.5"/>
  <rect x="46" y="94" width="50" height="28" rx="4" fill="var(--ego)"/>
  <text x="71" y="140" class="svg-label small" text-anchor="middle">ego</text>
  <text x="330" y="166" class="svg-label small" text-anchor="middle">no length bound, distance is sliced by the range bins</text>
  <line x1="560" y1="86" x2="560" y2="130" stroke="var(--muted)" stroke-width="1" opacity="0.6"/>
  <text x="560" y="78" class="svg-label small" text-anchor="middle">width</text>
  <rect x="250" y="98" width="40" height="20" rx="3" fill="var(--obj)"/>
  <text x="270" y="80" class="svg-label small" fill="var(--obj)" text-anchor="middle">inside -&gt; kept</text>
  <rect x="380" y="120" width="40" height="20" rx="3" fill="var(--obj)"/>
  <text x="400" y="52" class="svg-label small" fill="var(--obj)" text-anchor="middle">overlaps -&gt; kept</text>
  <line x1="400" y1="58" x2="400" y2="116" stroke="var(--muted)" stroke-width="1" opacity="0.5"/>
  <rect x="250" y="44" width="40" height="20" rx="3" fill="var(--obj)" opacity="0.5"/>
  <text x="170" y="58" class="svg-label small" fill="var(--muted)" text-anchor="middle">beside -&gt; dropped</text>
</svg>
</div>

**Collision filter.** `CollisionFilter` keeps only the elements inside the ego collision area,
everything ego could collide with within the horizon under bounded steering, clipped to the
drivable lanelets so it follows the road on bends. It is a reporting slice like the region
filter, computed per frame from the same collision model the collision metrics use. A detection
box counts when any part of its footprint meets the area, a segmentation point when it lies
inside. Only ego is propagated here and every element is tested where it stands; the objects'
own reachable sets enter through the collision metrics, not through the filter.

<div class="metrics-fig">
<svg viewBox="0 0 660 220" width="660" height="220" role="img" aria-labelledby="fig-collision-title">
      <title id="fig-collision-title">Bird's-eye view: the collision area is everything ego could collide with within the horizon at the lane speed limit under bounded steering, hard-clipped to the road; an object inside is kept, one off the road or beyond the horizon is dropped.</title>
      <defs><clipPath id="collision-clip"><rect x="8" y="70" width="644" height="84"/></clipPath></defs>
      <rect x="8" y="34" width="644" height="36" fill="var(--chip-bg)" opacity="0.55"/>
      <text x="16" y="28" class="svg-label small">sidewalk</text>
      <rect x="8" y="70" width="644" height="84" rx="6" fill="var(--chip-bg)"/>
      <text x="644" y="148" class="svg-label small" text-anchor="end">road (drivable)</text>
      <!-- collision area drawn extending off-road, then hard-clipped to the road -->
      <g clip-path="url(#collision-clip)">
        <path d="M 86 102 C 146 102 196 62 206 6 C 306 26 358 76 358 112 C 358 148 306 198 206 218 C 196 162 146 122 86 122 Z" fill="var(--ego)" opacity="0.16"/>
        <path d="M 86 102 C 146 102 196 62 206 6" fill="none" stroke="var(--ego)" stroke-width="1.8" opacity="0.75"/>
        <path d="M 86 122 C 146 122 196 162 206 218" fill="none" stroke="var(--ego)" stroke-width="1.8" opacity="0.75"/>
        <path d="M 206 6 C 306 26 358 76 358 112 C 358 148 306 198 206 218" fill="none" stroke="var(--ego)" stroke-width="1.8" stroke-dasharray="6 5" opacity="0.75"/>
      </g>
      <rect x="40" y="100" width="46" height="24" rx="4" fill="var(--ego)"/>
      <text x="63" y="94" class="svg-label strong" text-anchor="middle">ego</text>
      <!-- object inside the region -->
      <rect x="268" y="102" width="40" height="20" rx="3" fill="var(--obj)"/>
      <text x="288" y="96" class="svg-label strong" fill="var(--obj)" text-anchor="middle">in path -> kept</text>
      <!-- object on the sidewalk (region is clipped there) -->
      <rect x="268" y="42" width="40" height="20" rx="3" fill="var(--obj)" opacity="0.5"/>
      <text x="366" y="56" class="svg-label small" fill="var(--muted)">off road -> dropped</text>
      <!-- object beyond the horizon reach -->
      <rect x="560" y="102" width="40" height="20" rx="3" fill="var(--obj)" opacity="0.5"/>
      <text x="580" y="172" class="svg-label small" fill="var(--muted)" text-anchor="middle">beyond the horizon -> dropped</text>
      <text x="150" y="206" class="svg-label small">lane speed limit + tightest feasible turn, clipped at the road edge</text>
    </svg>
</div>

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

<div class="metrics-fig">
<svg viewBox="0 0 700 300" width="700" height="300" role="img" aria-labelledby="fig-reach-title">
      <title id="fig-reach-title">Bird's-eye worst-case collision model: ego expands to everything its body can sweep at maximum speed under its tightest feasible left/right turn - constant-curvature arcs that keep their curvature right up to the road edge, where the drivable area hard-clips them with a sharp corner. Only the forward half is drawn, reverse travel mirrors it behind ego. A crossing pedestrian expands an isotropic disc; a stationary barrier stays put. TTC is the first time a set meets ego's region.</title>
      <defs><clipPath id="road-clip"><rect x="0" y="92" width="700" height="150"/></clipPath></defs>
      <rect x="0" y="46" width="700" height="46" fill="var(--chip-bg)" opacity="0.55"/>
      <text x="34" y="40" class="svg-label small">sidewalk</text>
      <rect x="0" y="92" width="700" height="150" fill="var(--chip-bg)" rx="4"/>
      <text x="612" y="234" class="svg-label small" text-anchor="end">road (drivable)</text>
      <!-- collision area + its arcs are drawn extending off-road, then hard-clipped to the road -->
      <g clip-path="url(#road-clip)">
        <path d="M 90 156 C 150 156 200 108 210 44 C 316 66 372 116 372 167 C 372 218 316 268 210 290 C 200 226 150 178 90 178 Z" fill="var(--ego)" opacity="0.16"/>
        <path d="M 90 156 C 150 156 200 108 210 44" fill="none" stroke="var(--ego)" stroke-width="1.8" opacity="0.75"/>
        <path d="M 90 178 C 150 178 200 226 210 290" fill="none" stroke="var(--ego)" stroke-width="1.8" opacity="0.75"/>
        <path d="M 210 44 C 316 66 372 116 372 167 C 372 218 316 268 210 290" fill="none" stroke="var(--ego)" stroke-width="1.8" stroke-dasharray="6 5" opacity="0.75"/>
        <path d="M 90 167 L 372 167" fill="none" stroke="var(--ego)" stroke-width="1" opacity="0.3" stroke-dasharray="4 4"/>
        <path d="M 90 167 Q 235 150 322 112" fill="none" stroke="var(--ego)" stroke-width="1" opacity="0.3"/>
        <path d="M 90 167 Q 235 184 322 222" fill="none" stroke="var(--ego)" stroke-width="1" opacity="0.3"/>
      </g>
      <!-- time ticks along the straight centerline -->
      <circle cx="160" cy="167" r="2.5" fill="var(--ego)"/><text x="160" y="182" class="svg-label small" text-anchor="middle">1</text>
      <circle cx="231" cy="167" r="2.5" fill="var(--ego)"/><text x="231" y="182" class="svg-label small" text-anchor="middle">2</text>
      <circle cx="301" cy="167" r="2.5" fill="var(--ego)"/><text x="301" y="182" class="svg-label small" text-anchor="middle">3 s</text>
      <rect x="44" y="154" width="46" height="26" rx="4" fill="var(--ego)"/>
      <text x="67" y="148" class="svg-label strong" text-anchor="middle">ego</text>
      <text x="150" y="284" class="svg-label small">worst case: max speed + tightest turn, hard-clipped at the road edge (reverse is the mirror image)</text>
      <!-- crossing pedestrian + isotropic disc -->
      <circle cx="235" cy="62" r="48" fill="var(--obj)" opacity="0.08"/>
      <circle cx="235" cy="62" r="48" fill="none" stroke="var(--obj)" stroke-width="1.5" stroke-dasharray="5 5" opacity="0.6"/>
      <circle cx="235" cy="62" r="7" fill="var(--obj)"/>
      <text x="150" y="30" class="svg-label small">pedestrian * disc</text>
      <circle cx="235" cy="99" r="9" fill="none" stroke="var(--danger)" stroke-width="2.5"/>
      <circle cx="235" cy="99" r="2.5" fill="var(--danger)"/>
      <text x="486" y="118" class="svg-label strong" text-anchor="middle">set ∩ ego region -> finite TTC</text>
      <!-- stationary barrier inside the region -->
      <rect x="330" y="160" width="13" height="22" rx="2" fill="var(--muted)"/>
      <text x="336" y="155" class="svg-label small" text-anchor="middle">barrier</text>
      <circle cx="336" cy="170" r="9" fill="none" stroke="var(--danger)" stroke-width="2.5"/>
      <circle cx="336" cy="170" r="2.5" fill="var(--danger)"/>
    </svg>
</div>

The time to collision (TTC) of an object is the first time step at which its collision set and
ego's overlap. An object that cannot reach ego within the horizon has an infinite TTC.

<div class="metrics-fig">
<svg viewBox="0 0 700 210" width="700" height="210" role="img" aria-labelledby="fig-lead-title">
      <title id="fig-lead-title">A lead vehicle at the same speed: ego keeps advancing to the right while the lead may brake or reverse, so the collision sets grow towards each other and meet after about one second - matched speed gives no protection.</title>
      <rect x="0" y="66" width="700" height="96" fill="var(--chip-bg)" rx="4"/>
      <line x1="0" y1="114" x2="700" y2="114" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="14 12" opacity="0.4"/>
      <!-- ego forward reach and lead reverse reach, growing towards each other -->
      <rect x="98" y="118" width="150" height="28" rx="6" fill="var(--ego)" opacity="0.18"/>
      <rect x="248" y="119" width="112" height="26" rx="6" fill="var(--obj)" opacity="0.18"/>
      <!-- t=now: ego + lead -->
      <rect x="52" y="120" width="46" height="24" rx="4" fill="var(--ego)"/>
      <text x="75" y="160" class="svg-label small" text-anchor="middle">ego (t)</text>
      <rect x="360" y="121" width="42" height="22" rx="4" fill="var(--obj)"/>
      <text x="381" y="160" class="svg-label small" text-anchor="middle">lead (t)</text>
      <!-- ego drives on -->
      <path d="M 104 132 L 240 132" stroke="var(--ego)" stroke-width="1.6" stroke-dasharray="5 4"/>
      <path d="M 232 127 L 242 132 L 232 137" fill="none" stroke="var(--ego)" stroke-width="1.6"/>
      <text x="172" y="94" class="svg-label small" text-anchor="middle" opacity="0.85">ego keeps going</text>
      <!-- lead brakes or reverses -->
      <path d="M 354 132 L 256 132" stroke="var(--obj)" stroke-width="1.6" stroke-dasharray="5 4"/>
      <path d="M 264 127 L 254 132 L 264 137" fill="none" stroke="var(--obj)" stroke-width="1.6"/>
      <text x="305" y="94" class="svg-label small" text-anchor="middle" opacity="0.85">lead brakes or reverses</text>
      <!-- meeting point -->
      <line x1="248" y1="108" x2="248" y2="156" stroke="var(--danger)" stroke-width="2"/>
      <text x="248" y="184" class="svg-label small" text-anchor="middle" fill="var(--danger)">sets meet: TTC ~ 1 s</text>
      <!-- the same road, seen from above, is what a following ego actually risks -->
      <rect x="540" y="121" width="42" height="22" rx="4" fill="var(--obj)" opacity="0.28"/>
      <text x="561" y="94" class="svg-label small" text-anchor="middle" opacity="0.75">lead at matched speed (t+1)</text>
      <text x="350" y="40" class="svg-label strong" text-anchor="middle">matched speed is no protection -> the gap closes at the sum of both speeds</text>
    </svg>
</div>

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

One method. It maps the typed forward outputs and model inputs to the `EvalOutput` the suites
read. Model-specific work like box decoding happens here, and the per-frame metadata the dataset
supplies (ego pose, scene token, lanelet map path) is passed through by the shared builders.

```python
class ModelA(ModuleBaseModel):
    def build_eval_output(self, batch, outputs):
        return EvalOutput(
            detection3d=detection3d_eval_output(self.decode_outputs(batch, outputs), batch)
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
