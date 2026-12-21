---
icon: lucide/gauge
---

# Metrics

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

## Detection metrics

The detection state matches predictions to ground truth greedily in score order, center distance
by default with a corner-distance cost selectable per suite. Matching is memoized per class and
threshold, so every component reads the same match curves.

### How the detection metrics match

Every detection metric matches with the same greedy claim pass: in score order a prediction claims
the nearest unclaimed ground truth box of its frame within the threshold. A frame is matched on
its own, no pair carries over to the next frame. The metrics differ in the boxes that compete for
a claim, in the cost and in the thresholds they read:

```mermaid
flowchart TD
    samples["Boxes of every frame"]
    per_class["Boxes of one class<br/>cost of the suite, center or corner"]
    weighted["Boxes of one class<br/>center distance"]
    agnostic["Boxes of every class together<br/>center distance"]
    curve["Match curve of a class and threshold<br/>memoized, shared by the metrics"]
    sweep["Every threshold of thresholds<br/>AP metrics"]
    point["tp_threshold alone<br/>error metrics"]
    risk["Every threshold of thresholds<br/>CollisionWeightedMeanAP"]
    floor["Predictions from min_score on, match_threshold alone<br/>ConfusionMatrix"]
    operating["Predictions from every confidence on, match_threshold alone<br/>CriticalFPFN"]

    samples --> per_class --> curve
    curve --> sweep
    curve --> point
    samples --> weighted --> risk
    samples --> agnostic
    agnostic --> floor
    agnostic --> operating
```

- **Per class, AP metrics** - `MeanAP`, `HeadingAP` and the AP of `Nds` read the curve of every
  threshold and take the mean, the detail keys of `TpErrors` report every threshold.
- **Per class, error metrics** - The errors of `Nds` and `TpErrors`, `CornerError`,
  `NearestSurfaceError`, `HeadingFlipRate`, `CalibrationError` and `ConfidentErrorRate` read the
  curve of `tp_threshold` alone, one operating point.
- **Per class** - A prediction claims a box of its own class alone, so a car on a truck is a
  false positive and the truck a miss. Every prediction takes part, whatever its score, and the
  curve keeps the score order, so one match serves every score of the precision and recall curve.
- **Class agnostic** - A prediction claims a box of any class. `ConfusionMatrix` reads the two
  labels of every pair, `CriticalFPFN` counts the boxes left without a pair. Both count at a
  score, so they match the predictions from that score on.
- **Ignored boxes** - In every path a prediction left without a counted box claims an ignored
  box the same way and leaves the evaluation, see
  [Boxes below the point filter](#boxes-below-the-point-filter).

The tracking metrics pair the boxes otherwise, see
[How the tracking metrics match](#how-the-tracking-metrics-match).

### Mean AP

`MeanAP` is the center-distance average precision over its match thresholds, reported
per class and as the class mean. It is the headline metric that also runs at validation. At test
it adds per-class ground-truth counts, match counts, the maximum F1, and the optimal-confidence
operating point of each curve.

<div class="metrics-fig">
<svg viewBox="0 0 660 230" width="660" height="230" role="img" aria-labelledby="fig-map-title">
  <title id="fig-map-title">Bird's-eye matching scene. A prediction whose center lies inside the ground-truth distance threshold is a true positive, a lone prediction is a false positive, and an unmatched ground-truth box is a false negative.</title>
  <rect x="8" y="8" width="644" height="214" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Greedy center-distance matching in score order</text>
  <text x="150" y="60" class="svg-label small" text-anchor="middle">distance threshold</text>
  <circle cx="150" cy="122" r="52" fill="none" stroke="var(--accent)" stroke-dasharray="4 4"/>
  <rect x="116" y="102" width="68" height="40" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="132" y="114" width="68" height="40" rx="3" fill="var(--obj)" opacity="0.13"/>
  <rect x="132" y="114" width="68" height="40" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <circle cx="150" cy="122" r="3" fill="var(--ink2)"/>
  <circle cx="166" cy="134" r="3" fill="var(--obj)"/>
  <line x1="150" y1="122" x2="166" y2="134" stroke="var(--accent)" stroke-width="2.5"/>
  <text x="208" y="130" class="svg-label small" fill="var(--obj)">score 0.92</text>
  <text x="150" y="190" class="svg-label small" fill="var(--accent-text)" text-anchor="middle">inside threshold -&gt; TP</text>
  <rect x="326" y="102" width="68" height="40" rx="3" fill="var(--obj)" opacity="0.13"/>
  <rect x="326" y="102" width="68" height="40" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <text x="360" y="94" class="svg-label small" fill="var(--obj)" text-anchor="middle">score 0.71</text>
  <text x="360" y="190" class="svg-label small" fill="var(--danger)" text-anchor="middle">no ground truth near -&gt; FP</text>
  <rect x="516" y="102" width="68" height="40" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <text x="550" y="190" class="svg-label small" text-anchor="middle">no prediction -&gt; FN</text>
  <text x="330" y="208" class="svg-label small" text-anchor="middle">Predictions claim the nearest unclaimed ground truth, AP integrates the resulting precision-recall curve.</text>
</svg>
</div>

### Heading AP

`HeadingAP` weights every true positive by its heading score, so a detector that finds objects
but points them the wrong way scores lower than plain AP.

<div class="metrics-fig">
<svg viewBox="0 0 660 220" width="660" height="220" role="img" aria-labelledby="fig-aph-title">
  <title id="fig-aph-title">Two matched pairs with the same footprint overlap. The left prediction points with the ground truth and keeps full credit, the right prediction is rotated ninety degrees and keeps half credit.</title>
  <rect x="8" y="8" width="305" height="204" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <rect x="347" y="8" width="305" height="204" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="160" y="32" class="svg-label strong" text-anchor="middle">yaw error 0 -&gt; weight 1.0</text>
  <text x="499" y="32" class="svg-label strong" text-anchor="middle">yaw error 90 deg -&gt; weight 0.5</text>
  <rect x="100" y="90" width="120" height="52" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="104" y="94" width="112" height="44" rx="3" fill="var(--obj)" opacity="0.13"/>
  <rect x="104" y="94" width="112" height="44" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <line x1="160" y1="104" x2="228" y2="104" stroke="var(--ink2)" stroke-width="2"/>
  <polygon points="228,99 240,104 228,109" fill="var(--ink2)"/>
  <line x1="160" y1="122" x2="235" y2="122" stroke="var(--obj)" stroke-width="2.5"/>
  <polygon points="235,116 249,122 235,128" fill="var(--obj)"/>
  <text x="160" y="204" class="svg-label small" text-anchor="middle">prediction heading matches ground truth</text>
  <rect x="439" y="90" width="120" height="52" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <g transform="translate(499 116) rotate(90)">
    <rect x="-56" y="-22" width="112" height="44" rx="3" fill="var(--obj)" opacity="0.13"/>
    <rect x="-56" y="-22" width="112" height="44" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  </g>
  <line x1="499" y1="116" x2="567" y2="116" stroke="var(--ink2)" stroke-width="2"/>
  <polygon points="567,111 579,116 567,121" fill="var(--ink2)"/>
  <line x1="499" y1="116" x2="499" y2="176" stroke="var(--obj)" stroke-width="2.5"/>
  <polygon points="493,176 499,190 505,176" fill="var(--obj)"/>
  <text x="499" y="204" class="svg-label small" text-anchor="middle">prediction heading off by 90 deg</text>
</svg>
</div>

### NDS

`Nds` folds the mean AP and the true-positive errors, taken at a single configured operating
threshold, into one composite detection score.

<div class="metrics-fig">
<svg viewBox="0 0 660 180" width="660" height="180" role="img" aria-labelledby="fig-nds-title">
  <title id="fig-nds-title">Block diagram of the composite score. The mean AP contributes half of the score and the complement of the mean true-positive errors contributes the other half.</title>
  <rect x="8" y="8" width="644" height="164" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="34" class="svg-label strong" text-anchor="middle">Half detection quality, half true-positive quality</text>
  <rect x="40" y="62" width="170" height="60" rx="8" fill="var(--accent)" opacity="0.14"/>
  <rect x="40" y="62" width="170" height="60" rx="8" fill="none" stroke="var(--accent)"/>
  <text x="125" y="88" class="svg-label strong" text-anchor="middle">mean AP</text>
  <text x="125" y="108" class="svg-label small" text-anchor="middle">weight 5</text>
  <text x="235" y="98" class="svg-label strong" text-anchor="middle">+</text>
  <rect x="260" y="62" width="256" height="60" rx="8" fill="var(--chip-bg)" stroke="var(--line)"/>
  <text x="388" y="80" class="svg-label small" text-anchor="middle">1 - mean TP error, weight 5</text>
  <rect x="272" y="90" width="52" height="22" rx="5" fill="var(--surface)" stroke="var(--line)"/>
  <text x="298" y="105" class="svg-label small" text-anchor="middle">ATE</text>
  <rect x="332" y="90" width="52" height="22" rx="5" fill="var(--surface)" stroke="var(--line)"/>
  <text x="358" y="105" class="svg-label small" text-anchor="middle">AOE</text>
  <rect x="392" y="90" width="52" height="22" rx="5" fill="var(--surface)" stroke="var(--line)"/>
  <text x="418" y="105" class="svg-label small" text-anchor="middle">ASE</text>
  <rect x="452" y="90" width="52" height="22" rx="5" fill="var(--surface)" stroke="var(--line)"/>
  <text x="478" y="105" class="svg-label small" text-anchor="middle">AVE</text>
  <line x1="526" y1="92" x2="560" y2="92" stroke="var(--ink2)" stroke-width="2"/>
  <polygon points="560,87 572,92 560,97" fill="var(--ink2)"/>
  <rect x="578" y="62" width="64" height="60" rx="8" fill="var(--ego)" opacity="0.14"/>
  <rect x="578" y="62" width="64" height="60" rx="8" fill="none" stroke="var(--ego)"/>
  <text x="610" y="97" class="svg-label strong" text-anchor="middle">NDS</text>
  <text x="330" y="152" class="svg-label small" text-anchor="middle">The errors are read at one configured operating threshold, then the sum is scaled to the 0 to 1 range.</text>
</svg>
</div>

### TP errors

`TpErrors` reports the translation, orientation, scale, and velocity errors of true positives at
configured recall operating points, plus the optimal-confidence operating point.

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-tperr-title">
  <title id="fig-tperr-title">One matched pair annotated with the four true-positive errors: the center offset, the yaw gap, the size mismatch, and the velocity gap between the two heading arrows.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <g transform="translate(200 130)">
    <rect x="-130" y="-46" width="260" height="92" rx="4" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
    <g transform="translate(18 12) rotate(9)">
      <rect x="-112" y="-36" width="224" height="72" rx="4" fill="var(--obj)" opacity="0.13"/>
      <rect x="-112" y="-36" width="224" height="72" rx="4" fill="none" stroke="var(--obj)" stroke-width="2"/>
    </g>
    <circle cx="0" cy="0" r="3.5" fill="var(--ink2)"/>
    <circle cx="18" cy="12" r="3.5" fill="var(--obj)"/>
    <line x1="0" y1="0" x2="18" y2="12" stroke="var(--danger)" stroke-width="2.5"/>
    <text x="-10" y="28" class="svg-label strong" text-anchor="end">ATE</text>
    <line x1="0" y1="0" x2="176" y2="0" stroke="var(--ink2)" stroke-width="2"/>
    <polygon points="176,-5 188,0 176,5" fill="var(--ink2)"/>
    <line x1="18" y1="12" x2="170" y2="36" stroke="var(--obj)" stroke-width="2"/>
    <polygon points="168,42 183,39 172,29" fill="var(--obj)"/>
    <text x="196" y="26" class="svg-label strong">AVE</text>
    <path d="M 128 12 A 110 110 0 0 1 126.6 29.2" fill="none" stroke="var(--danger)" stroke-width="2"/>
    <text x="138" y="-8" class="svg-label strong">AOE</text>
    <text x="-140" y="-58" class="svg-label strong" text-anchor="end">ASE</text>
    <line x1="-138" y1="-54" x2="-116" y2="-40" stroke="var(--muted)" stroke-width="1.5"/>
  </g>
  <rect x="440" y="44" width="200" height="152" rx="8" fill="var(--chip-bg)" stroke="var(--line)"/>
  <text x="540" y="68" class="svg-label strong" text-anchor="middle">reported per class</text>
  <text x="456" y="94" class="svg-label small">ATE  center offset [m]</text>
  <text x="456" y="118" class="svg-label small">AOE  yaw gap [rad]</text>
  <text x="456" y="142" class="svg-label small">ASE  1 - size IoU</text>
  <text x="456" y="166" class="svg-label small">AVE  velocity gap [m/s]</text>
  <text x="330" y="222" class="svg-label small" text-anchor="middle">Averaged over true positives selected at configured recall operating points.</text>
</svg>
</div>

### Corner displacement error

`CornerError` couples position, size, and yaw into one distance in meters, measured where
planning collides with things: the box outline. It also exposes footprint inflation that center
distance is blind to.

<div class="metrics-fig">
<svg viewBox="0 0 560 180" width="560" height="180" role="img" aria-labelledby="fig3-title">
        <title id="fig3-title">A ground-truth truck box and a predicted box rotated by a few degrees share a center, but the corners are displaced by half a meter.</title>
        <g transform="translate(280 95)">
          <rect x="-150" y="-30" width="300" height="60" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
          <rect x="-150" y="-30" width="300" height="60" rx="3" fill="var(--obj)" opacity="0.13" transform="rotate(8)"/>
          <rect x="-150" y="-30" width="300" height="60" rx="3" fill="none" stroke="var(--obj)" stroke-width="2" transform="rotate(8)"/>
          <!-- corner displacement arrow: GT corner (150,-30) vs pred corner rotated 8deg -->
          <circle cx="150" cy="-30" r="3.5" fill="var(--ink2)"/>
          <circle cx="152.7" cy="-8.8" r="3.5" fill="var(--obj)"/>
          <path d="M 150 -30 L 152.7 -8.8" stroke="var(--danger)" stroke-width="2.5"/>
          <text x="176" y="-16" class="svg-label strong">δ ~ 0.5 m</text>
        </g>
        <text x="130" y="40" class="svg-label small">ground truth (dashed)</text>
        <text x="330" y="168" class="svg-label small">prediction, 3 deg yaw error - angle exaggerated for visibility</text>
      </svg>
</div>

### Heading-flip rate

`HeadingFlipRate` counts true positives whose heading is reversed by about 180 degrees. Corner
displacement forgives a flip because the outline barely moves, yet a flipped heading inverts the
object's velocity direction and breaks tracking, so it is penalized on its own.

<div class="metrics-fig">
<svg viewBox="0 0 560 170" width="560" height="170" role="img" aria-labelledby="fig-flip-title">
        <title id="fig-flip-title">A ground-truth box and a predicted box that share the same outline but point in opposite directions: corner displacement is near zero, yet the heading is reversed, so it counts as one flip.</title>
        <g transform="translate(210 80)">
          <rect x="-70" y="-24" width="140" height="48" rx="4" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
          <rect x="-70" y="-24" width="140" height="48" rx="4" fill="var(--obj)" opacity="0.10"/>
          <rect x="-70" y="-24" width="140" height="48" rx="4" fill="none" stroke="var(--obj)" stroke-width="2"/>
          <line x1="0" y1="0" x2="60" y2="0" stroke="var(--ink2)" stroke-width="2"/>
          <path d="M 52 -6 L 60 0 L 52 6" fill="none" stroke="var(--ink2)" stroke-width="2"/>
          <text x="78" y="-30" class="svg-label small" fill="var(--ink2)">GT heading -></text>
          <line x1="0" y1="12" x2="-60" y2="12" stroke="var(--obj)" stroke-width="2"/>
          <path d="M -52 6 L -60 12 L -52 18" fill="none" stroke="var(--obj)" stroke-width="2"/>
          <text x="-78" y="34" class="svg-label small" fill="var(--obj)" text-anchor="end">prediction <- reversed</text>
        </g>
        <text x="210" y="150" class="svg-label small" text-anchor="middle">same outline -> corner error ~ 0</text>
        <text x="440" y="80" class="svg-label strong" fill="var(--danger)" text-anchor="middle">heading reversed</text>
        <text x="440" y="98" class="svg-label strong" fill="var(--danger)" text-anchor="middle">-> flip +1</text>
      </svg>
</div>

### Signed nearest-surface error

`NearestSurfaceError` measures the error of the object face nearest to ego, which is what
stopping distance is computed against. The sign is the safety signal: positive means the
predicted near face sits farther than the truth and ego brakes late, negative means over-caution.

<div class="metrics-fig">
<svg viewBox="0 0 620 150" width="620" height="150" role="img" aria-labelledby="fig4-title">
        <title id="fig4-title">Ego on the left; the predicted box places the near face farther than ground truth, producing a positive error that means braking later.</title>
        <rect x="20" y="58" width="44" height="24" rx="4" fill="var(--ego)"/>
        <text x="42" y="50" class="svg-label strong" text-anchor="middle">ego</text>
        <!-- GT box -->
        <rect x="380" y="52" width="120" height="36" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
        <!-- pred box -->
        <rect x="424" y="52" width="120" height="36" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
        <!-- dimension lines -->
        <path d="M 64 106 L 380 106" stroke="var(--ink2)" stroke-width="1.5"/>
        <path d="M 64 100 L 64 112 M 380 100 L 380 112" stroke="var(--ink2)" stroke-width="1.5"/>
        <text x="222" y="122" class="svg-label small" text-anchor="middle">d_gt (dashed = ground truth near face)</text>
        <path d="M 64 30 L 424 30" stroke="var(--obj)" stroke-width="1.5"/>
        <path d="M 64 24 L 64 36 M 424 24 L 424 36" stroke="var(--obj)" stroke-width="1.5"/>
        <text x="244" y="22" class="svg-label small" text-anchor="middle">d_pred (predicted near face)</text>
        <text x="560" y="74" class="svg-label strong" fill="var(--danger)">err &gt; 0</text>
        <text x="560" y="92" class="svg-label small">= brakes late</text>
      </svg>
</div>

### Critical FP / FN

`CriticalFPFN` reports two numbers that are never averaged: false positives in ego's path cause
phantom braking (usability), false negatives in ego's path mean driving toward something unseen
(safety). An object is critical when its collision TTC is within the horizon. Requires the
suite's collision provider.

<div class="metrics-fig">
<svg viewBox="0 0 660 232" width="660" height="232" role="img" aria-labelledby="fig-b1-scene-title">
        <title id="fig-b1-scene-title">Two bird's-eye scenes. Left: a predicted box sits in the ego path with no real object there, so ego brakes for a ghost - a false positive, a usability failure. Right: a real object sits in the ego path but the model missed it, so ego drives into it - a false negative, a safety failure.</title>
        <!-- ===== Panel A: phantom brake (FP) ===== -->
        <rect x="8" y="8" width="310" height="216" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="163" y="32" class="svg-label strong" text-anchor="middle">Phantom brake - false positive</text>
        <rect x="22" y="112" width="288" height="44" rx="10" fill="var(--ego)" opacity="0.14"/>
        <text x="270" y="103" class="svg-label small" text-anchor="middle">ego path -></text>
        <!-- skid marks + ego stopped short -->
        <line x1="14" y1="126" x2="32" y2="126" stroke="var(--danger)" stroke-width="2.5"/>
        <line x1="14" y1="150" x2="32" y2="150" stroke="var(--danger)" stroke-width="2.5"/>
        <rect x="34" y="120" width="42" height="28" rx="4" fill="var(--ego)"/>
        <text x="55" y="176" class="svg-label small" text-anchor="middle">ego brakes</text>
        <!-- phantom prediction, no GT -->
        <rect x="198" y="118" width="46" height="32" rx="3" fill="var(--obj)" opacity="0.14"/>
        <rect x="198" y="118" width="46" height="32" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
        <text x="221" y="110" class="svg-label small" fill="var(--obj)" text-anchor="middle">predicted box</text>
        <text x="221" y="176" class="svg-label small" text-anchor="middle">no real object</text>
        <text x="163" y="210" class="svg-label small" fill="var(--obj)" text-anchor="middle">FP in path -> phantom brake (usability)</text>
        <!-- ===== Panel B: collision (FN) ===== -->
        <rect x="342" y="8" width="310" height="216" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="497" y="32" class="svg-label strong" text-anchor="middle">Collision - false negative</text>
        <rect x="356" y="112" width="288" height="44" rx="10" fill="var(--ego)" opacity="0.14"/>
        <text x="604" y="103" class="svg-label small" text-anchor="middle">ego path -></text>
        <rect x="366" y="120" width="42" height="28" rx="4" fill="var(--ego)"/>
        <text x="387" y="176" class="svg-label small" text-anchor="middle">ego (no brake)</text>
        <!-- ego drives on into the unseen object -->
        <line x1="410" y1="134" x2="512" y2="134" stroke="var(--danger)" stroke-width="2" stroke-dasharray="6 4"/>
        <path d="M 505 129 L 513 134 L 505 139" fill="none" stroke="var(--danger)" stroke-width="2"/>
        <!-- real GT object, missed (dashed ink) -->
        <rect x="520" y="118" width="34" height="32" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
        <text x="537" y="110" class="svg-label small" text-anchor="middle">real object (GT)</text>
        <text x="537" y="176" class="svg-label small" fill="var(--danger)" text-anchor="middle">model saw nothing</text>
        <!-- collision spark at the near face -->
        <g stroke="var(--danger)" stroke-width="2">
          <line x1="520" y1="134" x2="506" y2="122"/>
          <line x1="520" y1="134" x2="502" y2="134"/>
          <line x1="520" y1="134" x2="506" y2="146"/>
          <line x1="520" y1="134" x2="512" y2="118"/>
          <line x1="520" y1="134" x2="512" y2="150"/>
        </g>
        <text x="497" y="210" class="svg-label small" fill="var(--danger)" text-anchor="middle">FN in path -> collision (safety)</text>
      </svg>
</div>

Both are reported as curves over the confidence threshold, so the operating point trade-off is
visible.

<div class="metrics-fig">
<svg viewBox="0 0 560 250" width="560" height="250" role="img" aria-labelledby="fig-b2-title">
        <title id="fig-b2-title">Two curves over the confidence threshold: false positives in the collision set fall as the threshold rises while false negatives rise; both are read at the release operating point.</title>
        <line x1="70" y1="30" x2="70" y2="200" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="70" y1="200" x2="500" y2="200" stroke="var(--line)" stroke-width="1.5"/>
        <polyline fill="none" stroke="var(--obj)" stroke-width="2.5"
          points="70,50 140,78 210,108 280,132 350,152 420,166 500,176"/>
        <polyline fill="none" stroke="var(--ego)" stroke-width="2.5"
          points="70,182 140,176 210,164 280,146 350,120 420,88 500,56"/>
        <line x1="340" y1="36" x2="340" y2="200" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 4"/>
        <circle cx="340" cy="149" r="5" fill="var(--obj)" stroke="var(--surface)" stroke-width="2"/>
        <circle cx="340" cy="124" r="5" fill="var(--ego)" stroke="var(--surface)" stroke-width="2"/>
        <text x="348" y="26" class="svg-label small">release operating point</text>
        <text x="78" y="48" class="svg-label" fill="var(--obj)">FP in collision set - phantom brake</text>
        <text x="78" y="62" class="svg-label small" fill="var(--obj)">(usability)</text>
        <text x="492" y="48" class="svg-label" fill="var(--ego)" text-anchor="end">FN in collision set - missed object</text>
        <text x="492" y="62" class="svg-label small" fill="var(--ego)" text-anchor="end">(safety)</text>
        <text x="285" y="226" class="svg-label" text-anchor="middle">confidence threshold τ -></text>
        <text x="26" y="115" class="svg-label" text-anchor="middle" transform="rotate(-90 26 115)">errors / frame</text>
      </svg>
</div>

### Collision-risk-weighted mAP

`CollisionWeightedMeanAP` weights every object's contribution to precision and recall by an
exponentially decaying function of its TTC, so mistakes on objects about to matter dominate the
score. Requires the suite's collision provider.

<div class="metrics-fig">
<svg viewBox="0 0 560 250" width="560" height="250" role="img" aria-labelledby="fig5-title">
        <title id="fig5-title">Exponential decay of the collision-risk weight over time-to-collision across the four-second horizon, with labeled points at 1, 2 and 4 seconds.</title>
        <line x1="70" y1="20" x2="70" y2="200" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="70" y1="200" x2="530" y2="200" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="70" y1="30.8" x2="530" y2="30.8" stroke="var(--line)" stroke-width="1" opacity="0.5"/>
        <line x1="70" y1="115.4" x2="530" y2="115.4" stroke="var(--line)" stroke-width="1" opacity="0.5"/>
        <text x="62" y="35" class="svg-label small" text-anchor="end">1.0</text>
        <text x="62" y="120" class="svg-label small" text-anchor="end">0.5</text>
        <text x="62" y="205" class="svg-label small" text-anchor="end">0.0</text>
        <text x="70" y="220" class="svg-label small" text-anchor="middle">0</text>
        <text x="185" y="220" class="svg-label small" text-anchor="middle">1</text>
        <text x="300" y="220" class="svg-label small" text-anchor="middle">2</text>
        <text x="415" y="220" class="svg-label small" text-anchor="middle">3</text>
        <text x="530" y="220" class="svg-label small" text-anchor="middle">4</text>
        <text x="300" y="242" class="svg-label" text-anchor="middle">TTC (seconds) - horizon T = 4 s</text>
        <text x="24" y="110" class="svg-label" text-anchor="middle" transform="rotate(-90 24 110)">weight w</text>
        <polyline fill="none" stroke="var(--accent)" stroke-width="2.5"
          points="70,30.8 127.5,68.2 185,97.3 242.5,120.1 300,137.7 357.5,151.4 415,162.3 472.5,170.6 530,177.2"/>
        <circle cx="185" cy="97.3" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <circle cx="300" cy="137.7" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <circle cx="530" cy="177.2" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <text x="196" y="92" class="svg-label strong">0.61</text>
        <text x="310" y="133" class="svg-label strong">0.37</text>
        <text x="512" y="172" class="svg-label strong" text-anchor="end">0.14</text>
      </svg>
</div>

<div class="metrics-fig">
<svg viewBox="0 0 660 232" width="660" height="232" role="img" aria-labelledby="fig-b2-scene-title">
        <title id="fig-b2-scene-title">Bird's-eye view: ego on a two-lane road. An oncoming vehicle closes fast (low time-to-collision, high weight); a parked car beyond the horizon reach can never be met (infinite time-to-collision, weight zero).</title>
        <text x="330" y="24" class="svg-label strong" text-anchor="middle" fill="var(--accent-text)">weight follows collision TTC - not distance</text>
        <!-- road, two lanes -->
        <rect x="16" y="70" width="628" height="104" rx="6" fill="var(--chip-bg)"/>
        <line x1="16" y1="122" x2="644" y2="122" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="14 12" opacity="0.5"/>
        <!-- ego, lower lane, heading right -->
        <rect x="30" y="136" width="46" height="26" rx="4" fill="var(--ego)"/>
        <text x="53" y="184" class="svg-label small" text-anchor="middle">ego -></text>
        <!-- oncoming vehicle, upper lane, heading left toward ego -->
        <rect x="360" y="84" width="44" height="24" rx="4" fill="var(--obj)"/>
        <path d="M 356 96 L 300 96" stroke="var(--danger)" stroke-width="2"/>
        <path d="M 308 90 L 298 96 L 308 102" fill="none" stroke="var(--danger)" stroke-width="2"/>
        <text x="382" y="66" class="svg-label small" text-anchor="middle">oncoming</text>
        <rect x="430" y="82" width="16" height="30" rx="3" fill="var(--code-bg)"/>
        <rect x="430" y="82" width="16" height="18.3" rx="3" fill="var(--accent)"/>
        <text x="438" y="126" class="svg-label small" text-anchor="middle">TTC~1 s * w 0.61</text>
        <!-- parked car, same lane, beyond the horizon reach -->
        <line x1="470" y1="70" x2="470" y2="174" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 5" opacity="0.7"/>
        <text x="470" y="62" class="svg-label small" text-anchor="middle">horizon reach</text>
        <rect x="520" y="136" width="44" height="26" rx="4" fill="var(--obj)"/>
        <text x="542" y="184" class="svg-label small" text-anchor="middle">parked, 70 m ahead</text>
        <rect x="590" y="136" width="16" height="30" rx="3" fill="var(--code-bg)"/>
        <text x="598" y="182" class="svg-label small" text-anchor="middle">TTC inf * w 0</text>
      </svg>
</div>

### Calibration error

`CalibrationError` bins predictions by score and measures the gap between the mean score and the
empirical precision in each bin. Reported pooled and macro-averaged per class, so a dominant
class cannot hide a badly calibrated rare one.

<div class="metrics-fig">
<svg viewBox="0 0 480 300" width="480" height="300" role="img" aria-labelledby="fig-e1-det-title">
        <title id="fig-e1-det-title">Reliability diagram: the diagonal is perfect calibration; bars below it show an overconfident model, and the gap between bar and diagonal is the calibration error.</title>
        <line x1="60" y1="20" x2="60" y2="250" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="250" x2="440" y2="250" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="250" x2="440" y2="20" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 5"/>
        <text x="430" y="38" class="svg-label small" text-anchor="end">perfect calibration</text>
        <rect x="130" y="210" width="34" height="40" fill="var(--accent)" opacity="0.7"/>
        <rect x="206" y="176" width="34" height="74" fill="var(--accent)" opacity="0.7"/>
        <rect x="282" y="150" width="34" height="100" fill="var(--accent)" opacity="0.7"/>
        <rect x="358" y="120" width="34" height="130" fill="var(--accent)" opacity="0.7"/>
        <line x1="147" y1="210" x2="147" y2="197" stroke="var(--danger)" stroke-width="2"/>
        <line x1="299" y1="150" x2="299" y2="105" stroke="var(--danger)" stroke-width="2"/>
        <text x="250" y="278" class="svg-label" text-anchor="middle">confidence (detection score) -></text>
        <text x="26" y="140" class="svg-label" text-anchor="middle" transform="rotate(-90 26 140)">precision</text>
        <text x="315" y="74" class="svg-label strong" fill="var(--danger)" text-anchor="middle">gap = |acc - conf|</text>
      </svg>
</div>

### Confident-error rate

`ConfidentErrorRate` reports, over the false positives, the fraction the model was confident
about. A high-score phantom is what triggers a hard brake, so this is the usability release
blocker. The missed-object axis has no score to read and belongs to the critical FN curve.

<div class="metrics-fig">
<svg viewBox="0 0 420 280" width="420" height="280" role="img" aria-labelledby="fig-e3-det-title">
        <title id="fig-e3-det-title">A two-by-two of correctness versus confidence; the confident-and-wrong quadrant is the dangerous one this metric measures.</title>
        <line x1="60" y1="30" x2="60" y2="230" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="230" x2="380" y2="230" stroke="var(--line)" stroke-width="1.5"/>
        <rect x="60" y="130" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="220" y="130" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="60" y="30" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="220" y="30" width="160" height="100" fill="var(--danger)" opacity="0.22"/>
        <text x="140" y="185" class="svg-label small" text-anchor="middle">uncertain &amp; correct</text>
        <text x="300" y="185" class="svg-label small" text-anchor="middle">confident &amp; correct</text>
        <text x="140" y="85" class="svg-label small" text-anchor="middle">uncertain &amp; wrong</text>
        <text x="300" y="80" class="svg-label strong" text-anchor="middle" fill="var(--danger)">confident</text>
        <text x="300" y="96" class="svg-label strong" text-anchor="middle" fill="var(--danger)">&amp; wrong</text>
        <text x="220" y="256" class="svg-label" text-anchor="middle">confidence -></text>
        <text x="26" y="130" class="svg-label" text-anchor="middle" transform="rotate(-90 26 130)">wrong <- -> correct</text>
      </svg>
</div>

### Confusion matrix

`ConfusionMatrix` pairs predictions and ground truth with class-agnostic matching and counts the
label of each matched pair, so a car predicted where a truck stands lands off the diagonal. It is
the label-confusion view among detections that did match, not a recall metric.

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-dcm-title">
  <title id="fig-dcm-title">A predicted car box matched onto a ground-truth truck votes one count into the off-diagonal truck-as-car cell of the class confusion matrix.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Matched pairs vote a confusion cell</text>
  <rect x="50" y="104" width="200" height="60" rx="4" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <text x="150" y="186" class="svg-label small" text-anchor="middle">ground truth: truck</text>
  <rect x="70" y="112" width="110" height="44" rx="4" fill="var(--obj)" opacity="0.13"/>
  <rect x="70" y="112" width="110" height="44" rx="4" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <text x="125" y="96" class="svg-label small" fill="var(--obj)" text-anchor="middle">predicted: car</text>
  <line x1="270" y1="134" x2="392" y2="140" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
  <polygon points="391,134 404,142 393,148" fill="var(--muted)"/>
  <text x="512" y="52" class="svg-label small" text-anchor="middle">predicted class</text>
  <text x="464" y="70" class="svg-label small" text-anchor="middle">car</text>
  <text x="512" y="70" class="svg-label small" text-anchor="middle">truck</text>
  <text x="560" y="70" class="svg-label small" text-anchor="middle">bus</text>
  <rect x="440" y="76" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <rect x="488" y="76" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="536" y="76" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="440" y="124" width="48" height="48" fill="var(--danger)" opacity="0.22" stroke="var(--danger)"/>
  <rect x="488" y="124" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <rect x="536" y="124" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="440" y="172" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="488" y="172" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="536" y="172" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <text x="464" y="153" class="svg-label strong" text-anchor="middle">+1</text>
  <text x="432" y="104" class="svg-label small" text-anchor="end">car</text>
  <text x="432" y="152" class="svg-label small" text-anchor="end">truck</text>
  <text x="432" y="200" class="svg-label small" text-anchor="end">bus</text>
  <text x="150" y="216" class="svg-label small" text-anchor="middle">unmatched boxes are dropped</text>
</svg>
</div>

### Frame and box counts

`FrameCount` reports how many frames the other metrics scored, as `num_frames`. A region-filtered
component counts only the frames its filter covered, so a slice reported over fewer scenes than the
whole-scene metrics shows it next to its scores. Range clipping removes boxes, never frames, so the
component declares itself `range_invariant` and the suite reports it once per slice instead of once
per range window. The segmentation suites ship the same component under
`autoware_ml.metrics.segmentation3d.frame_count`, reading the frame count every suite keeps in its
base class: one whole-scene counter, and the coverage counter for each filter slice.

`BoxCounts` reports how many ground-truth and predicted boxes the other metrics scored, in total
and per class. The ground truth is already filtered by the minimum point count and the class range
of the suite, and both sides are clipped to the evaluated range, so a change of the eval filters
shows up in the counts next to the scores.

### Occlusion-aware recall split

Not a component but a suite pattern: with per-box point counts (`gt_num_points`) in the eval
output, a box with zero points is occluded. Two extra suites under distinct prefixes, one keeping visible boxes
and one keeping everything, differ exactly by the occlusion effect on recall.

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-occl-title">
  <title id="fig-occl-title">Bird's-eye scene: a ground-truth box behind an occluder receives no sensor returns and is occluded, a box outside the shadow collects hits and is visible.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">A box behind an occluder returns no points</text>
  <text x="30" y="64" class="svg-label small">visible suite keeps hit boxes, the overall suite keeps all,</text>
  <text x="30" y="80" class="svg-label small">the recall gap between them is the occlusion effect</text>
  <polygon points="180,118 640,48 640,230 180,150" fill="var(--muted)" opacity="0.12"/>
  <rect x="36" y="118" width="46" height="30" rx="4" fill="var(--ego)"/>
  <text x="59" y="166" class="svg-label small" text-anchor="middle">ego</text>
  <rect x="180" y="118" width="90" height="32" fill="var(--ink2)" opacity="0.25"/>
  <rect x="180" y="118" width="90" height="32" fill="none" stroke="var(--ink2)"/>
  <text x="225" y="110" class="svg-label small" text-anchor="middle">occluder</text>
  <rect x="480" y="116" width="60" height="36" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <text x="510" y="172" class="svg-label small" text-anchor="middle">0 points -&gt; occluded</text>
  <rect x="300" y="178" width="60" height="36" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <circle cx="300" cy="184" r="2.5" fill="var(--accent)"/>
  <circle cx="300" cy="192" r="2.5" fill="var(--accent)"/>
  <circle cx="300" cy="200" r="2.5" fill="var(--accent)"/>
  <circle cx="300" cy="208" r="2.5" fill="var(--accent)"/>
  <text x="330" y="228" class="svg-label small" text-anchor="middle">hits -&gt; visible</text>
</svg>
</div>

### Boxes below the point filter

A suite with `min_num_points` ignores the ground truth boxes in range with fewer lidar points. An ignored box counts neither as a true positive nor as a missed box, and a prediction that claims it counts neither as a true nor as a false positive, so a temporal model that keeps an occluded object it saw before is not penalised. Every matching runs in score order at its own threshold and in the match cost of the suite: a prediction first claims its nearest unclaimed counted box of its class, or of its group in a grouped suite. Only a prediction left without one claims its nearest unclaimed ignored box within the same threshold, one prediction per box, so a duplicate on an occluded box stays a false positive and a prediction a counted box can match is never left out. `num_preds` counts every prediction, the ignored ones included. A suite without `min_num_points` ignores no box.

### Boxes a stream has not observed

A temporal model only knows the objects it has seen in its stream, so a detection suite with `min_observed_points` and the tracking metrics count an object only from the first frame of its stream in which its box holds that many lidar points, and ignore it before, the same way as the boxes below the point filter. A batch position of the streaming datamodule serves the frames of one scene after the other in time order, and the sampler can split a scene between two positions, where the model starts a new stream with a fresh memory. A stream is therefore the run of frames one position serves of one scene: the suite follows every batch position and starts over when its scene changes. It reads the instance id and the point count of every ground truth box and the scene of every frame. The setting matches the `min_observed_points` of a Sparse4D head, which supervises its queries from the same frame on.

### Tracking metrics

`TrackingMetricSuite` scores the tracks of a temporal detector. A tracked box is a prediction with a track id in `instance_ids`, and the ground truth boxes carry the object identity in `gt_instance_ids`. A box with a negative track id is one the model does not track, it leaves the evaluation. The suite groups the scored frames by stream, as above, so a scene split between two batch positions is two streams, orders every stream by the timestamp of its frames, refuses a stream that holds two frames of one timestamp, and matches the tracked boxes from `score_threshold` on to the observed ground truth boxes of their class by BEV center distance up to `match_distance`. The pair of an object in the previous frame of its stream carries over while it stays within that distance, the remaining boxes are matched one to one by the smallest total distance (CLEAR MOT). `TrackingMatcher` gates the boxes of a class in a frame, runs this pairing and decides the ignored box claims below. A tracked box left unmatched that claims an ignored ground truth box of its class, one the stream has not observed yet or one beyond the distance of its class, nearest first and in score order as the detection suites claim, counts as neither a match nor a false positive. A tracked box beyond the distance of its class leaves. A query decodes into one box of its best class, so a track has at most one box per frame, and the suite refuses a frame that gives a track two. A label outside the class list is refused, and so are a component with a filter and range windows, since the suite matches every stream whole and reports no filtered or range slices.

Its `Mota` component reports `mota`, one minus the misses, false positives and ID switches over the ground truth boxes, with `motp`, `recall`, `precision`, `id_switches`, `fragmentations`, `id_switches_per_gt_track` and `num_gt`, and `mota_<class>`, `motp_<class>` and `id_switches_<class>` for every class with ground truth. `motp` is the mean BEV center distance of the matches in meters, so lower is better, unlike `mota`. It averages over every match, so a class with many matches weighs more than one with few, and it is NaN without a match, which a class with ground truth can be. An ID switch is a match whose track differs from the last track of its object, a fragmentation is a match of an object that was matched before but not in its previous frame. `mota_best` is the best MOTA over `score_threshold` and the `sweep_score_thresholds`, with its threshold in `mota_best_score_threshold` (NaN without ground truth), so it does not depend on the score calibration.

Its `Idf1` component reports `idf1`, `idp` and `idr`, and `idf1_<class>` for every class with ground truth. Where CLEAR MOT pairs the boxes frame by frame, IDF1 pairs the objects and the tracks of a class one to one over a whole stream, with the largest number of frames in which a box of the object and a box of the track lie within `match_distance`. Those boxes are the identity matches. `idr` is their share of the ground truth boxes, `idp` their share of the tracked boxes and `idf1` the harmonic mean of both, twice the matches over the ground truth boxes plus the tracked boxes. A track that follows one object from its first frame to its last scores 1, and an object split between two tracks keeps the longer one, so IDF1 falls with the time an object spends on a wrong track, where an ID switch counts once however long the wrong track lasts. A tracked box that is no identity match is a false positive, unless `Mota` leaves it out: the CLEAR MOT match of its frame gives it no ground truth box and it claims an ignored box, as above. A box on a counted object under another track than the paired one therefore stays a false positive next to an ignored box. The metrics read the tracked boxes from `score_threshold` on and are NaN where the count they divide by is zero, so `idf1` is 0 for tracks without ground truth and NaN without any box.

Its `Hota` component reports `hota`, `deta`, `assa`, `detre`, `detpr`, `assre`, `asspr` and `loca`, and `hota_<class>` for every class with ground truth. The similarity of a ground truth and a tracked box is one minus their BEV center distance over `match_distance`, 1 at no distance and 0 from `match_distance` on. At a localization threshold a pair of boxes matches from that similarity on, where a similarity up to 1e-4 below a threshold reaches it, and every metric but `loca` is the mean over the thresholds 0.05 to 0.95 in steps of 0.05, so with a `match_distance` of 2 m the matches reach from 1.9 m down to 0.1 m. `deta` is the matches over the ground truth boxes plus the tracked boxes less the matches, `detre` their share of the ground truth boxes and `detpr` their share of the tracked boxes. The association accuracy of a match is the matches of its object and its track over the boxes of either in the stream, `assa` is its mean over the matches, and `assre` and `asspr` take the boxes of the object and of the track alone. `hota` is the geometric mean of `deta` and `assa` at every threshold, so a miss or a false positive and a box on a wrong track cost alike, where MOTA is led by detection and IDF1 by association. MOTA counts an ID switch once however long the wrong track lasts, the association accuracy falls with the time an object spends off its main track. MOTA also matches at `match_distance` alone and leaves the localization to `motp`, where `hota` itself falls with the distance of a track from its object: a track 1 m off at a `match_distance` of 2 m keeps a `mota` of 1 with a `motp` of 1.0 and has a `hota` of 0.526. `loca` is the mean similarity of the matches, averaged over the thresholds with a match. The overall values sum the counts of every class and stream at a threshold, as `Mota` and `Idf1` do, so `hota` is not the mean of `hota_<class>`. A frame pairs the boxes of a class one to one with the largest total similarity, each weighed by the share of their frames in which the object and the track lie near each other over the stream, so a track keeps its object where another box lies nearer. A tracked box `Mota` leaves out, as above, is paired as any other box, so the pairing is that of the stream without its ignored boxes: it can give a left out box the object that CLEAR MOT carried over to another track. At a threshold where the box has no match it counts as neither a false positive nor a box of its track. A frame has one pairing for every threshold, so where a left out box gets the object, the object is a miss at the thresholds above the similarity of the two and the box CLEAR MOT paired with it is a false positive there, where `Mota` counts a match. The metrics read the tracked boxes from `score_threshold` on and are NaN where the count they divide by is zero. The association metrics are 0 at a threshold without a match.

#### How the tracking metrics match

Every tracking metric starts from the same gate of a class in a frame: the BEV center distance of
every ground truth and tracked box pair, and the pairs within `match_distance`. The metrics differ
in what they pair, over which frames, and by what they choose among the pairs within reach:

```mermaid
flowchart TD
    frame["Frame of a stream<br/>tracked boxes from score_threshold on"]
    gate["Gate, per class and frame<br/>distance, pairs within reach, similarity"]
    clear["CLEAR MOT match, frame by frame<br/>previous pair first, then smallest total distance"]
    ignored["Unpaired tracked boxes claim ignored boxes<br/>greedy in score order, as in detection"]
    identity["One pairing per stream, object to track<br/>most frames with both boxes within reach"]
    alignment["One pairing per frame, box to box<br/>largest total of similarity times alignment"]
    mota["Mota<br/>counts the pairs of every frame"]
    idf1["Idf1<br/>counts the boxes within reach of a paired object and track"]
    hota["Hota<br/>counts the pairs at every similarity threshold they reach"]

    frame --> gate --> clear --> ignored
    clear --> mota
    gate --> identity --> idf1
    gate --> alignment --> hota
    ignored --> mota
    ignored --> idf1
    ignored --> hota
```

| Metric | Pairs            | Looks at                     | Chooses by                          |
| ------ | ---------------- | ---------------------------- | ----------------------------------- |
| `Mota` | boxes, per frame | the frame and the one before | previous pair, then total distance  |
| `Idf1` | object and track | the whole stream             | most frames within reach            |
| `Hota` | boxes, per frame | the whole stream             | total of similarity times alignment |

- **`Mota`** - An object keeps the track of the previous frame while it stays within reach, even
  where another tracked box lies nearer. The pairs of a frame depend on no later frame.
- **`Idf1`** - Every object gets at most one track for the whole stream. A box on another track
  is a miss and that tracked box a false positive, however near the two lie.
- **`Hota`** - The alignment of an object and a track is what they share over the stream, so a
  track keeps its object where another box lies nearer. A frame has one pairing, and a pair
  matches at the localization thresholds its similarity reaches.

All three leave out the tracked boxes that claim an ignored box after the CLEAR MOT match, so a
box is left out of all of them or of none. `Mota` and `Idf1` match at `match_distance` alone,
`Hota` at 19 similarity thresholds within it.

How the matching differs from [the detection metrics](#how-the-detection-metrics-match):

| Matching      | Detection                              | Tracking                            |
| ------------- | -------------------------------------- | ----------------------------------- |
| Assignment    | greedy, the highest score claims first | one to one with the best total      |
| Score         | orders the claims of every prediction  | keeps the boxes from a threshold on |
| Identity      | none                                   | track ids and instance ids          |
| Frames        | each on its own                        | in time order, per stream           |
| Cost          | center or corner distance              | center distance                     |
| Thresholds    | several distances, a match for each    | one match distance                  |
| Classes       | per class or class agnostic            | per class                           |
| Ignored boxes | claimed after the counted boxes        | claimed after the CLEAR MOT match   |

## Segmentation metrics

### IoU, accuracy, precision / recall / F1

`IoU`, `Accuracy`, and `PrecisionRecallF1` read the accumulated confusion matrix and report per
class and macro-averaged values. IoU is the headline metric that also runs at validation.

<div class="metrics-fig">
<svg viewBox="0 0 660 230" width="660" height="230" role="img" aria-labelledby="fig-siou-title">
  <title id="fig-siou-title">The point sets of one class as two overlapping regions: points in both are true positives, predicted-only points are false positives, ground-truth-only points are false negatives.</title>
  <rect x="8" y="8" width="644" height="214" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Point sets of one class</text>
  <text x="200" y="56" class="svg-label small" text-anchor="middle">ground truth region</text>
  <rect x="120" y="64" width="230" height="110" rx="18" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="215" y="88" width="230" height="104" rx="18" fill="var(--obj)" opacity="0.07"/>
  <rect x="215" y="88" width="230" height="104" rx="18" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <text x="400" y="82" class="svg-label small" fill="var(--obj)" text-anchor="middle">prediction</text>
  <circle cx="140" cy="84" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="164" cy="110" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="188" cy="84" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="140" cy="136" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="188" cy="136" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="164" cy="160" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="240" cy="102" r="3" fill="var(--accent)"/>
  <circle cx="264" cy="126" r="3" fill="var(--accent)"/>
  <circle cx="288" cy="102" r="3" fill="var(--accent)"/>
  <circle cx="312" cy="126" r="3" fill="var(--accent)"/>
  <circle cx="336" cy="102" r="3" fill="var(--accent)"/>
  <circle cx="240" cy="150" r="3" fill="var(--accent)"/>
  <circle cx="288" cy="150" r="3" fill="var(--accent)"/>
  <circle cx="336" cy="150" r="3" fill="var(--accent)"/>
  <circle cx="376" cy="112" r="3" fill="var(--obj)"/>
  <circle cx="400" cy="140" r="3" fill="var(--obj)"/>
  <circle cx="424" cy="112" r="3" fill="var(--obj)"/>
  <circle cx="400" cy="168" r="3" fill="var(--obj)"/>
  <text x="164" y="196" class="svg-label small" text-anchor="middle">missed (FN)</text>
  <text x="288" y="212" class="svg-label small" fill="var(--accent-text)" text-anchor="middle">correct (TP)</text>
  <text x="400" y="212" class="svg-label small" fill="var(--obj)" text-anchor="middle">spurious (FP)</text>
  <text x="470" y="112" class="svg-label small">IoU = TP / (TP + FP + FN)</text>
  <text x="470" y="138" class="svg-label small">precision = TP / (TP + FP)</text>
  <text x="470" y="164" class="svg-label small">recall = TP / (TP + FN)</text>
</svg>
</div>

### Confusion matrix

`ConfusionMatrix` emits the accumulated point confusion counts, rows true class, columns
predicted class. In a grouped suite the matrix is already folded onto the behaviour groups.

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-scm-title">
  <title id="fig-scm-title">Walkway points predicted as road vote into the off-diagonal walkway-as-road cell of the point confusion matrix.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Every point votes a confusion cell</text>
  <rect x="30" y="90" width="330" height="76" rx="8" fill="var(--chip-bg)" stroke="var(--line)"/>
  <text x="90" y="82" class="svg-label small" text-anchor="middle">road</text>
  <rect x="150" y="90" width="90" height="76" fill="var(--surface)" stroke="var(--line)"/>
  <text x="195" y="82" class="svg-label small" text-anchor="middle">walkway</text>
  <circle cx="60" cy="112" r="3" fill="var(--accent)"/>
  <circle cx="86" cy="142" r="3" fill="var(--accent)"/>
  <circle cx="112" cy="120" r="3" fill="var(--accent)"/>
  <circle cx="130" cy="150" r="3" fill="var(--accent)"/>
  <circle cx="264" cy="112" r="3" fill="var(--accent)"/>
  <circle cx="292" cy="146" r="3" fill="var(--accent)"/>
  <circle cx="322" cy="118" r="3" fill="var(--accent)"/>
  <circle cx="168" cy="114" r="3" fill="var(--obj)"/>
  <circle cx="192" cy="140" r="3" fill="var(--obj)"/>
  <circle cx="214" cy="112" r="3" fill="var(--obj)"/>
  <circle cx="180" cy="154" r="3" fill="var(--obj)"/>
  <circle cx="222" cy="146" r="3" fill="var(--obj)"/>
  <text x="195" y="186" class="svg-label small" fill="var(--obj)" text-anchor="middle">walkway points predicted as road</text>
  <line x1="368" y1="128" x2="392" y2="140" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
  <polygon points="391,134 404,142 393,148" fill="var(--muted)"/>
  <text x="512" y="52" class="svg-label small" text-anchor="middle">predicted class</text>
  <text x="464" y="70" class="svg-label small" text-anchor="middle">road</text>
  <text x="512" y="70" class="svg-label small" text-anchor="middle">walkway</text>
  <text x="560" y="70" class="svg-label small" text-anchor="middle">terrain</text>
  <rect x="440" y="76" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <rect x="488" y="76" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="536" y="76" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="440" y="124" width="48" height="48" fill="var(--danger)" opacity="0.22" stroke="var(--danger)"/>
  <rect x="488" y="124" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <rect x="536" y="124" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="440" y="172" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="488" y="172" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="536" y="172" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <text x="464" y="153" class="svg-label strong" text-anchor="middle">+5</text>
  <text x="432" y="104" class="svg-label small" text-anchor="end">road</text>
  <text x="432" y="152" class="svg-label small" text-anchor="end">walkway</text>
  <text x="432" y="200" class="svg-label small" text-anchor="end">terrain</text>
  <text x="195" y="214" class="svg-label small" text-anchor="middle">grouped suites fold both axes onto behaviour groups</text>
</svg>
</div>

### Error clusters

`ErrorClusters` reports the misclassification rate together with the connected error clusters:
how many contiguous wrong regions exist and how large they are. A hundred scattered wrong points
are noise, the same hundred points in one blob are a phantom obstacle.

<div class="metrics-fig">
<svg viewBox="0 0 660 210" width="660" height="210" role="img" aria-labelledby="fig-d2-title">
        <title id="fig-d2-title">Wrongly-classified points on the drivable surface: every connected group is ringed as one cluster - a lone point and a dense blob each count as a single phantom obstacle, regardless of size.</title>
        <rect x="10" y="50" width="640" height="120" rx="6" fill="var(--accent)" opacity="0.12"/>
        <text x="24" y="72" class="svg-label small">drivable surface</text>
        <rect x="36" y="96" width="44" height="24" rx="4" fill="var(--ego)"/>
        <text x="58" y="140" class="svg-label small" text-anchor="middle">ego</text>
        <!-- lone points: each its own size-1 cluster, ringed -->
        <circle cx="230" cy="100" r="13" fill="none" stroke="var(--danger)" stroke-width="1.5" stroke-dasharray="4 3"/>
        <circle cx="230" cy="100" r="4" fill="var(--obj)"/>
        <circle cx="330" cy="128" r="13" fill="none" stroke="var(--danger)" stroke-width="1.5" stroke-dasharray="4 3"/>
        <circle cx="330" cy="128" r="4" fill="var(--obj)"/>
        <circle cx="420" cy="94" r="13" fill="none" stroke="var(--danger)" stroke-width="1.5" stroke-dasharray="4 3"/>
        <circle cx="420" cy="94" r="4" fill="var(--obj)"/>
        <text x="325" y="196" class="svg-label small" text-anchor="middle">single-point clusters - 1 phantom each</text>
        <!-- dense blob: one cluster -->
        <circle cx="548" cy="106" r="4" fill="var(--obj)"/>
        <circle cx="560" cy="96" r="4" fill="var(--obj)"/>
        <circle cx="572" cy="110" r="4" fill="var(--obj)"/>
        <circle cx="556" cy="118" r="4" fill="var(--obj)"/>
        <circle cx="568" cy="122" r="4" fill="var(--obj)"/>
        <circle cx="578" cy="98" r="4" fill="var(--obj)"/>
        <circle cx="547" cy="94" r="4" fill="var(--obj)"/>
        <circle cx="562" cy="108" r="26" fill="none" stroke="var(--danger)" stroke-width="2" stroke-dasharray="6 4"/>
        <text x="562" y="42" class="svg-label strong" text-anchor="middle">dense cluster - still 1 phantom</text>
      </svg>
</div>

### Neighbourhood-tolerant error rate

`NeighbourhoodTolerantErrorRate` counts a misclassified point as an error only when the model
predicted its true class on no point within a small radius. Point-wise labels are not perfect,
and for driving a handful of flipped points do not matter as long as the right class is present
right there.

<div class="metrics-fig">
<svg viewBox="0 0 660 210" width="660" height="210" role="img" aria-labelledby="fig-d4-title">
        <title id="fig-d4-title">Two misclassified points: one sits beside a point where the model predicted its true class and is forgiven; the other has no correct-class neighbour within the radius and counts as an error.</title>
        <!-- tolerated case -->
        <rect x="16" y="20" width="300" height="170" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="30" y="42" class="svg-label strong">forgiven</text>
        <circle cx="120" cy="110" r="34" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
        <text x="120" y="158" class="svg-label small" text-anchor="middle">radius r</text>
        <circle cx="120" cy="110" r="6" fill="var(--danger)"/>
        <text x="120" y="98" class="svg-label small" text-anchor="middle" fill="var(--danger)">pred A * GT B</text>
        <circle cx="150" cy="122" r="6" fill="var(--accent)"/>
        <circle cx="98" cy="128" r="6" fill="var(--accent)"/>
        <text x="150" y="180" class="svg-label small" text-anchor="middle">neighbour predicted B -> tolerated</text>
        <!-- error case -->
        <rect x="344" y="20" width="300" height="170" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="358" y="42" class="svg-label strong">counts as error</text>
        <circle cx="470" cy="110" r="34" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
        <circle cx="470" cy="110" r="6" fill="var(--danger)"/>
        <text x="470" y="98" class="svg-label small" text-anchor="middle" fill="var(--danger)">pred A * GT B</text>
        <circle cx="508" cy="128" r="6" fill="var(--accent)"/>
        <circle cx="434" cy="132" r="6" fill="var(--accent)"/>
        <text x="490" y="184" class="svg-label small" text-anchor="middle">nearest B is beyond r -> error</text>
      </svg>
</div>

### Small-object partial-detection score

`PartialDetection3DScore` groups segmentation points inside each small-object ground-truth box and
rewards partial hits with a saturating credit: for a pedestrian or a cone, classifying even a few
points correctly is far better than none, which point-averaged mIoU cannot see. A diagnostic
metric of the joint detection plus segmentation suite (`datasets/<dataset>/det3d_seg3d`), whose
`seg3d_frames` carry the detection ground-truth boxes. The detection class catalog marks the
classes it reports with `partial_detection`.

<div class="metrics-fig">
<svg viewBox="0 0 660 210" width="660" height="210" role="img" aria-labelledby="fig-d3-title">
        <title id="fig-d3-title">Left: the saturating credit curve - zero correct points score zero, the first point earns about half, and credit saturates toward one at all points correct. Right: two instances, one with no correct point scoring zero and one with a single correct point scoring about half.</title>
        <!-- curve panel -->
        <rect x="8" y="8" width="310" height="160" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="24" y="32" class="svg-label strong">saturating credit - h = 1</text>
        <line x1="40" y1="40" x2="300" y2="40" stroke="var(--line)" stroke-width="1" opacity="0.6"/>
        <line x1="40" y1="90" x2="300" y2="90" stroke="var(--line)" stroke-width="1" opacity="0.6"/>
        <text x="34" y="44" class="svg-label small" text-anchor="end">1.0</text>
        <text x="34" y="94" class="svg-label small" text-anchor="end">0.5</text>
        <line x1="40" y1="40" x2="40" y2="140" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="40" y1="140" x2="300" y2="140" stroke="var(--line)" stroke-width="1.5"/>
        <polyline fill="none" stroke="var(--accent)" stroke-width="2.5"
          points="40,140 53,87.5 66,70 79,61.3 92,56 105,52.5 118,50 144,46.7 170,44.6 196,43.1 222,42 248,41.2 274,40.5 300,40"/>
        <circle cx="40" cy="140" r="4.5" fill="var(--ink2)"/>
        <circle cx="53" cy="87.5" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <circle cx="300" cy="40" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <text x="52" y="134" class="svg-label small">0 -> 0</text>
        <text x="66" y="82" class="svg-label strong">1 pt -> 0.5</text>
        <text x="300" y="28" class="svg-label small" text-anchor="end">20/20 -> 1.0</text>
        <text x="170" y="158" class="svg-label small" text-anchor="middle">correct points k inside the GT box (n = 20)</text>
        <!-- instance panel -->
        <rect x="342" y="8" width="310" height="160" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="358" y="32" class="svg-label strong">existence is the big step</text>
        <rect x="370" y="52" width="60" height="60" rx="4" fill="none" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="5 4"/>
        <g fill="var(--muted)" opacity="0.55">
          <circle cx="382" cy="62" r="4"/><circle cx="400" cy="58" r="4"/><circle cx="418" cy="64" r="4"/>
          <circle cx="378" cy="80" r="4"/><circle cx="398" cy="78" r="4"/><circle cx="420" cy="82" r="4"/>
          <circle cx="384" cy="100" r="4"/><circle cx="404" cy="96" r="4"/><circle cx="422" cy="102" r="4"/>
        </g>
        <text x="400" y="132" class="svg-label small" text-anchor="middle">0 / 9 -> credit 0.00</text>
        <rect x="500" y="52" width="60" height="60" rx="4" fill="none" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="5 4"/>
        <circle cx="512" cy="64" r="4" fill="var(--accent)"/>
        <g fill="var(--muted)" opacity="0.55">
          <circle cx="530" cy="60" r="4"/><circle cx="548" cy="66" r="4"/>
          <circle cx="508" cy="82" r="4"/><circle cx="528" cy="78" r="4"/><circle cx="550" cy="84" r="4"/>
          <circle cx="514" cy="100" r="4"/><circle cx="534" cy="96" r="4"/><circle cx="552" cy="102" r="4"/>
        </g>
        <text x="530" y="132" class="svg-label small" text-anchor="middle">1 / 9 -> credit ~ 0.56</text>
        <!-- legend -->
        <circle cx="24" cy="192" r="5" fill="var(--accent)"/>
        <text x="36" y="196" class="svg-label small">point classified correctly</text>
        <circle cx="204" cy="192" r="5" fill="var(--muted)" opacity="0.55"/>
        <text x="216" y="196" class="svg-label small">point misclassified</text>
        <text x="644" y="196" class="svg-label small" text-anchor="end">dashed = small-object GT box</text>
      </svg>
</div>

### Calibration error

`CalibrationError` is the expected calibration error over the per-point confidence: a model that
says 90 percent road should be right about 90 percent of the time. Reported overall and
macro-averaged per predicted class.

<div class="metrics-fig">
<svg viewBox="0 0 480 300" width="480" height="300" role="img" aria-labelledby="fig-e1-title">
        <title id="fig-e1-title">Reliability diagram: the diagonal is perfect calibration; bars below it show an overconfident model, and the gap between bar and diagonal is the calibration error.</title>
        <line x1="60" y1="20" x2="60" y2="250" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="250" x2="440" y2="250" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="250" x2="440" y2="20" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 5"/>
        <text x="430" y="38" class="svg-label small" text-anchor="end">perfect calibration</text>
        <rect x="130" y="210" width="34" height="40" fill="var(--accent)" opacity="0.7"/>
        <rect x="206" y="176" width="34" height="74" fill="var(--accent)" opacity="0.7"/>
        <rect x="282" y="150" width="34" height="100" fill="var(--accent)" opacity="0.7"/>
        <rect x="358" y="120" width="34" height="130" fill="var(--accent)" opacity="0.7"/>
        <line x1="147" y1="210" x2="147" y2="197" stroke="var(--danger)" stroke-width="2"/>
        <line x1="299" y1="150" x2="299" y2="105" stroke="var(--danger)" stroke-width="2"/>
        <text x="250" y="278" class="svg-label" text-anchor="middle">confidence (max softmax) -></text>
        <text x="26" y="140" class="svg-label" text-anchor="middle" transform="rotate(-90 26 140)">accuracy</text>
        <text x="315" y="74" class="svg-label strong" fill="var(--danger)" text-anchor="middle">gap = |acc - conf|</text>
      </svg>
</div>

### Uncertainty usefulness

`UncertaintyUsefulness` measures how well the per-point predictive entropy separates correct from
misclassified points, as the AUROC of the binary "is this point wrong" task. 0.5 means the
uncertainty is meaningless, higher means it can flag the model's own mistakes.

<div class="metrics-fig">
<svg viewBox="0 0 520 250" width="520" height="250" role="img" aria-labelledby="fig-e2-title">
        <title id="fig-e2-title">Two entropy distributions: correct points cluster at low entropy and misclassified points at high entropy; the more they separate, the higher the AUROC of entropy as an error detector.</title>
        <line x1="60" y1="190" x2="490" y2="190" stroke="var(--line)" stroke-width="1.5"/>
        <!-- correct points: low-entropy peak (green) -->
        <polygon points="60,190 60,150 81,95 102,62 123,72 144,105 186,150 228,175 270,184 312,187 396,190 480,190"
                 fill="var(--accent)" opacity="0.16"/>
        <polyline points="60,150 81,95 102,62 123,72 144,105 186,150 228,175 270,184 312,187 396,190 480,190"
                  fill="none" stroke="var(--accent)" stroke-width="2"/>
        <!-- misclassified points: high-entropy peak (orange) -->
        <polygon points="144,190 144,185 186,172 228,148 270,120 312,102 354,98 396,112 438,142 480,168 480,190"
                 fill="var(--obj)" opacity="0.16"/>
        <polyline points="144,185 186,172 228,148 270,120 312,102 354,98 396,112 438,142 480,168"
                  fill="none" stroke="var(--obj)" stroke-width="2"/>
        <text x="105" y="50" class="svg-label strong" fill="var(--accent-text)" text-anchor="middle">correct</text>
        <text x="362" y="86" class="svg-label strong" fill="var(--obj)" text-anchor="middle">misclassified</text>
        <text x="250" y="150" class="svg-label small" text-anchor="middle">overlap = confusable</text>
        <text x="275" y="216" class="svg-label" text-anchor="middle">normalized entropy H -></text>
        <text x="60" y="234" class="svg-label small" text-anchor="middle">0</text>
        <text x="480" y="234" class="svg-label small" text-anchor="middle">1</text>
        <text x="26" y="120" class="svg-label" text-anchor="middle" transform="rotate(-90 26 120)">point density</text>
      </svg>
</div>

### Confident-error rate

`ConfidentErrorRate` reports the fraction of misclassified points predicted with high confidence,
measured as low predictive entropy. An error the model is unsure about is recoverable, a
confident error is what hides an obstacle.

<div class="metrics-fig">
<svg viewBox="0 0 420 280" width="420" height="280" role="img" aria-labelledby="fig-e3-title">
        <title id="fig-e3-title">A two-by-two of correctness versus confidence; the confident-and-wrong quadrant is the dangerous one this metric measures.</title>
        <line x1="60" y1="30" x2="60" y2="230" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="230" x2="380" y2="230" stroke="var(--line)" stroke-width="1.5"/>
        <rect x="60" y="130" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="220" y="130" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="60" y="30" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="220" y="30" width="160" height="100" fill="var(--danger)" opacity="0.22"/>
        <text x="140" y="185" class="svg-label small" text-anchor="middle">uncertain &amp; correct</text>
        <text x="300" y="185" class="svg-label small" text-anchor="middle">confident &amp; correct</text>
        <text x="140" y="85" class="svg-label small" text-anchor="middle">uncertain &amp; wrong</text>
        <text x="300" y="80" class="svg-label strong" text-anchor="middle" fill="var(--danger)">confident</text>
        <text x="300" y="96" class="svg-label strong" text-anchor="middle" fill="var(--danger)">&amp; wrong</text>
        <text x="220" y="256" class="svg-label" text-anchor="middle">confidence -></text>
        <text x="26" y="130" class="svg-label" text-anchor="middle" transform="rotate(-90 26 130)">wrong <- -> correct</text>
      </svg>
</div>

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
