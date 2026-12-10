---
icon: lucide/package
---

# Deployment

Autoware-ML exports trained models for production use. The pipeline converts
PyTorch checkpoints to optimized inference formats, one deployable module at a
time, and stamps every exported module with its identity and provenance.

## Deployment Pipeline

```text
Checkpoint (.ckpt) -> ONNX (.onnx) -> graph modifiers -> precision -> metadata stamp -> TensorRT (.engine)
```

Each stage runs per module. The stamp is applied to the final ONNX, so the
shipped file always carries its own metadata.

## Basic Usage

```bash
autoware-ml deploy \
    --config-name <task>/<model>/<config> \
    --weights mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/checkpoints/best.ckpt
```

`--weights` accepts one or more checkpoint paths and is the only way to supply
parameters to the export model. For a single-task export, pass one
checkpoint. For a multi-head export, pass one `--weights` per source
checkpoint (see [Multi-head exports](#multi-head-exports)).

!!! warning
    Pass `--release vMAJOR.MINOR.PATCH` if the model is version controlled.
    Without it the artifacts are stamped `unversioned`, which is fine for
    quick iteration but never for a release build.

This generates one ONNX (`<module>.onnx`) and one TensorRT engine
(`<module>.engine`) per deployable module, for each stage the deploy config
enables. The deploy command also creates a dedicated MLflow run
linked to the source training run and logs exported artifacts there.

You can disable either stage during iteration:

```bash
autoware-ml deploy \
    --config-name <task>/<model>/<config> \
    --weights mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/checkpoints/best.ckpt \
    deploy.tensorrt.enabled=false
```

Deploy writes its outputs into the deploy MLflow run's artifact directory, under
`mlruns/<experiment_group_name>/<experiment_name>/<deploy_run_id>/artifacts/exports/`.
The same run records the resolved config and CLI overrides under `config/`, and a
`run_metadata.json` listing the source checkpoints, so an export can always be traced
back to the training run it came from. A deploy that fails after its run was created
leaves the run marked `FAILED`.

Without MLflow logging (`~logger`), outputs land in the config's `experiment_run_dir`,
`<working_dir>/tasks/<experiment_group_name>/<experiment_name>/<experiment_uid>/`.
The output location is not configurable on its own.

## Export Modules

A model exports one or more deployable modules. Models without a dedicated
export split produce a single module named `end_to_end`.

Artifact files are named after the module. Every exported module has an entry
under `deploy.onnx.modules`: `{}` exports it with the shared `deploy.onnx`
settings, and any key in the entry overrides them. A module without an entry
fails the deploy before the deploy run is created, so a module added to a model
cannot silently export without its `metainfo` or `modify_graph`, and a
misspelled entry shows up as the missing one. Entries of modules the model does
not export are left alone, so a model whose modules depend on its config, as
BEVFusion's on `camera_network`, lists the entries of every variant in one base
config.

## Multi-head exports

Multi-head export models can expose multiple deployable modules from one
configured model. `--weights` can merge checkpoints from independently
trained parts of that model into a single export:

```bash
autoware-ml deploy \
    --config-name multi/ptv3/nuscenes/voxel005_b16_100e_nuscenes_51m \
    --weights mlruns/ptv3_seg3d/NuScenesDataset-base-v1.0.0/nuscenes/voxel005_b16_50e_nuscenes_51m/<run_id>/artifacts/checkpoints/best.ckpt \
    --weights mlruns/ptv3/NuScenesDataset-base-v1.0.0/nuscenes/voxel005_b16_30e_nuscenes_51m/<run_id>/artifacts/checkpoints/best.ckpt
```

Checkpoints are applied in the order they appear on the command line, and
later checkpoints overwrite any keys already set by earlier ones. Each
checkpoint only contributes the state-dict keys that exist on the export
model and match its tensor shapes. Keys missing from the model are skipped.
Keys with a matching name but mismatching shape raise an error immediately.

**Full coverage is enforced.** After all checkpoints are loaded, deploy
verifies that every parameter in the export model has been covered by at
least one of the supplied `--weights`. If any parameter is left
uninitialized, the command fails up front with the list of missing keys
instead of producing an ONNX or engine that contains untrained layers. Add
or replace `--weights` entries until every key is covered.

## ONNX Metadata

Every exported module carries its identity and provenance inside the ONNX
file: producer, git commit of the export, release (encoded into
`model_version` as `major * 10000 + minor * 100 + patch`), the config name,
export date, and the linked deploy run.

Per-module inference parameters come from the deploy config's `metainfo`
block. The pipeline serializes whatever the config declares without
interpreting it:

```yaml
deploy:
  onnx:
    modules:
      <module>:
        metainfo:
          class_names: ${taxonomy.detection3d.class_names}
```

Each `metainfo` value is stamped as one compact JSON document (scalars,
strings, lists and mappings, nested as declared), while the provenance
properties above are plain strings, so a consumer reads a parameter with any
JSON parser. Non-finite floats, values JSON cannot represent, and keys that
collide with the automatically stamped properties fail at export time.

## Configuration

### ONNX Settings

Shared settings live at `deploy.onnx`. Each exported module lists an entry
under `deploy.onnx.modules.<module>`, `{}` to keep the shared settings or the
keys that override them:

```yaml
deploy:
  onnx:
    enabled: true
    dynamo: true
    opset_version: 21
    precision: fp32
    modules:
      end_to_end:
        precision: fp16
```

**Tensor names**: the export spec names the graph inputs and outputs, either
the names the deployment's graphs declare (see
[Model-Owned Export Wrappers](#model-owned-export-wrappers)) or the names a
hand-written spec lists; the export log prints them. A spec names every one of
its inputs and at least one output, or it is refused when built. `deploy.onnx`
carries no `input_names` or `output_names`; an entry fails the deploy before its
MLflow run is created or the model loads. The keys of each module's
`deploy.tensorrt.modules.<module>.input_shapes` are these names. A graph that
exports a head's raw outputs takes the names from the head, as the PTv3
detection head graph takes `TransFusionHead.export_output_names`; no config
chooses them.

**Dynamic axes**: which axes vary between runs is a property of the model, so
the export spec declares them once (`ExportSpec.dynamic_axes`, keyed by its
input and output names) and both exporters derive their arguments from that
declaration. `deploy.onnx` carries no `dynamic_axes` or `dynamic_shapes`; an
entry fails the deploy like a configured name does. The spec refuses an axis of
a tensor it does not name. The deployment settings that do vary, the TensorRT
shape ranges, stay in `deploy.tensorrt.modules.<module>.input_shapes`.

**precision**: `fp32` exports the model unchanged. `fp16` halves the weights and
internal tensors but keeps graph inputs and outputs fp32, so consumers keep their
fp32 buffers either way. Calibrated precisions such as `int8` are out of scope here.

An fp16 export only works if the inference engine honors its dtypes instead of
reassigning them. In Autoware, that means `trt_precision: strongly-typed` on the
node.

**dynamo**: `true` exports through `torch.export`, which gets one `Dim` per
axis name the spec declares over the inputs. Set `dynamo: false` for models
that export through the TorchScript exporter and its ONNX symbolic functions;
it takes the spec's `dynamic_axes` directly.

### TensorRT Settings

```yaml
deploy:
  tensorrt:
    enabled: true
    workspace_size: 8589934592  # 8 GiB
    modules:
      end_to_end:                     # one entry per exported module, keyed like deploy.onnx.modules
        input_shapes:
          input:
            min_shape: [1, 3, 224, 224]
            opt_shape: [1, 3, 256, 256]   # Optimized for this
            max_shape: [1, 3, 512, 512]
```

!!! tip
    TensorRT optimizes most aggressively for `opt_shape`. Set this to your typical inference resolution.

Every dynamic input of a module needs its min / opt / max shapes; a static input
needs none. An entry that names no input of the module, a dynamic input without
shapes, or a table left at the old `deploy.tensorrt.input_shapes` stops the
build with an error naming the key.

When many inputs share a few dynamic axes, give the ranges by axis instead:
`axis_ranges` maps the name of a dynamic axis, as the model's graphs declare it,
to `[min, opt, max]`, under `deploy.tensorrt.modules.<module>` for one module or
under `deploy.tensorrt` for all of them. A dynamic input without an
`input_shapes` entry takes the range of each of its dynamic axes and its other
dimensions from the ONNX file. The value is a mapping, or the `_target_` of a
function that returns one, as in the PTv3 T4 bases.

A graph with custom ops needs the libraries that implement them. List them under
`deploy.tensorrt.plugin_libraries` and the build loads them, in order, before it
parses the ONNX file.

The custom ops of BEVFusion and PTv3 come from `autoware_tensorrt_plugins`, which
the image does not include. Its
[tier4/autoware_tensorrt_plugins](https://github.com/tier4/autoware_tensorrt_plugins)
build splits them into two libraries, which `cmake --install` puts under
`share/autoware_tensorrt_plugins/plugins/` of its prefix:
`libautoware_tensorrt_plugins.so` holds the ops without external dependencies,
`SegmentCSR` among them, and `libautoware_tensorrt_plugins_spconv.so`, which links
spconv, holds the sparse convolutions (`GetIndicePairsImplicitGemm`,
`ImplicitGemm`). A PTv3 deploy lists both, since `ptv3_encoder` also uses
`SegmentCSR`; a lidar-only BEVFusion deploy (`bevfusion_lidar`) needs only the spconv
library:

```yaml
deploy:
  tensorrt:
    plugin_libraries:
      - /path/to/plugins/libautoware_tensorrt_plugins.so
      - /path/to/plugins/libautoware_tensorrt_plugins_spconv.so
```

The
[autoware_universe package](https://github.com/autowarefoundation/autoware_universe/tree/main/perception/autoware_tensorrt_plugins)
builds a single `libautoware_tensorrt_plugins.so` with every op, the sparse
convolutions included; with that build, list only it:
`'deploy.tensorrt.plugin_libraries=[/path/to/libautoware_tensorrt_plugins.so]'`.

An entry is the path of a file, absolute or relative to the working directory. The
deploy checks the list before it builds the model and loads each library in a symbol
scope of its own, the scope the Autoware node loads it in. Do not preload one with
`LD_PRELOAD`: in the global scope, the C++ spconv library linked by the
sparse-convolution library (`libautoware_tensorrt_plugins_spconv.so`, or the single
library of the universe package) breaks the `spconv` Python package.

TensorRT keeps one implementation of each plugin for the life of a process, the first
registered. A library that registers fewer plugins than its `getCreators` reports stops
the deploy with an error naming it. The others were registered before it, by a library
of this list, by an earlier build or engine runner of the same Python process, or by
something outside the list that loaded a plugin library; or the library does not
register its plugins as it loads. The process cannot load that library again, and the
plugins it did register stay registered, so restart the process with the corrected
list. Each plugin may be provided by one listed library only: do not list, for example,
the single library of the universe package next to the libraries of the split build.
The check has two limits. A library for which no `getCreators` is found loads with a
warning and is not checked. A plugin library that links another plugin library is not
supported: the linked library's `getCreators` is read as its own.

Engines are always built strongly typed: the builder uses exactly the precisions
the ONNX carries and never picks its own. Choose the engine's numerics with
`deploy.onnx.precision`.

## Model-Owned Export Wrappers

Export logic stays inside the model. A model declares its deployment with two
methods:

- `deployment_graphs()` returns one `DeploymentGraph` per exported computation
  graph (one ONNX file and one TensorRT engine each): its name, its export-ready
  module, the tensor names it takes and returns, and its dynamic axes.
- `deployment_forward(multi_task_batch_inputs, executors, device)` is the
  PyTorch code between the graphs. It takes the preprocessed batch `forward()`
  takes, runs each graph as `executors[name].run(input_name=tensor)`, creates its
  own tensors on `device` and returns the model outputs by name.

```python
def deployment_graphs(self):
    return (
        DeploymentGraph("encoder", module=self.encoder, input_names=("features",),
                        output_names=("encoded",),
                        onnx_dynamic_axes={"features": {0: "num_points"}, "encoded": {0: "num_points"}}),
        DeploymentGraph("head", module=self.head, input_names=("bev",), output_names=("heatmap", "reg")),
    )

def deployment_forward(self, multi_task_batch_inputs, executors, device):
    encoded = executors["encoder"].run(features=self.featurize(multi_task_batch_inputs))["encoded"]
    return executors["head"].run(bev=self.scatter(encoded).to(device))
```

`build_export_specs()` runs `deployment_forward()` once and returns one export
spec per graph, traced on a copy of the tensors the function passed it. The
model has to be in eval mode: a submodule left in training mode is refused,
since tracing it would update its BatchNorm running statistics. The rules the
run enforces:

- Every declared graph runs exactly once: one graph is one engine with one
  optimization profile, traced on the inputs of that run. A sub-network the model
  applies several times in one inference (once per camera, say) is one graph run
  once on the batched inputs, as BEVFusion's image backbone takes every camera
  at once.
- A graph's module returns its outputs as a tensor, a tuple in `output_names`
  order, or a mapping with the keys in that order.
- A `DeploymentGraph` module is export-ready as declared (the live submodule or
  the copy its `prepare_for_export()` makes); the framework switches it to eval
  mode for the export and changes nothing else, and declares the graphs again
  after replacing a module.

Each model keeps a graph in an export module, a subclass of `ExportModule`
(`PTv3EncoderExportModule`, `CenterPointVoxelEncoderExportModule`,
`BEVFusionLidarExportModule`, ...): it takes the model's modules, makes the
export copies it needs, runs the graph in `forward()` and declares it in
`build_deployment_graph()`, so the graph's name, tensor names and dynamic axes
live next to the code they describe.
`deployment_graphs()` only collects the graphs these modules build.

`forward()` and `deployment_forward()` compose the same modules twice, and
nothing but a test keeps the two equal: every model that declares graphs runs
`assert_deployment_reproduces_forward()` (in
`autoware_ml/deployment/tests/deployment_assertions.py`) on one batch in its
tests, comparing every model output.

A model whose deployed inference continues the previous run, as a streaming
model does with its memory, keeps that state itself and overrides
`reset_deployment_state()` to drop it. The runs of one sequence follow each
other on one backend; whoever runs a sequence calls
`deployment_declaration().reset()` before its first run, and
`build_export_specs()` resets before and after its tracing run. For a model
that keeps no state the reset does nothing.

A model whose export is scored on ground truth (see
[Evaluating the Export](#evaluating-the-export)) also implements
`build_deployed_eval_output(multi_task_batch_inputs, outputs)`. It maps the
model outputs `deployment_forward()` returned to the eval output
`build_eval_output()` gives for `forward()`, with the PyTorch post-processing
the deployed outputs still need. CenterPoint, the PTv3 models and lidar-only
BEVFusion implement it.

A model that declares no graphs keeps the hand-written path: it overrides
`build_export_spec()` and returns one `end_to_end` export module plus example
tensor inputs, or `build_export_specs()` with one spec per graph, as camera-lidar
BEVFusion and StreamPETR do. Export treats these specs as it treats the derived
ones. The path is kept until TransFusion, FRNet, CalibrationStatus and
camera-lidar BEVFusion declare `deployment_graphs()` (see the TODO in
`ModuleBaseModel`).

## Running the Deployed Function

A declared deployment runs after export, with each graph on its TensorRT engine.
`TensorRTDeploymentRunner` (`autoware_ml/deployment/backends/tensorrt_deployment_runner.py`)
loads `<artifacts_dir>/<graph>.engine` once per graph and runs the model's
`deployment_forward()` on them, with torch CUDA tensors as the engine buffers.
The function, the PyTorch code between the graphs, runs as it does in
`run_deployment_in_torch()`, which runs each graph's module instead and gives
the outputs to compare against.

```python
from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)

runner = TensorRTDeploymentRunner(
    model.deployment_declaration(), exports_dir, "cuda",
    plugin_libraries=[  # the libraries the engines were built with
        "<plugins_dir>/libautoware_tensorrt_plugins.so",
        "<plugins_dir>/libautoware_tensorrt_plugins_spconv.so",
    ],
)
outputs = runner.run(batch)  # the model outputs by name
```

The engine's tensor names are the graph's declared `input_names` and
`output_names`, so an engine built elsewhere (with `trtexec` from the exported
ONNX, say) loads the same way; `plugin_libraries` lists the plugin libraries it
was built with. The [verification](#verifying-the-export) and the
[evaluation](#evaluating-the-export) of the deploy command run the engines with
this runner.

## Optional Graph Modification

Post-export ONNX graph modification is still available as a fallback, shared
across modules or per module:

```yaml
deploy:
  onnx:
    modules:
      <module>:
        modify_graph:
          _target_: my_module.OnnxGraphModifier
          # modifier-specific parameters
```

Use for operator replacement, shape inference fixes, or custom plugin insertion.
Modifiers run before the precision conversion and the metadata stamp, so the
shipped file reflects them.

## Verifying the Export

An export produces engines; it does not show that they compute what the model
computes. A model that declares its deployment graphs can check that in a step
of the deploy that runs after the export and before the evaluation, disabled by
default:

```yaml
deploy:
  tensorrt:
    enabled: true
  verification:
    enabled: true
    tolerance: 0.01
    mismatch_tolerance: 0.0
    num_batches: 1
```

The step runs the model's `deployment_forward()` in PyTorch on each of the first
`num_batches` prediction batches and keeps what each graph was passed and
returned. Each engine then runs alone on the inputs its module was passed, and
its outputs are compared with the module's by name. A difference is therefore
the graph's own, not one an earlier engine passed on to it. A float output passes
when every element agrees within the absolute `tolerance`. An integer or boolean
output (labels, indices, masks) has to match exactly; `mismatch_tolerance` lets
that share of its elements differ, for labels that flip where two scores tie
within the noise of a backend. A NaN, a shape mismatch and an output whose dtype
changes kind (float against integer) fail. A failed output fails the deploy,
after the artifacts are written, with one log line per output
(`batch 0: <graph>/<output> ...`). The engines are loaded with the plugin
libraries the build loaded, `deploy.tensorrt.plugin_libraries`.

A graph output can be compared otherwise under
`deploy.verification.outputs.<graph>.<output>`; outputs without a rule take the
section's values:

```yaml
deploy:
  verification:
    outputs:
      ptv3_seg3d_head:
        pred_labels:
          mismatch_tolerance: 0.001
      ptv3_det3d_head:
        dense_heatmap:
          activation: sigmoid
          tolerance: 0.03
        query_labels:
          skip: true
```

- `tolerance` and `mismatch_tolerance` replace the section's for this output.
- `activation: sigmoid` compares a float output after the sigmoid, for logits
  whose scores are what the model uses: an fp16 error grows with the size of a
  logit, and is largest where the score is near 0 anyway.
- `skip: true` leaves the output out, for one whose elements two backends may
  give in another order.

A rule must name a declared graph and one of its outputs, and an activation a
float output; anything else stops the step before it compares.

What cannot work stops the deploy before the MLflow run exists: an unknown key
under `deploy.verification`, an infinite tolerance and the step enabled with
`deploy.tensorrt` disabled when the config is read, and a model without
`deployment_graphs()` once the model is built.

TensorRT builds fp32 engines with TF32, as Autoware's builder does, so an fp32
engine differs from PyTorch by more than rounding, and an fp16 engine more again.
The default tolerance is a starting point, not a bound that holds for every fp32
model: set one measured on the model. The step shows that the engines compute
what the graphs compute; whether the difference moves the results is for the
[evaluation](#evaluating-the-export) to tell.

The comparison is by position. A graph that selects proposals with a top-k
inside the export (the TransFusion head of BEVFusion and PTv3 detection,
`torch.topk(..., sorted=False)`) returns them in the order each backend's top-k
chooses, so its proposal outputs differ element-wise even where every proposal
agrees. `deploy.verification.proposals.<graph>` pairs the proposals of the two
runs first:

```yaml
deploy:
  verification:
    proposals:
      bevfusion_lidar:
        labels: label_pred
        scores: score
        centers: bbox_pred
        center_rows: [0, 1]
        max_center_distance: 0.05
        min_score: 0.1
```

- Two proposals pair when they have the same label and their centres are at
  most `max_center_distance` apart, in the units of the `centers` output.
  `center_rows` picks the rows of `centers` that hold the centre; all of them
  when it is left out.
- `outputs` lists the graph's other proposal outputs.
- A proposal that scores at least `min_score` in either run has to pair, or the
  step fails. Two proposals that both score less are not compared: at the border
  of the top-k, two backends may select different low-scoring proposals.
- The paired outputs are then compared element-wise under their rules in
  `deploy.verification.outputs`. The pairing logs one line per batch,
  `<graph>/proposals`, with the share of the proposals that found no partner.
- A pairing must name a declared graph and its outputs.

The PTv3 T4 bases skip the proposal outputs and compare the dense heatmap the
proposals are selected from (see [PTv3 Deployment](../models/ptv3.md#deployment)).
The BEVFusion T4 lidar base pairs the proposals of its only graph (see
[BEVFusion Deployment](../models/bevfusion.md#deployment)).

## Evaluating the Export

The verification compares raw outputs on a few batches. The evaluation scores the
export on ground truth: it runs the model's `deployment_forward()` over a split
in PyTorch and on the TensorRT engines and reports the metrics and the latency
of both. It is the last step of the deploy, after the verification, and disabled
by default:

```yaml
deploy:
  tensorrt:
    enabled: true
  evaluation:
    enabled: true
    split: test        # or val
    num_samples: -1    # the whole split; a positive number for a quick check
    num_warmup: 2
    cpu_threads: 1
```

The split is run once per backend: first with every graph on its PyTorch
module, then with every graph on its engine, each pass from a deployment reset
after its warm-up runs. A model that keeps a state between frames is so scored
on its own sequence, and the split is loaded twice. The model maps the
outputs of both passes to its eval output in `build_deployed_eval_output()`, and
copies of its own metric suites score them, so the two results differ only by
what ran the graphs. The split is loaded one sample per batch, not at the batch
size of its dataloader settings, as the deployed functions and the Autoware nodes
run. The engines are loaded with the plugin libraries the build loaded,
`deploy.tensorrt.plugin_libraries`.

The evaluation runs the exported TensorRT engines on autoware-ml's preprocessing
and scores them with the model's own Python post-processing, the same decoding as
the PyTorch result. It measures how far the engines move the metrics, not what
the Autoware nodes output: the nodes apply their own thresholds, NMS, class
remapping and label mapping.

The latency is the wall time of one whole run of `deployment_forward()`, the
graphs and the PyTorch code between them, without the preprocessing and the
metrics; there is no time per graph. The first batch is run `num_warmup` times
on each backend before it is timed. `cpu_threads` caps the PyTorch, BLAS and
OpenMP thread pools during the evaluation: an engine that synchronizes on the
host (sparse plugins, for example) waits on its host thread, and idle BLAS
workers that busy-wait on the same cores inflate its latency. Set it to 0 to keep
the pools as they are.

The log ends with the headline metrics of the suites (`mAP` and
`map_based_nds` for detection, `mIoU` and `fwIoU` for segmentation, in every
range window, filter and view) and the mean latency, one column per backend; a
metric without a value on either backend is left out. Every metric is logged to
the deploy run as `{split}/{backend}/{suite}/{metric}`, for example
`test/tensorrt/det3d/mAP_0m_121m`, with `pytorch` or `tensorrt` as the backend,
and the mean latency as `latency/{backend}/run_mean_ms`. `evaluation.json`, next
to the exports, holds the same metric names, the latency statistics of both
backends and the settings the scores depend on: the warm-up runs, the thread
cap, the GPU and the TensorRT version.

The config is checked before the MLflow run exists: an unknown key under
`deploy.evaluation`, a limit of zero samples, the step enabled with
`deploy.tensorrt` disabled, a model without `deployment_graphs()` or without
`build_deployed_eval_output()`, a model without a metric suite for the split,
and a split without dataloader settings or without a dataset source each stop
the deploy.

## Overriding at Runtime

Override deployment settings from CLI:

```bash
autoware-ml deploy \
    --config-name <task>/<model>/<config> \
    --weights mlruns/<experiment_group_name>/<experiment_name>/<run_id>/artifacts/checkpoints/best.ckpt \
    deploy.tensorrt.modules.end_to_end.input_shapes.input.opt_shape=[1,3,256,256] \
    deploy.tensorrt.workspace_size=8589934592
```
