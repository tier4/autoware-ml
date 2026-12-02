# TensorRT plugins for sparse-convolution graphs

Models whose deployed graph contains sparse convolutions (BEVFusion's `bevfusion_lidar`
graph, PTv3's `ptv3_encoder` / `ptv3_seg3d_head` graphs) export ONNX nodes in the `autoware` domain —
`autoware::GetIndicePairsImplicitGemm` and `autoware::ImplicitGemm`. TensorRT has no
implementation for them, so an engine build fails with

```text
IPluginRegistry::getCreator: Cannot find plugin: ImplicitGemm, version: 1, namespace:.
```

unless `libautoware_tensorrt_plugins.so` is loaded first.

## What is here

| File | Purpose |
| --- | --- |
| `build_spconv_cpp.sh` | Builds and installs the **cumm + spconv C++** packages from [autowarefoundation/spconv_cpp](https://github.com/autowarefoundation/spconv_cpp). The plugin's sparse kernels come from libspconv; the pip `spconv` wheel does not provide them. |
| `CMakeLists.txt` | Standalone build of [autoware_universe/perception/autoware_tensorrt_plugins](https://github.com/autowarefoundation/autoware_universe/tree/main/perception/autoware_tensorrt_plugins) without ament/colcon. |
| `build_plugin.sh` | Resolves TensorRT, fetches version-matched headers, builds the plugin, installs it to `/opt/plugins`. |

The image builds both only when asked to, since the spconv C++ build takes hours:

```bash
docker build --file docker/Dockerfile \
  --build-arg BUILD_TENSORRT_PLUGINS=true --tag autoware-ml:plugins .
```

Containers of that image carry `/opt/plugins/libautoware_tensorrt_plugins.so`. The
default image, the one CI builds, has no plugin library.

## Using it

Point the deploy config at the library; the engine build loads it before parsing the ONNX file:

```yaml
deploy:
  tensorrt:
    plugin_libraries: [/opt/plugins/libautoware_tensorrt_plugins.so]
```

The same library has to be loaded before an engine is deserialized: `TensorRTEngineRunner`
and `TensorRTDeploymentRunner` take its path in `plugin_libraries`.

## Rebuilding by hand

Inside a container, against a local `autoware.universe` checkout:

```bash
bash docker/tensorrt_plugins/build_spconv_cpp.sh        # only once per image
PLUGINS_SRC=/path/to/autoware.universe/perception/autoware_tensorrt_plugins \
  bash docker/tensorrt_plugins/build_plugin.sh
```

Without `PLUGINS_SRC` the script fetches the `PLUGINS_REPO` / `PLUGINS_REF` pinned at the
top of `build_plugin.sh` (a commit SHA); override them, with a branch, tag or SHA, to build
a different source (a feature branch for an A/B build, say).

### Sparse INT8

A sparse convolution with calibrated quantizers exports its `ImplicitGemm` node in the
quantized form of the contract shared with t4sparse
(`autoware_ml/ops/spconv/onnx_int8.py`): INT8 features from a `QuantizeLinear`, INT8 filters,
the per-channel `weight_scale` and the bias in slots 5 and 6, `input_scale` and
`output_type = "f16"`. Upstream `main` of the plugin has no INT8 path yet;
autoware_universe#13369 adds it, and the revision pinned in `build_plugin.sh` is on that PR's
branch, so the default build has it. To build the PR branch as it stands instead of the pinned
revision:

```bash
PLUGINS_REPO=https://github.com/vividf/autoware.universe.git \
PLUGINS_REF=pr/tensorrt-plugins-implicit-gemm-int8 \
  bash docker/tensorrt_plugins/build_plugin.sh
```

The same graph follows the layout the t4sparse TensorRT plugins read. t4sparse has
no FP32 kernels, so deploy it with `deploy.onnx.precision: fp16`.

## Four traps worth knowing

1. **Header/runtime version match.** The pip TensorRT wheels ship libraries but no C++
   headers, and Ubuntu's `libnvinfer-dev` is usually a different major.minor. Building
   against mismatched headers while linking the pip libraries yields an
   `IPluginCreatorV3One` vtable mismatch that **segfaults inside `createPlugin` during ONNX
   parsing** — it does not look like a version problem. `build_plugin.sh` therefore
   refuses anything but headers matching the runtime, and fetches them from TensorRT OSS
   (`release/<major.minor>`) rather than apt.
2. **The `do_sort` attribute.** The graphs exported by `autoware_ml.ops.spconv` set
   `do_sort` on `GetIndicePairsImplicitGemm`. A plugin built from a source tree without
   that attribute rejects them; `build_plugin.sh` warns when the source lacks it.
3. **The index-buffer limit.** `GetIndicePairsImplicitGemm` sizes its hash table and pair
   buffers statically, for `out_indices_num_limit_` input voxels: 512000 since
   autoware_universe#13300, 256000 before. A plugin built from an older tree aborts the
   process on a denser frame (`alloc failed, tensor size too small`), which reads like a
   memory problem, not a version one; PTv3 multi-sweep frames reach ~290k voxels. The
   pinned revision includes #13300.
4. **The seven-input form.** A folded bias makes `ImplicitGemm` a seven-input node: an
   empty FP32 `weight_scale` in slot 5 and the FP32 bias in slot 6, the layout t4sparse
   reads too (`autoware_ml/ops/spconv/contract.py`). Older plugin trees read only five or
   six inputs; `build_plugin.sh` stops on a source without the form. An engine serialized
   by another plugin revision is refused on load: rebuild it.

## CUDA architectures

`CMakeLists.txt` compiles for `80;86;87;89;90;120` plus PTX for 120, matching
`TORCH_CUDA_ARCH_LIST` in the Dockerfile. Override with `-DCUDA_ARCHS=...` when targeting
something else (a Jetson build, say).
