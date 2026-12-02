---
icon: lucide/binary
---

# Quantization

Autoware-ML quantizes a trained model in two steps. `autoware-ml quantize` turns a
floating-point checkpoint into a quantized checkpoint that describes its own quantization,
and `autoware-ml deploy` / `autoware-ml test` take that checkpoint like any other
`--weights`. The deploy and test commands do not read the `quantization` config section:
the checkpoint carries the module tree it was calibrated on.

```bash
autoware-ml quantize \
    --config-name detection3d/centerpoint/t4dataset/<experiment>_int8 \
    --weights <best.ckpt>
autoware-ml deploy \
    --config-name detection3d/centerpoint/t4dataset/<experiment>_int8 \
    --weights <checkpoints/ptq.ckpt of the quantize run>
```

The quantizers are those of [NVIDIA ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer):
fake quantization in PyTorch, Q/DQ nodes in ONNX. TensorRT engines are built strongly typed,
so their INT8 and FP8 layers are the ones the exported graph marks.

## Configuration

The `quantization` section is disabled unless a config enables it. Its defaults are in
`autoware_ml/configs/defaults/modules/quantization.yaml` and its schema in
`autoware_ml/quantization/config.py`:

```yaml
quantization:
  enabled: true
  mode: ptq                 # ptq | qat
  default_precision: int8   # int8 | fp8, for the module kinds the model's rules leave open
  skip_quantize:            # glob patterns over module names; the whole subtree stays floating point
    - pts_voxel_encoder
    - pts_backbone.blocks.0
  calibration:
    method: mse             # mse | entropy | percentile | max | smoothquant
  ptq:
    calibrate_samples: 400
    batch_size: 1
    calib_seed: 0
    calib_shuffle: false
  dry_run: false            # log the placement table and stop
```

`quantization.dry_run=true` builds the model on the CPU without weights or data and logs
one line per decision: the module, the transform it gets (`fuse_bn`, `replace_module` or
`skip_quantize`) and the rule that decided it. A `skip_quantize` pattern that matches no
module is an error, so a dry run is the quickest check of a new pattern.

### Model rules

Which layers can be quantized is a fact of the architecture, so the model declares it in
code and the config only subtracts from it. A model overrides
`ModuleBaseModel.build_quantization_rules()` and returns a `QuantRules`
(`autoware_ml/quantization/rules.py`), as CenterPoint does:

```python
def build_quantization_rules(self) -> QuantRules:
    return QuantRules(
        quantize_submodules={
            "pts_backbone": ("conv", "linear"),
            "pts_neck": ("conv",),
            "bbox_head": ("conv",),
            "pts_voxel_encoder": ("linear",),
        }
    )
```

Each entry names a submodule by its dotted path and lists the module kinds to quantize inside
it: `conv`, `linear` or `spconv`. A mapping pins a precision per kind instead of taking
`default_precision`. BEVFusion and PTv3 declare `{"spconv": "int8"}` because the sparse
convolution plugin has no FP8 form. A model that returns `None`, the default, cannot be
quantized.

`prepare_quantized_tree()` (`autoware_ml/quantization/plan.py`) applies the rules under the
config. It folds BatchNorm into the convolutions, replaces the selected modules with their
quantized classes and records every decision in a `PlacementRecord`, which is saved in the
checkpoint. Calibration, quantization-aware training and checkpoint loading all build the
tree through this function, so the calibrated weights always load into the tree they were
calibrated on. `load_model_weights()` (`autoware_ml/quantization/loader.py`) loads
floating-point and quantized checkpoints alike.

### Calibration

Post-training quantization runs the validation split through the test-time pipeline for
`ptq.calibrate_samples` samples and computes the clipping range (`amax`) of every activation
quantizer with `calibration.method`:

- `mse` (default), `entropy` and `percentile` (`calibration.percentile`, default 99.99)
  calibrate on a histogram.
- `max` keeps the running maximum.
- `smoothquant` (`calibration.smoothquant_alpha`, default 0.5) runs max calibration and then
  moves the activation outliers of every INT8 linear layer into its weight. The PTv3 INT8
  base uses it for the attention and feed-forward layers.

Weights and FP8 activations always use max calibration. `ptq.calib_seed` and
`ptq.calib_shuffle` make the choice of samples reproducible.

### Quantization-aware training

`mode: qat` inserts the same quantizers, calibrates once on the validation split before the
first weight update and then fine-tunes the weights with the scales fixed
(`autoware_ml/quantization/qat_callback.py`). The `qat` block replaces the training schedule
of the experiment:

```yaml
quantization:
  enabled: true
  mode: qat
  ptq: null                  # a config that inherits a ptq block has to drop it
  qat:
    epochs: 3
    lr: 1.0e-5               # peak learning rate
    schedule: cosine         # cosine | one_cycle | constant
    freeze_unquantized: true
    val_check_interval: 0.25
    calibrate_samples: 400
```

The run uses one device at `32-true` precision, without sanity validation, and validates
every `val_check_interval` of an epoch. It cannot resume from a checkpoint. With
`freeze_unquantized`, the `skip_quantize` modules take no gradient: an unquantized layer is
not held to a calibrated range, so training it moves its output past the fixed range of the
layers after it. Lightning saves `best.ckpt` and `last.ckpt` with the quantization
description embedded, like `ptq.ckpt`.

## What the export does with a quantized checkpoint

- **Dense layers** (convolutions, linear layers) export as `QuantizeLinear` /
  `DequantizeLinear` pairs for INT8 and `TRT_FP8QuantizeLinear` / `TRT_FP8DequantizeLinear`
  for FP8. The export turns the Q/DQ scales into initializers
  (`autoware_ml/deployment/onnx/qdq.py`). BatchNorm was folded before calibration, so the
  weights in the graph are the ones the scales were computed on.
- **Sparse convolutions** (BEVFusion's sparse encoder, PTv3's cpe convolutions) export as
  `autoware::ImplicitGemm` plugin nodes. A calibrated one reads INT8 features from a
  `QuantizeLinear` placed in front of it and carries INT8 filters, the per-channel
  `weight_scale` (input 5), the bias (input 6), `input_scale` and `output_type = "f16"`
  (`autoware_ml/ops/spconv/onnx_int8.py`). The node writes its output in floating point, so no
  `DequantizeLinear` follows. See
  [Deployment › Plugin graphs](deployment.md#plugin-graphs-sparse-convolutions).
- **Precision.** The BEVFusion and PTv3 quantized bases export with
  `deploy.onnx.precision: fp16` at opset 19, the first opset whose Q/DQ nodes take fp16.
  The fp16 cast of a quantized graph (`autoware_ml/deployment/onnx/precision.py`) keeps the
  Q/DQ pairs of linear layers in fp32 and the graph inputs and outputs in fp32.

## Shipped variants

The bundled quantized configs are T4 bases. An experiment composes one in place of its
floating-point base, see
[Configuration](configuration.md#external-configs-and-scenario-lists).

| Config                                                                                  | What is quantized                                                                                            |
| --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `detection3d/centerpoint/t4dataset/base_voxel024_120m_int8`                             | Backbone except `blocks.0`, neck and head in INT8; the pillar feature net stays floating point               |
| `detection3d/bevfusion/t4dataset/bevfusion_lidar/base_lidar_voxel0170_120m_int8`        | Backbone and neck except their `blocks.0`, and the head's convolutions outside the decoder, in INT8          |
| `detection3d/bevfusion/t4dataset/bevfusion_lidar/base_lidar_voxel0170_120m_int8_sparse` | As above, plus the sparse encoder from `encoder_layer3.1` onwards as INT8 plugin nodes                       |
| `segmentation3d/ptv3/t4dataset/base_voxel012_122m_int8`                                 | Linear layers of the encoder and the head in INT8 with SmoothQuant; the cpe convolutions stay floating point |
| `segmentation3d/ptv3/t4dataset/base_voxel012_122m_int8_sparse`                          | As above, plus the cpe convolutions as INT8 plugin nodes                                                     |
| `segmentation3d/ptv3/t4dataset/base_voxel012_122m_fp8`                                  | Linear layers of the encoder and the head in FP8; the cpe convolutions stay floating point                   |

The model pages describe each variant: [CenterPoint](../models/centerpoint.md#int8),
[BEVFusion](../models/bevfusion.md#int8) and
[PointTransformerV3](../models/ptv3.md#int8-and-fp8).
