# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the export graph of the agent motion head."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import onnx
import onnxruntime
import torch
from omegaconf import OmegaConf

from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.deployment.graphs import GraphTensor
from autoware_ml.deployment.tests.deployment_assertions import (
    assert_deployment_reproduces_forward,
    assert_specs_export_onnx_with_the_declared_io,
)
from autoware_ml.models.multi.sparse4d.lidar_stages import PTv3Det3DFeaturePyramid
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    POINT_CLOUD_RANGE,
    build_inputs,
    build_ptv3_encoder,
    build_seg3d_head,
    whole_level_patch_sizes,
)
from autoware_ml.models.multi.sparse4d.tests.sparse4d_fixtures import (
    fp32_export_modules,
    build_sparse4d_head,
    make_anchor,
)
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.sparsedrive.tests.motion_fixtures import build_motion_head
from autoware_ml.models.sparsedrive.tests.online_map_fixtures import (
    build_head as build_online_map_head,
)
from autoware_ml.models.multi.sparse4d.tests.test_model import _deployed_tensors, frame_inputs
from autoware_ml.models.sparsedrive.model import SparseDriveModel
from autoware_ml.models.sparsedrive.motion_head import (
    MOTION_EXPORT_INPUT_NAMES,
    MOTION_EXPORT_OUTPUT_NAMES,
    MOTION_MAP_INPUT_NAMES,
    MOTION_STATE_OUTPUT_NAMES,
)
from autoware_ml.models.sparsedrive.online_map_head import (
    ONLINE_MAP_POLYLINE_OUTPUT_NAMES,
    ONLINE_MAP_STATE_OUTPUT_NAMES,
)
from autoware_ml.models.segmentation3d.encoders.voxel import SweepSplitVoxelFeatureEncoder
from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.utils.deploy import export_to_onnx

DIMS, CLASSES, TEMPORAL = 32, 2, 4
requires_cuda_spconv = unittest.skipUnless(
    IS_SPCONV_AVAILABLE and torch.cuda.is_available(),
    "PTv3 sparse-convolution tests require CUDA spconv",
)


def build_model(
    with_map: bool = False,
    with_motion: bool = True,
    online_map_supervised: bool = True,
    patch_sizes: Sequence[int] | None = None,
) -> SparseDriveModel:
    """A small model with the agent motion head, the online map head or both, the motion head
    reading the map."""
    motion_head = build_motion_head(CLASSES, num_map_keys=3 if with_map else 0)
    online_map_head = build_online_map_head() if with_map else None
    return SparseDriveModel(
        motion_head=motion_head if with_motion else None,
        online_map_head=online_map_head,
        online_map_supervised=online_map_supervised,
        encoder=build_ptv3_encoder(patch_sizes=patch_sizes),
        voxel_encoder=SweepSplitVoxelFeatureEncoder(),
        seg3d_head=build_seg3d_head(patch_sizes=patch_sizes),
        det_fusion=PTv3Det3DFeaturePyramid(stage_channels=(8, 16), out_channels=DIMS),
        bbox_head=build_sparse4d_head(make_anchor(), num_temp_instances=TEMPORAL),
        log_dict_configs=LogDictConfigs(prog_bar=False),
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        grid_size=1.0,
        point_cloud_range=POINT_CLOUD_RANGE,
    )


class TestMotionExport(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)

    @requires_cuda_spconv
    @fp32_export_modules()
    def test_the_motion_graph_predicts_a_stream_like_the_head(self) -> None:
        """
        Input: the motion export module run over two frames of one stream, the history of the first
          frame feeding the second, and the head carrying its own history over the same frames.
        Expected: the graph takes no encoder stage, the detection graph also returns the instance
          features, every output of both frames matches the head and the history it keeps.
        """
        device = torch.device("cuda")
        model = build_model().to(device).eval()
        specs = model.build_export_specs(build_inputs(device=device))
        spec = specs["motion_head"]
        self.assertEqual(spec.input_names, list(MOTION_EXPORT_INPUT_NAMES))
        self.assertEqual(spec.output_names, list(MOTION_EXPORT_OUTPUT_NAMES))
        self.assertEqual(specs["det3d_head"].output_names[-1], "instance_feature")

        head = model.motion_head
        head.reset()
        state = list(spec.args[3:7])
        queries = spec.args[0].shape[1]
        pose = torch.eye(4, device=device)[None]
        for frame in range(2):
            generator = torch.Generator().manual_seed(frame)
            prediction = spec.args[1].cpu() + torch.randn(spec.args[1].shape, generator=generator)
            prediction[..., 6:8] = torch.nn.functional.normalize(prediction[..., 6:8], dim=-1)
            detections = [
                torch.randn(1, queries, DIMS, generator=generator).to(device),
                prediction.to(device),
                torch.randn(1, queries, CLASSES, generator=generator).to(device),
            ]
            carried_index = torch.randint(0, queries, (1, TEMPORAL), generator=generator)
            carried_index = carried_index.to(device)
            continues = torch.tensor([frame > 0], device=device)
            with torch.no_grad():
                outputs = spec.module(*detections, *state, carried_index, continues.float(), pose)
                reference = head(
                    *detections,
                    spec.module.bbox_head.anchor_encoder,
                    continues,
                    carried_index if frame > 0 else None,
                    pose,
                )
            named = dict(zip(spec.output_names, outputs, strict=True))
            torch.testing.assert_close(named["agent_trajectories"], reference.agent_trajectories)
            torch.testing.assert_close(named["agent_mode_logits"], reference.agent_mode_logits)
            for name, expected in zip(MOTION_STATE_OUTPUT_NAMES, head._queue_state, strict=True):
                torch.testing.assert_close(named[name], expected, msg=name)
            state = list(outputs[2:])

    @requires_cuda_spconv
    @fp32_export_modules()
    def test_the_onnx_motion_graph_predicts_like_the_export_module(self) -> None:
        """
        Input: the motion graph exported with the deploy settings and run in ONNX Runtime over
          two frames, the history of the first frame feeding the second.
        Expected: the export succeeds and every output of both frames matches the export module.
        The branches compute in fp32, ONNX Runtime has no CPU kernels for bf16.
        """
        device = torch.device("cuda")
        model = build_model().to(device).eval()
        spec = model.build_export_specs(build_inputs(device=device))["motion_head"]
        onnx_cfg = OmegaConf.create(
            {"opset_version": 17, "dynamo": False, "do_constant_folding": False}
        )
        path = self.tmp_path / "motion_head.onnx"
        with torch.no_grad():
            export_to_onnx(spec, onnx_cfg, path)
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        state = list(spec.args[3:7])
        queries = spec.args[0].shape[1]
        for frame in range(2):
            generator = torch.Generator().manual_seed(frame)
            prediction = spec.args[1].cpu() + torch.randn(spec.args[1].shape, generator=generator)
            prediction[..., 6:8] = torch.nn.functional.normalize(prediction[..., 6:8], dim=-1)
            inputs = [
                torch.randn(1, queries, DIMS, generator=generator).to(device),
                prediction.to(device),
                torch.randn(1, queries, CLASSES, generator=generator).to(device),
                *state,
                torch.randint(0, queries, (1, TEMPORAL), generator=generator).to(device),
                torch.full((1,), float(frame > 0), device=device),
                torch.eye(4, device=device)[None],
            ]
            with torch.no_grad():
                expected = spec.module(*inputs)
            outputs = session.run(
                None,
                {
                    name: value.cpu().numpy()
                    for name, value in zip(spec.input_names, inputs, strict=True)
                },
            )
            for name, want, got in zip(spec.output_names, expected, outputs, strict=True):
                torch.testing.assert_close(
                    torch.from_numpy(got), want.cpu(), rtol=1e-4, atol=1e-4, msg=name
                )
            state = list(expected[2:])

    @requires_cuda_spconv
    @fp32_export_modules()
    def test_the_deployment_with_the_motion_head_reproduces_forward(self) -> None:
        """
        Input: a model with the motion head whose window at every level is that level's voxel
          count, in eval mode, and the first frame of a stream.
        Expected: the four graphs, the motion graph reading the outputs of the detection graph,
          return the trajectories, the mode logits and the history forward() gives, next to the
          outputs of the other graphs.
        """
        device = torch.device("cuda")
        batch = frame_inputs(device, 100.0)
        model = build_model(patch_sizes=whole_level_patch_sizes(batch))
        model = model.to(device).eval()
        detection_tensors = _deployed_tensors(model)

        def tensors(outputs: ModelOutputs) -> dict[str, GraphTensor]:
            motion = outputs.motion()
            state = model.motion_head._queue_state
            return {
                **detection_tensors(outputs),
                "instance_feature": outputs.detection3d().sparse4d_head().instance_feature,
                "agent_mode_logits": motion.agent_mode_logits,
                "agent_trajectories": motion.agent_trajectories,
                **dict(zip(MOTION_STATE_OUTPUT_NAMES, state, strict=True)),
            }

        assert_deployment_reproduces_forward(model, batch, device, tensors, rtol=1e-5, atol=1e-5)

    @requires_cuda_spconv
    def test_the_map_graph_hands_the_motion_graph_its_context(self) -> None:
        """
        Input: a model with the online map head and a motion head reading it.
        Expected: the map graph returns the polylines, then the context the motion graph takes,
          the context embeds and scores the polylines and the motion graph runs on it.
        """
        device = torch.device("cuda")
        model = build_model(with_map=True).to(device).eval()
        specs = model.build_export_specs(build_inputs(device=device))
        map_spec, motion_spec = specs["online_map_head"], specs["motion_head"]
        self.assertEqual(
            map_spec.output_names,
            [
                *ONLINE_MAP_POLYLINE_OUTPUT_NAMES,
                *MOTION_MAP_INPUT_NAMES,
                *ONLINE_MAP_STATE_OUTPUT_NAMES,
            ],
        )
        self.assertEqual(
            motion_spec.input_names, [*MOTION_EXPORT_INPUT_NAMES, *MOTION_MAP_INPUT_NAMES]
        )

        with torch.no_grad():
            named = dict(zip(map_spec.output_names, map_spec.module(*map_spec.args), strict=True))
            motion_outputs = motion_spec.module(
                *motion_spec.args[: len(MOTION_EXPORT_INPUT_NAMES)],
                *(named[name] for name in MOTION_MAP_INPUT_NAMES),
            )
            anchor_encoder = map_spec.module.online_map_head.anchor_encoder
            torch.testing.assert_close(
                named["map_anchor_embed"], anchor_encoder(named["map_prediction"]).float()
            )
        torch.testing.assert_close(
            named["map_score"], named["map_classification"].sigmoid().max(dim=-1).values
        )
        self.assertEqual(len(motion_outputs), len(MOTION_EXPORT_OUTPUT_NAMES))

    @requires_cuda_spconv
    def test_a_map_graph_without_a_motion_graph_returns_the_polylines(self) -> None:
        """
        Input: a model with the online map head and no motion head.
        Expected: no motion graph, the map graph returns the polylines and its next state only.
        """
        device = torch.device("cuda")
        model = build_model(with_map=True, with_motion=False).to(device).eval()
        specs = model.build_export_specs(build_inputs(device=device))

        self.assertNotIn("motion_head", specs)
        self.assertEqual(
            specs["online_map_head"].output_names,
            [*ONLINE_MAP_POLYLINE_OUTPUT_NAMES, *ONLINE_MAP_STATE_OUTPUT_NAMES],
        )

    @requires_cuda_spconv
    def test_the_head_graphs_export_their_layers_in_bf16(self) -> None:
        """
        Input: every graph of a model with the online map head and a motion head, exported
          without autocast around the export.
        Expected: the detection, map and motion graphs cast to bf16 on their own, the encoder and
          the segmentation graph stay fp32.
        """
        device = torch.device("cuda")
        model = build_model(with_map=True).to(device).eval()
        specs = model.build_export_specs(build_inputs(device=device))
        settings = OmegaConf.create(
            {"opset_version": 17, "dynamo": False, "do_constant_folding": False}
        )

        casts_to_bf16 = {}
        with tempfile.TemporaryDirectory() as tmp:
            for name, spec in specs.items():
                path = Path(tmp) / f"{name}.onnx"
                export_to_onnx(spec, settings, path)
                casts_to_bf16[name] = any(
                    node.op_type == "Cast"
                    and next(a.i for a in node.attribute if a.name == "to")
                    == onnx.TensorProto.BFLOAT16
                    for node in onnx.load(str(path)).graph.node
                )

        self.assertEqual(
            casts_to_bf16,
            {
                "lidar_encoder": False,
                "seg3d_head": False,
                "det3d_head": True,
                "online_map_head": True,
                "motion_head": True,
            },
        )

    @requires_cuda_spconv
    def test_every_graph_of_a_model_with_the_map_exports_its_declared_io(self) -> None:
        """
        Input: a model with the online map head and a motion head reading it.
        Expected: every graph, the map graph included, exports to ONNX with the input and output
          names and the dynamic axes it declares.
        """
        device = torch.device("cuda")
        model = build_model(with_map=True).to(device).eval()

        assert_specs_export_onnx_with_the_declared_io(model, build_inputs(device=device))
