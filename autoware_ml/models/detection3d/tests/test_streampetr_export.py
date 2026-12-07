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

"""Unit tests of the exported StreamPETR graphs and the deployed function that runs them."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from pathlib import Path
import tempfile
import unittest

from jaxtyping import Float32
from omegaconf import OmegaConf
import onnx
import onnxruntime
import torch
import torch.nn as nn

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.deployment.graphs import (
    DeploymentGraph,
    GraphRunner,
    GraphTensor,
    run_deployment,
    run_deployment_in_torch,
    run_graph_module,
)
from autoware_ml.deployment.tests.deployment_assertions import (
    assert_deployment_reproduces_forward,
    assert_specs_export_onnx_with_the_declared_io,
)
from autoware_ml.models.detection3d.heads.streampetr import MemoryBank
from autoware_ml.models.detection3d.streampetr import StreamPETRHeadMemoryExportModule
from autoware_ml.models.detection3d.tests.test_streampetr import (
    FEATURE_HW,
    IMAGE_HW,
    NUM_CAMS,
    _build_batch_inputs,
    _build_frame_meta,
    _build_images,
    _build_model,
    _far_pose,
    _onnx_sessions,
)
from autoware_ml.models.tests.batch_inputs_fixtures import build_batch_inputs
from autoware_ml.utils.deploy import export_to_onnx

_MEMORY_NAMES = ["embedding", "reference_point", "timestamp", "egopose", "velo"]
_CPU = torch.device("cpu")


def _last_layer_tensors(
    outputs: ModelOutputs,
) -> dict[str, Float32[torch.Tensor, "batch_size channels num_queries"]]:
    """Give the last decoder layer of ``forward()`` in the layout the head graph emits.

    Args:
        outputs: What ``forward()`` returned.

    Returns:
        ``all_cls_scores`` and ``all_bbox_preds`` of the last layer, one column per query.
    """
    head_outputs = outputs.detection3d().streampetr_head()
    return {
        "all_cls_scores": head_outputs.all_cls_scores[-1].transpose(2, 1),
        "all_bbox_preds": head_outputs.all_bbox_preds[-1].transpose(2, 1),
    }


def _stream_frames() -> list[ModelBatchInputs]:
    """Build three frames of one scene, then two of another, kilometers from the map origin.

    Returns:
        The five single-frame batches, in stream order.
    """
    frames = [
        ("a", 0.0, _far_pose(3000.0, -1200.0, 0.30)),
        ("a", 0.5, _far_pose(3001.2, -1199.6, 0.32)),
        ("a", 1.0, _far_pose(3002.4, -1199.2, 0.34)),
        ("b", 7.0, _far_pose(-800.0, 2500.0, -1.2)),
        ("b", 7.5, _far_pose(-799.0, 2499.5, -1.18)),
    ]
    return [
        _build_batch_inputs(
            torch.randn(1, NUM_CAMS, 3, *IMAGE_HW),
            timestamps=[time],
            scene_tokens=[scene],
            ego2globals=pose,
        )
        for scene, time, pose in frames
    ]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestStreamPETRHeadGraphsExportFromCuda(unittest.TestCase):
    """The two head graphs exported from a model on CUDA."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        device = torch.device("cuda")
        model = _build_model().to(device).eval()
        batch_inputs = build_batch_inputs(
            images=_build_images(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW)).to_device(device),
            frame_meta=_build_frame_meta([0.0]).to_device(device),
        )
        with torch.no_grad():
            self.specs = model.build_export_specs(batch_inputs)
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def _export(self, name: str, do_constant_folding: bool) -> None:
        """Export one graph with the TorchScript exporter and check the ONNX file.

        Args:
            name: Name of the graph.
            do_constant_folding: Whether the exporter folds constants.
        """
        onnx_cfg = OmegaConf.create(
            {"opset_version": 17, "dynamo": False, "do_constant_folding": do_constant_folding}
        )
        path = self.directory / f"{name}.onnx"
        export_to_onnx(self.specs[name], onnx_cfg, path)
        onnx.checker.check_model(onnx.load(path))

    def test_position_embedding_graph_exports_from_cuda(self) -> None:
        """Test that the position embedding graph exports from CUDA.

        Input: the position embedding spec of a model on CUDA.
        Expected: the graph exports with and without constant folding.
        Check: the trace inputs are on CUDA and both exports pass the ONNX checker.
        """
        self.assertTrue(all(arg.is_cuda for arg in self.specs["position_embedding"].args))
        for do_constant_folding in (False, True):
            with self.subTest(do_constant_folding=do_constant_folding):
                self._export("position_embedding", do_constant_folding)

    def test_head_memory_graph_exports_from_cuda(self) -> None:
        """Test that the head graph exports from CUDA.

        Input: the head memory spec of a model on CUDA.
        Expected: the graph exports with and without constant folding.
        Check: the trace inputs are on CUDA and both exports pass the ONNX checker.
        """
        self.assertTrue(all(arg.is_cuda for arg in self.specs["pts_head_memory"].args))
        for do_constant_folding in (False, True):
            with self.subTest(do_constant_folding=do_constant_folding):
                self._export("pts_head_memory", do_constant_folding)


class TestStreamPETRHeadMemoryExportModule(unittest.TestCase):
    """The head memory export module, which runs the decoder step on the bank it is given."""

    def test_module_leaves_the_stream_of_forward_untouched(self) -> None:
        """Test that the head memory export module writes neither the head's bank nor its input.

        Input: two frames of one scene through ``forward()``, with the module run on the same
            head between them on another frame and a random bank that continues a stream.
        Expected: the module decodes with its own bank only, so the second frame of
            ``forward()`` decodes as if the module had not run.
        Check: the head keeps the same bank object, the given bank keeps its values, and the
            predictions of the second frame equal those of a copy that ran the two frames alone.
        """
        torch.manual_seed(0)
        model = _build_model().eval()
        reference = deepcopy(model)
        head = model.bbox_head
        first, second = (
            _build_batch_inputs(
                torch.randn(1, NUM_CAMS, 3, *IMAGE_HW), timestamps=[time], scene_tokens=["a"]
            )
            for time in (0.0, 0.5)
        )
        num_entries = head.memory_len
        bank = MemoryBank(
            torch.randn(1, num_entries, head.hidden_dim),
            torch.randn(1, num_entries, 3),
            torch.rand(1, num_entries, 1),
            torch.eye(4).repeat(1, num_entries, 1, 1),
            torch.randn(1, num_entries, 2),
        )
        given = MemoryBank(*(tensor.clone() for tensor in bank))
        pose = torch.eye(4).unsqueeze(0)

        with torch.no_grad():
            reference(first)
            model(first)
            stored = head.memory_bank
            features = model.image_feature_extractor(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW))
            num_tokens = NUM_CAMS * features.shape[-2] * features.shape[-1]
            StreamPETRHeadMemoryExportModule(head).eval()(
                features,
                torch.randn(1, num_tokens, head.hidden_dim),
                torch.randn(1, num_tokens, 8),
                pose,
                pose,
                *bank,
            )
            self.assertIs(head.memory_bank, stored)
            expected = reference(second).detection3d().streampetr_head()
            actual = model(second).detection3d().streampetr_head()

        for name, before, after in zip(MemoryBank._fields, given, bank, strict=True):
            with self.subTest(field=name):
                torch.testing.assert_close(after, before, rtol=0, atol=0)
        torch.testing.assert_close(actual.all_cls_scores, expected.all_cls_scores, rtol=0, atol=0)
        torch.testing.assert_close(actual.all_bbox_preds, expected.all_bbox_preds, rtol=0, atol=0)


class TestStreamPETRDeployment(unittest.TestCase):
    """The deployment graphs of StreamPETR and the deployed function that runs them."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = _build_model().eval()
        self.deployment = self.model.deployment_declaration()
        self.frames = _stream_frames()

    def _run(self, batch_inputs: ModelBatchInputs) -> dict[str, GraphTensor]:
        """Run the deployed function on one frame in PyTorch.

        Args:
            batch_inputs: The frame.

        Returns:
            The model outputs of the deployed function.
        """
        return run_deployment_in_torch(self.deployment, batch_inputs, _CPU)

    def _runner_failing_in(self, name: str, graph: DeploymentGraph) -> GraphRunner:
        """Give the PyTorch runner of a graph, or one that raises for the graph called ``name``.

        Args:
            name: The graph whose runner raises.
            graph: The graph to run.

        Returns:
            The runner of the graph.
        """
        if graph.name != name:
            return partial(run_graph_module, graph)

        def fail(args: tuple[GraphTensor, ...]) -> dict[str, GraphTensor]:
            raise RuntimeError("the engine failed")

        return fail

    def _alone(self, frames: list[ModelBatchInputs]) -> list[GraphTensor]:
        """Run frames as one stream on a fresh model and give the boxes of every frame.

        Args:
            frames: The frames, in stream order.

        Returns:
            ``all_bbox_preds`` of every frame.
        """
        torch.manual_seed(0)
        deployment = _build_model().eval().deployment_declaration()
        return [
            run_deployment_in_torch(deployment, frame, _CPU)["all_bbox_preds"] for frame in frames
        ]

    def test_deployment_declares_the_graphs_of_the_runtime_node(self) -> None:
        """Test that the model declares the three graphs with the tensor names of the node.

        Input: an eval model and the first frame of a stream.
        Expected: the graphs the node binds, with its tensor names and no dynamic axis; the
            deployed function reproduces ``forward()`` and every spec exports those names.
        Check: the graph, input and output names, ``assert_deployment_reproduces_forward``
            and ``assert_specs_export_onnx_with_the_declared_io``.
        """
        graphs = {graph.name: graph for graph in self.deployment.graphs}

        self.assertEqual(
            list(graphs), ["extract_img_feat", "position_embedding", "pts_head_memory"]
        )
        self.assertEqual(graphs["extract_img_feat"].input_names, ("img",))
        self.assertEqual(graphs["extract_img_feat"].output_names, ("img_feats",))
        self.assertEqual(
            graphs["position_embedding"].input_names, ("img_metas_pad", "intrinsics", "img2lidar")
        )
        self.assertEqual(graphs["position_embedding"].output_names, ("pos_embed", "cone"))
        self.assertEqual(
            list(graphs["pts_head_memory"].input_names),
            ["x", "pos_embed", "cone", "data_ego_pose", "data_ego_pose_inv"]
            + [f"pre_memory_{name}" for name in _MEMORY_NAMES],
        )
        self.assertEqual(
            list(graphs["pts_head_memory"].output_names),
            ["all_cls_scores", "all_bbox_preds"]
            + [f"post_memory_{name}" for name in _MEMORY_NAMES],
        )
        self.assertTrue(all(not graph.onnx_dynamic_axes for graph in graphs.values()))
        check = assert_deployment_reproduces_forward(
            self.model, self.frames[0], _CPU, _last_layer_tensors, rtol=1e-5, atol=1e-5
        )
        self.assertEqual(list(check.deployment_outputs), ["all_cls_scores", "all_bbox_preds"])
        assert_specs_export_onnx_with_the_declared_io(self.model, self.frames[0])

    def test_deployment_follows_the_streams_of_forward(self) -> None:
        """Test that the deployed function keeps the bank between frames as ``forward()`` does.

        Input: three frames of one scene kilometers from the map origin, then two of another;
            every frame goes through ``forward()`` and the deployed function on one model.
        Expected: the deployed function keeps its bank in the vehicle frame and starts a stream
            where ``forward()`` starts one, so it predicts what ``forward()`` predicts.
        Check: the last-layer logits and boxes of every frame, to the millimeter the float32
            map-frame bank of ``forward()`` rounds to at 3 km, and that the bank was carried.
        """
        for batch_inputs in self.frames:
            with torch.no_grad():
                expected = _last_layer_tensors(self.model(batch_inputs))

            deployed = self._run(batch_inputs)

            torch.testing.assert_close(
                deployed["all_cls_scores"], expected["all_cls_scores"], atol=1e-4, rtol=1e-4
            )
            torch.testing.assert_close(
                deployed["all_bbox_preds"], expected["all_bbox_preds"], atol=1e-3, rtol=1e-4
            )
        bank = self.model._deployed_frame.bank
        self.assertTrue((bank.embedding[:, self.model.bbox_head.topk_proposals :] != 0).any())

    def test_replayed_sequence_starts_a_new_stream(self) -> None:
        """Test that a frame that is not later than the previous one starts a stream.

        Input: the five frames run twice in a row, then the first frame twice more.
        Expected: the first frame of the second pass and the repeated frame start new streams,
            so the second pass repeats the first.
        Check: the outputs of both passes and of the repeated frame are equal.
        """
        first_pass = [self._run(batch_inputs) for batch_inputs in self.frames]

        second_pass = [self._run(batch_inputs) for batch_inputs in self.frames]
        self._run(self.frames[0])
        repeated = self._run(self.frames[0])

        for first, second in zip(first_pass, second_pass, strict=True):
            torch.testing.assert_close(second["all_bbox_preds"], first["all_bbox_preds"])
        torch.testing.assert_close(repeated["all_bbox_preds"], first_pass[0]["all_bbox_preds"])

    def test_export_starts_from_no_state_and_leaves_none(self) -> None:
        """Test that building the export specs neither continues a deployed stream nor starts one.

        Input: the first frame run, the export specs built on the second frame of the scene,
            then the third frame run.
        Expected: the specs trace the head graph on the all-zero bank of a first frame, and the
            third frame starts a stream, as on a model that ran nothing before it.
        Check: the bank among the trace inputs is zero, the model keeps no frame after the
            export, and the third frame equals the third frame run alone.
        """
        self._run(self.frames[0])

        with torch.no_grad():
            head_spec = self.model.build_export_specs(self.frames[1])["pts_head_memory"]

        trace_inputs = dict(zip(head_spec.input_names, head_spec.args, strict=True))
        for name in MemoryBank._fields:
            with self.subTest(field=name):
                self.assertFalse(trace_inputs[f"pre_memory_{name}"].any())
        self.assertIsNone(self.model._deployed_frame)
        outputs = self._run(self.frames[2])
        torch.testing.assert_close(
            outputs["all_bbox_preds"], self._alone([self.frames[2]])[0], rtol=0, atol=0
        )

    def test_a_feature_map_of_another_layout_drops_its_frame(self) -> None:
        """Test that a feature map that is not the derived one is refused as a dropped frame.

        Input: the first frame, the second frame on a model whose ``feature_size`` is the
            transposed ``FEATURE_HW``, the same number of tokens in another layout, then the
            third frame with ``feature_size`` restored.
        Expected: the second frame is refused before the head graph runs, so the third frame
            continues the first.
        Check: the ValueError naming both sizes, and the third frame equals the third frame of
            a stream of the first and third.
        """
        self._run(self.frames[0])

        self.model.feature_size = (FEATURE_HW[1], FEATURE_HW[0])
        with self.assertRaisesRegex(ValueError, r"makes \(12, 20\) feature maps.*for \(20, 12\)"):
            self._run(self.frames[1])
        self.model.feature_size = FEATURE_HW

        outputs = self._run(self.frames[2])
        expected = self._alone([self.frames[0], self.frames[2]])[1]
        torch.testing.assert_close(outputs["all_bbox_preds"], expected, rtol=0, atol=0)

    def test_a_failed_graph_drops_its_frame(self) -> None:
        """Test that a run that fails in any graph leaves the stream at the frame before it.

        Input: the first frame, the second frame with one graph that raises, then the third
            frame; once per graph.
        Expected: the failed frame is dropped, so the third frame continues the first.
        Check: the third frame equals the third frame of a stream of the first and third.
        """
        expected = self._alone([self.frames[0], self.frames[2]])[1]
        for name in ("extract_img_feat", "position_embedding", "pts_head_memory"):
            with self.subTest(graph=name):
                self.model.reset_deployment_state()
                self._run(self.frames[0])

                with self.assertRaisesRegex(RuntimeError, "the engine failed"):
                    run_deployment(
                        self.deployment,
                        partial(self._runner_failing_in, name),
                        self.frames[1],
                        _CPU,
                    )
                outputs = self._run(self.frames[2])

                torch.testing.assert_close(outputs["all_bbox_preds"], expected, rtol=0, atol=0)

    def test_reset_starts_a_new_stream(self) -> None:
        """Test that a reset model runs the next frame as the first of a stream.

        Input: the first two frames, a reset, then the third frame, which continues the scene.
        Expected: the third frame gets no bank, as on a model that ran nothing before it.
        Check: the model keeps no frame after the reset, and the third frame equals the third
            frame run alone.
        """
        self._run(self.frames[0])
        self._run(self.frames[1])

        self.model.reset_deployment_state()

        self.assertIsNone(self.model._deployed_frame)
        outputs = self._run(self.frames[2])
        torch.testing.assert_close(
            outputs["all_bbox_preds"], self._alone([self.frames[2]])[0], rtol=0, atol=0
        )

    def test_deployment_takes_one_frame(self) -> None:
        """Test that the deployed function refuses a batch it cannot run as one frame.

        Input: a batch of two frames, and a batch without frame metadata.
        Expected: the graphs have batch size 1, and the stream needs the scene, the time and
            the pose of the frame.
        Check: both runs raise a ValueError naming the cause.
        """
        two_frames = _build_batch_inputs(torch.randn(2, NUM_CAMS, 3, *IMAGE_HW))
        no_frame_meta = build_batch_inputs(
            images=_build_images(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW))
        )

        with self.assertRaisesRegex(ValueError, "take one frame"):
            self._run(two_frames)
        with self.assertRaisesRegex(ValueError, "frame metadata"):
            self._run(no_frame_meta)

    def test_phase_hooks_start_a_new_deployed_stream(self) -> None:
        """Test that the start of a Lightning phase starts a new deployed stream.

        Input: a model whose deployed function ran one frame, then the start of a test epoch.
        Expected: the hook that starts the streams of ``forward()`` starts the deployed one.
        Check: the model keeps no deployed frame.
        """
        self._run(self.frames[0])
        self.assertIsNotNone(self.model._deployed_frame)

        self.model.on_test_epoch_start()

        self.assertIsNone(self.model._deployed_frame)


class _OnnxRuntimeGraphs:
    """The exported graphs of a model in ONNX Runtime, as the backend of ``run_deployment``."""

    def __init__(self, sessions: dict[str, onnxruntime.InferenceSession]) -> None:
        """Keep the sessions.

        Args:
            sessions: The session of every graph, by graph name.
        """
        self._sessions = sessions

    def runner_for(self, graph: DeploymentGraph) -> GraphRunner:
        """Give the runner of a graph on its session.

        Args:
            graph: The graph to run.

        Returns:
            The runner of the graph.
        """
        return partial(self._run, graph)

    def _run(self, graph: DeploymentGraph, args: tuple[GraphTensor, ...]) -> dict[str, GraphTensor]:
        """Run one graph in its session.

        Args:
            graph: The graph to run.
            args: The inputs of the graph, in declaration order.

        Returns:
            The outputs of the session by the declared names.
        """
        feeds = {name: arg.numpy() for name, arg in zip(graph.input_names, args, strict=True)}
        outputs = self._sessions[graph.name].run(list(graph.output_names), feeds)
        return {
            name: torch.from_numpy(output)
            for name, output in zip(graph.output_names, outputs, strict=True)
        }


class TestStreamPETRDeploymentOnOnnxRuntime(unittest.TestCase):
    """The deployed function with every graph on its exported ONNX file."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = _build_model().eval()
        # Spread the logits around zero: the 1 % prior of an untrained head puts every score in
        # the sigmoid tail, where ONNX Runtime rounds them into ties that decide the top-k order.
        with torch.no_grad():
            nn.init.normal_(self.model.bbox_head.cls_branches[0][-1].weight, std=0.15)
            nn.init.zeros_(self.model.bbox_head.cls_branches[0][-1].bias)
        self.reference = deepcopy(self.model).deployment_declaration()
        self.deployment = self.model.deployment_declaration()
        self.frames = _stream_frames()
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with torch.no_grad():
            _, sessions = _onnx_sessions(self.model, self.frames[0], directory)
        self.graphs = _OnnxRuntimeGraphs(sessions)

    def _run(self, batch_inputs: ModelBatchInputs) -> dict[str, GraphTensor]:
        """Run the deployed function on one frame with the graphs in ONNX Runtime.

        Args:
            batch_inputs: The frame.

        Returns:
            The model outputs of the deployed function.
        """
        return run_deployment(self.deployment, self.graphs.runner_for, batch_inputs, _CPU)

    def test_onnx_runtime_follows_the_streams_of_the_pytorch_run(self) -> None:
        """Test that the deployed function predicts on the ONNX graphs what it does in PyTorch.

        Input: three frames of one scene, then two of another, through the deployed function
            of one model on its exported graphs and of a copy on its modules.
        Expected: both runs start and continue the same streams, so they predict the same on
            the first frame, the continued frames and across the change of scene.
        Check: the logits and boxes of every frame, and that the bank of the ONNX run was
            carried.
        """
        for index, batch_inputs in enumerate(self.frames):
            with self.subTest(frame=index):
                expected = run_deployment_in_torch(self.reference, batch_inputs, _CPU)

                outputs = self._run(batch_inputs)

                torch.testing.assert_close(
                    outputs["all_cls_scores"], expected["all_cls_scores"], atol=1e-4, rtol=1e-4
                )
                torch.testing.assert_close(
                    outputs["all_bbox_preds"], expected["all_bbox_preds"], atol=1e-4, rtol=1e-4
                )
        bank = self.model._deployed_frame.bank
        self.assertTrue((bank.embedding[:, self.model.bbox_head.topk_proposals :] != 0).any())

    def test_reset_starts_a_new_stream_on_onnx_runtime(self) -> None:
        """Test that a reset deployment runs the next frame on the ONNX graphs as a first frame.

        Input: the first two frames on the ONNX graphs, a reset, then the third frame, which
            continues the scene; the copy runs the third frame alone in PyTorch.
        Expected: the third frame gets the all-zero bank of a first frame.
        Check: the boxes of the third frame against the copy's.
        """
        self._run(self.frames[0])
        self._run(self.frames[1])

        self.deployment.reset()

        outputs = self._run(self.frames[2])
        expected = run_deployment_in_torch(self.reference, self.frames[2], _CPU)
        torch.testing.assert_close(
            outputs["all_bbox_preds"], expected["all_bbox_preds"], atol=1e-4, rtol=1e-4
        )


if __name__ == "__main__":
    unittest.main()
