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

"""Unit tests of the exported StreamPETR graphs."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf
import onnx
import torch

from autoware_ml.models.detection3d.heads.streampetr import MemoryBank
from autoware_ml.models.detection3d.streampetr import (
    _StreamPETRHeadMemoryExportWrapper,
    _StreamPETRPositionEmbeddingExportWrapper,
)
from autoware_ml.models.detection3d.tests.test_streampetr import (
    IMAGE_HW,
    NUM_CAMS,
    _build_batch_inputs,
    _build_model,
)
from autoware_ml.utils.deploy import ExportSpec, export_to_onnx

_MEMORY_NAMES = ["embedding", "reference_point", "timestamp", "egopose", "velo"]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestStreamPETRHeadGraphsExportFromCuda(unittest.TestCase):
    """The two head graphs exported from a model on CUDA."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.device = torch.device("cuda")
        self.model = _build_model().to(self.device).eval()
        self.head = self.model.bbox_head
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with torch.no_grad():
            self.features = self.model.image_feature_extractor(
                torch.randn(1, NUM_CAMS, 3, *IMAGE_HW, device=self.device)
            )

    def _export(self, spec: ExportSpec, name: str, do_constant_folding: bool) -> None:
        """Export one spec with the TorchScript exporter and check the ONNX file.

        Args:
            spec: The export specification of the graph.
            name: File stem of the ONNX file.
            do_constant_folding: Whether the exporter folds constants.
        """
        onnx_cfg = OmegaConf.create(
            {"opset_version": 17, "dynamo": False, "do_constant_folding": do_constant_folding}
        )
        path = self.directory / f"{name}.onnx"
        export_to_onnx(spec, onnx_cfg, path)
        onnx.checker.check_model(onnx.load(path))

    def test_position_embedding_graph_exports_from_cuda(self) -> None:
        """Test that the position embedding graph exports from CUDA.

        Input: the position embedding wrapper and its calibration inputs on CUDA.
        Expected: the graph exports with and without constant folding.
        Check: both exports write an ONNX file that passes the ONNX checker.
        """
        wrapper = _StreamPETRPositionEmbeddingExportWrapper(
            self.head, NUM_CAMS, (int(self.features.shape[-2]), int(self.features.shape[-1]))
        ).eval()
        calibration = torch.eye(4, device=self.device).repeat(1, NUM_CAMS, 1, 1)
        spec = ExportSpec(
            module=wrapper,
            args=(torch.tensor([*IMAGE_HW, 3.0], device=self.device), calibration, calibration),
            input_names=["img_metas_pad", "intrinsics", "img2lidar"],
            output_names=["pos_embed", "cone"],
        )

        for do_constant_folding in (False, True):
            with self.subTest(do_constant_folding=do_constant_folding):
                self._export(spec, "position_embedding", do_constant_folding)

    def test_head_memory_graph_exports_from_cuda(self) -> None:
        """Test that the head graph exports from CUDA.

        Input: the head memory wrapper on CUDA with image features, embeddings, identity poses
            and an all-zero memory bank.
        Expected: the graph exports with and without constant folding.
        Check: both exports write an ONNX file that passes the ONNX checker.
        """
        head, device = self.head, self.device
        num_tokens = NUM_CAMS * self.features.shape[-2] * self.features.shape[-1]
        pose = torch.eye(4, device=device).unsqueeze(0)
        spec = ExportSpec(
            module=_StreamPETRHeadMemoryExportWrapper(head).eval(),
            args=(
                self.features,
                torch.randn(1, num_tokens, head.hidden_dim, device=device),
                torch.randn(1, num_tokens, 8, device=device),
                pose,
                pose,
                torch.zeros(1, head.memory_len, head.hidden_dim, device=device),
                torch.zeros(1, head.memory_len, 3, device=device),
                torch.zeros(1, head.memory_len, 1, device=device),
                torch.zeros(1, head.memory_len, 4, 4, device=device),
                torch.zeros(1, head.memory_len, 2, device=device),
            ),
            input_names=[
                "x",
                "pos_embed",
                "cone",
                "data_ego_pose",
                "data_ego_pose_inv",
                *(f"pre_memory_{name}" for name in _MEMORY_NAMES),
            ],
            output_names=[
                "all_cls_scores",
                "all_bbox_preds",
                *(f"post_memory_{name}" for name in _MEMORY_NAMES),
            ],
        )

        for do_constant_folding in (False, True):
            with self.subTest(do_constant_folding=do_constant_folding):
                self._export(spec, "pts_head_memory", do_constant_folding)


class TestStreamPETRHeadMemoryExportWrapper(unittest.TestCase):
    """The head memory wrapper, which runs the decoder step on the bank it is given."""

    def test_wrapper_leaves_the_stream_of_forward_untouched(self) -> None:
        """Test that the head memory wrapper writes neither the head's bank nor the one it is given.

        Input: two frames of one scene through ``forward()``, with the wrapper run on the same
            head between them on another frame and a random bank that continues a stream.
        Expected: the wrapper decodes with its own bank only, so the second frame of
            ``forward()`` decodes as if the wrapper had not run.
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
            _StreamPETRHeadMemoryExportWrapper(head).eval()(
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


if __name__ == "__main__":
    unittest.main()
