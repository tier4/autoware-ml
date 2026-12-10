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
import dataclasses
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf
import onnx
import torch

from autoware_ml.models.detection3d.heads.streampetr import MemoryBank
from autoware_ml.models.detection3d.streampetr import _StreamPETRHeadMemoryExportWrapper
from autoware_ml.models.detection3d.tests.test_streampetr import (
    IMAGE_HW,
    NUM_CAMS,
    _build_batch_inputs,
    _build_model,
)
from autoware_ml.utils.deploy import export_to_onnx


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestStreamPETRHeadGraphsExportFromCuda(unittest.TestCase):
    """The two head graphs exported from a model on CUDA."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        device = torch.device("cuda")
        model = _build_model().eval()
        with torch.no_grad():
            specs = model.build_export_specs(
                _build_batch_inputs(torch.randn(1, NUM_CAMS, 3, *IMAGE_HW))
            )
        # The specs trace on a CPU copy of the model; move them to CUDA.
        self.specs = {
            name: dataclasses.replace(
                spec,
                module=spec.module.to(device),
                args=tuple(arg.to(device) for arg in spec.args),
            )
            for name, spec in specs.items()
        }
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

        Input: the position embedding spec of the model, moved to CUDA.
        Expected: the graph exports with and without constant folding.
        Check: both exports write an ONNX file that passes the ONNX checker.
        """
        for do_constant_folding in (False, True):
            with self.subTest(do_constant_folding=do_constant_folding):
                self._export("position_embedding", do_constant_folding)

    def test_head_memory_graph_exports_from_cuda(self) -> None:
        """Test that the head graph exports from CUDA.

        Input: the head memory spec of the model, moved to CUDA.
        Expected: the graph exports with and without constant folding.
        Check: both exports write an ONNX file that passes the ONNX checker.
        """
        for do_constant_folding in (False, True):
            with self.subTest(do_constant_folding=do_constant_folding):
                self._export("pts_head_memory", do_constant_folding)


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
