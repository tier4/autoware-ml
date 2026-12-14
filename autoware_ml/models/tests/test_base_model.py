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

"""Unit tests for the step, export and anchor contract of ``ModuleBaseModel``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
import tempfile
import unittest

import lightning as L
import numpy as np
import pytest
import torch
from jaxtyping import Float

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.dataclasses.geometry.point_clouds import PointCloudGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.datamodule.anchors.anchor_base import AnchorBase
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.datamodule.streaming_data_module import StreamingDataModule
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.types.dataset import SplitType


class _PointSumModel(ModuleBaseModel):
    """Sum the points of the batch with one learned scale."""

    def __init__(self) -> None:
        super().__init__(
            log_dict_configs=LogDictConfigs(prog_bar=False),
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        )
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> torch.Tensor:
        point_batch = multi_task_batch_inputs.multi_task_gt_batch.point_cloud_gt_batch
        assert point_batch is not None
        return point_batch.points.sum() * self.scale

    def compute_metrics(
        self, multi_task_batch_inputs: ModelBatchInputs, multi_task_outputs: Any
    ) -> dict[str, Any]:
        del multi_task_batch_inputs
        return {"loss": multi_task_outputs}

    def decode_outputs(self, multi_task_batch_inputs: ModelBatchInputs, outputs: Any) -> Any:
        del multi_task_batch_inputs
        return outputs


class _StreamingModel(_PointSumModel):
    """A model whose memory needs scene-contiguous batches."""

    requires_streaming: ClassVar[bool] = True


class _KeyFrameStreamingModel(_StreamingModel):
    """A streaming model whose losses skip the frames without annotations."""

    skips_unsupervised_frames: ClassVar[bool] = True


class _ForeignDataModule(L.LightningDataModule):
    """A Lightning datamodule from outside the framework that claims to stream."""

    streaming = True


def _without_sources(datamodule_type: type[DataModule]) -> DataModule:
    """An instance of a framework datamodule built without sources, which ``setup`` never reads."""
    return datamodule_type.__new__(datamodule_type)


def _attach_trainer(model: ModuleBaseModel, datamodule: object | None) -> None:
    """Attach a stand-in trainer carrying the given datamodule."""
    model.trainer = SimpleNamespace(datamodule=datamodule)


def _batch_inputs() -> ModelBatchInputs:
    points = PointCloudGTBatch(
        points=torch.ones(3, 4),
        batch_indices=torch.tensor([0, 0, 1], dtype=torch.int32),
        batch_size=2,
        timestamp_difference_dim=-1,
    )
    return ModelBatchInputs.from_gt_batch(
        ModelGTBatch(
            point_cloud_gt_batch=points,
            detection3d_gt_batch=None,
            segmentation3d_gt_batch=None,
            image_gt_batch=None,
            padding_mask=torch.zeros(2, dtype=torch.bool),
        )
    )


def test_step_runs_forward_on_the_batch_and_logs_the_sample_count() -> None:
    model = _PointSumModel()
    logged: dict[str, Any] = {}
    model.log_dict = lambda values, batch_size, **kwargs: logged.update(batch_size=batch_size)

    loss = model.training_step(_batch_inputs(), batch_idx=0)

    assert float(loss) == 12.0
    assert logged["batch_size"] == 2


def test_the_logged_batch_size_leaves_out_the_padding_samples() -> None:
    """
    Input: the two-sample batch with its second sample flagged as padding.
    Expected: a padding sample only keeps the ranks in step, so the step logs one sample.
    Check: the batch size handed to the logger.
    """
    model = _PointSumModel()
    logged: dict[str, Any] = {}
    model.log_dict = lambda values, batch_size, **kwargs: logged.update(batch_size=batch_size)
    batch = _batch_inputs()
    gt_batch = batch.multi_task_gt_batch._replace(padding_mask=torch.tensor([False, True]))

    model.training_step(ModelBatchInputs.from_gt_batch(gt_batch), batch_idx=0)

    assert logged["batch_size"] == 1


def test_model_without_an_export_fails_loudly() -> None:
    with pytest.raises(NotImplementedError, match="build_export_spec"):
        _PointSumModel().build_export_specs(_batch_inputs())


def test_setup_accepts_a_streaming_datamodule_for_a_streaming_model() -> None:
    """
    Input: a streaming model set up with a StreamingDataModule.
    Expected: the StreamingDataModule serves the frames of every scene in time order to each
    batch position, which is all the memory of the model needs.
    Check: ``setup`` returns without raising.
    """
    model = _StreamingModel()
    _attach_trainer(model, _without_sources(StreamingDataModule))

    model.setup("fit")


@pytest.mark.parametrize(
    ("datamodule", "found"),
    [
        (_without_sources(DataModule), "DataModule"),
        (_ForeignDataModule(), "_ForeignDataModule"),
        (None, "no datamodule"),
    ],
    ids=["plain-datamodule", "foreign-datamodule", "bare-dataloaders"],
)
def test_setup_rejects_a_streaming_model_without_a_streaming_datamodule(
    datamodule: object | None, found: str
) -> None:
    """
    Input: a streaming model set up with the plain DataModule, with an outside Lightning
    datamodule that sets ``streaming = True``, and without a datamodule.
    Expected: ``setup`` refuses all three before any batch runs: only the StreamingDataModule
    type serves scene-contiguous frames, an attribute does not count.
    Check: a ValueError asking for a StreamingDataModule and naming what the trainer runs with.
    """
    model = _StreamingModel()
    _attach_trainer(model, datamodule)

    with pytest.raises(ValueError, match=f"use a StreamingDataModule, got {found}"):
        model.setup("fit")


def _with_key_frames(*key_frames: bool) -> ModelBatchInputs:
    """The two-sample batch whose frames carry the given key frame flags."""
    gt_batch = _batch_inputs().multi_task_gt_batch._replace(
        frame_meta_batch=FrameMetaBatch(
            ego2globals=torch.eye(4).repeat(2, 1, 1),
            scene_tokens=["scene", "scene"],
            timestamps=torch.tensor([0.0, 0.1], dtype=torch.float64),
            lanelet_map_paths=[None, None],
            key_frames=list(key_frames),
        )
    )
    return ModelBatchInputs.from_gt_batch(gt_batch)


class TestUnsupervisedFrames(unittest.TestCase):
    """A step over frames between key frames, which carry no annotations."""

    def test_a_step_takes_them_only_for_a_model_that_skips_them(self) -> None:
        """
        Input: a batch holding a frame between key frames, stepped by a model computing its
        losses on every frame and by one whose losses skip the unannotated frames.
        Expected: the frame carries no annotations, so only the second model takes it.
        Check: a ValueError for the first model, a loss for the second.
        """
        batch = _with_key_frames(True, False)
        model = _StreamingModel()
        model.log_dict = lambda values, batch_size, **kwargs: None
        with self.assertRaisesRegex(ValueError, "computes its losses on every frame"):
            model.validation_step(batch, batch_idx=0)

        model = _KeyFrameStreamingModel()
        model.log_dict = lambda values, batch_size, **kwargs: None
        model.validation_step(batch, batch_idx=0)
        model.validation_step(_with_key_frames(True, True), batch_idx=0)

    def test_a_test_run_on_them_is_refused_at_setup(self) -> None:
        """
        Input: a datamodule whose test source serves frames between key frames, set up for a
          test by a model computing its losses on every frame and by one whose losses skip the
          unannotated frames, and for fitting by the first model.
        Expected: the first model cannot test on such frames, so its test setup is refused
          before any record is read, the other setups pass.
        Check: a ValueError naming the source for the first test setup only.
        """
        datamodule = _without_sources(StreamingDataModule)
        datamodule.sources = {
            "streamed": SimpleNamespace(
                dataset=lambda split: object(),
                database=SimpleNamespace(
                    serves_non_key_frames=lambda split: split == SplitType.TEST
                ),
            )
        }
        model = _PointSumModel()
        _attach_trainer(model, datamodule)
        with self.assertRaisesRegex(ValueError, r"sources \['streamed'\] serve frames between"):
            model.setup("test")
        model.setup("fit")

        model = _KeyFrameStreamingModel()
        _attach_trainer(model, datamodule)
        model.setup("test")

    def test_the_logged_batch_size_counts_the_key_frames_only(self) -> None:
        """
        Input: batches of one key frame and one frame between key frames, of frames between key
        frames only, and of key frames only.
        Expected: the logged batch size counts the key frames, zero when there are none.
        Check: the supervised mask and the count of each batch.
        """
        cases = (((True, False), [True, False]), ((False, False), [False, False]))
        cases += (((True, True), [True, True]),)
        for key_frames, expected in cases:
            with self.subTest(key_frames=key_frames):
                gt_batch = _with_key_frames(*key_frames).multi_task_gt_batch
                self.assertEqual(gt_batch.supervised_mask().tolist(), expected)
                self.assertEqual(gt_batch.num_supervised_samples(), sum(expected))


def test_setup_ignores_the_datamodule_for_a_model_without_memory() -> None:
    """
    Input: a model without memory set up without a datamodule.
    Expected: only a model that sets ``requires_streaming`` needs a streaming datamodule, so the
    check is skipped.
    Check: ``setup`` returns without raising.
    """
    model = _PointSumModel()
    _attach_trainer(model, None)

    model.setup("fit")


class _Offsets(AnchorBase):
    """Three offsets derived from the data, counting their builds."""

    name = "offsets"
    task_types = ()

    def __init__(self, cache_path: str) -> None:
        super().__init__(cache_path, (3,), trainable=False)
        self.builds = 0

    def hash_repr(self) -> str:
        return "_Offsets()"

    def build(self, datasets: Any) -> Float[np.ndarray, "3"]:
        self.builds += 1
        return np.arange(3.0)


class _OffsetModel(_PointSumModel):
    """A model whose head holds offsets derived from the data."""

    def __init__(self, cache_path: Path) -> None:
        super().__init__()
        self.head = torch.nn.Module()
        self.head.offsets = _Offsets(str(cache_path))


def _attach_split(model: ModuleBaseModel) -> None:
    """Attach a stand-in trainer whose DataModule serves a fixed training split."""
    datamodule = DataModule.__new__(DataModule)
    datamodule.splitter = "splitter"
    datamodule.split_datasets = lambda split: [(SimpleNamespace(database_hash="db"), None)]
    _attach_trainer(model, datamodule)


class TestAnchorFilling(unittest.TestCase):
    """The model builds the anchors its heads lack once and fills them on every rank."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache_path = Path(tmp.name)

    def test_a_model_trained_from_scratch_builds_its_anchors_once_and_fills_them(self) -> None:
        """
        Input: two models whose head lacks anchors, prepared and configured like two runs.
        Expected: the first preparation builds the anchors into the cache, every configuration
          fills the head from there, filled anchors need nothing more.
        """
        first, second = _OffsetModel(self.cache_path), _OffsetModel(self.cache_path)
        for model in (first, second):
            _attach_split(model)
            model.prepare_data()
            model.configure_model()
            model.configure_model()

        self.assertEqual(first.head.offsets.builds, 1)
        self.assertEqual(second.head.offsets.builds, 0)
        torch.testing.assert_close(second.head.offsets.anchors, torch.arange(3.0))
        self.assertTrue(bool(second.head.offsets.ready))

    def test_a_model_from_weights_reads_no_anchor_cache(self) -> None:
        """
        Input: a model whose head took its anchors from the weights of another one.
        Expected: preparation and configuration leave the anchors alone and need no datamodule.
        """
        trained = _OffsetModel(self.cache_path)
        trained.head.offsets.anchors.fill_(7.0)
        trained.head.offsets.ready.fill_(True)
        model = _OffsetModel(self.cache_path)
        model.load_state_dict(trained.state_dict())
        _attach_trainer(model, None)

        model.prepare_data()
        model.configure_model()

        self.assertEqual(model.head.offsets.builds, 0)
        self.assertEqual(list(self.cache_path.iterdir()), [])
        torch.testing.assert_close(model.head.offsets.anchors, torch.full((3,), 7.0))

    def test_a_model_without_a_datamodule_cannot_build_its_anchors(self) -> None:
        """
        Input: a model whose head lacks anchors, prepared by a trainer without a DataModule.
        Expected: ValueError naming the missing DataModule, the anchors need its data.
        """
        model = _OffsetModel(self.cache_path)
        _attach_trainer(model, None)

        with self.assertRaisesRegex(ValueError, "the trainer needs a DataModule, got NoneType"):
            model.prepare_data()

    def test_a_model_without_anchors_needs_no_datamodule(self) -> None:
        """
        Input: a model without anchors, prepared and configured without a datamodule.
        Expected: both hooks return without reading data.
        """
        model = _PointSumModel()
        _attach_trainer(model, None)

        model.prepare_data()
        model.configure_model()
