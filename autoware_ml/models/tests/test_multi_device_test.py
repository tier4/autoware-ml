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

"""A test run on several devices, through the trainer, the datamodule and the metric suites."""

from __future__ import annotations

import unittest
from typing import Any

import lightning as L
import torch
from torch.utils.data import Dataset

from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.dataclasses.geometry.point_clouds import PointCloudGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.datamodule.data_module import DataLoaderConfig, DataModule
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.segmentation3d.calibration import CalibrationError
from autoware_ml.metrics.segmentation3d.error_clusters import ErrorClusters
from autoware_ml.metrics.segmentation3d.frame_count import FrameCount
from autoware_ml.metrics.segmentation3d.point_cloud import Segmentation3DPointCloudMetricSuite
from autoware_ml.metrics.tests.eval_output_fixtures import (
    segmentation_eval_output,
    segmentation_frame,
)
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.types.dataset import SplitType
from autoware_ml.utils.tests.distributed_fixtures import GLOO_AVAILABLE

_NUM_FRAMES = 9
_BATCH_SIZE = 2
_POINTS_PER_FRAME = 50


class _Frames(Dataset):
    """Frames of random points, drawn from the index of the frame."""

    def __len__(self) -> int:
        return _NUM_FRAMES

    def __getitem__(self, index: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(index)
        return torch.rand((_POINTS_PER_FRAME, 4), generator=generator) * 20.0

    @staticmethod
    def collate_fn(frames: list[torch.Tensor]) -> ModelGTBatch:
        """Join the points of the frames.

        Args:
            frames: Points of every frame.

        Returns:
            The batch.
        """
        num_frames = len(frames)
        return ModelGTBatch(
            point_cloud_gt_batch=PointCloudGTBatch(
                points=torch.cat(frames),
                batch_indices=torch.arange(num_frames, dtype=torch.int32).repeat_interleave(
                    _POINTS_PER_FRAME
                ),
                batch_size=num_frames,
                timestamp_difference_dim=-1,
            ),
            detection3d_gt_batch=None,
            segmentation3d_gt_batch=None,
            image_gt_batch=None,
            padding_mask=torch.zeros(num_frames, dtype=torch.bool),
        )


class _FramesDataModule(DataModule):
    """The datamodule over the frames above, without the databases it would read them from."""

    def __init__(self) -> None:
        L.LightningDataModule.__init__(self)
        self.datasets = {SplitType.TEST: _Frames()}
        self.sources = {}
        self.test_dataloader_config = DataLoaderConfig(batch_size=_BATCH_SIZE, num_workers=0)

    def prepare_data(self) -> None:
        """Nothing to prepare."""

    def setup(self, stage: str) -> None:
        """The split is set.

        Args:
            stage: Ignored.
        """


class _ThresholdModel(ModuleBaseModel):
    """Classify a point by its last channel, the ground truth by its first."""

    def __init__(self) -> None:
        super().__init__(
            log_dict_configs=LogDictConfigs(prog_bar=False),
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
            metric_suites=[
                Segmentation3DPointCloudMetricSuite(
                    components=[
                        FrameCount(stages=["test"]),
                        ErrorClusters(stages=["test"]),
                        CalibrationError(stages=["test"]),
                    ],
                    num_classes=2,
                )
            ],
        )

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> torch.Tensor:
        """Scores of both classes per point."""
        points = multi_task_batch_inputs.multi_task_gt_batch.point_cloud_gt_batch.points
        return torch.stack([10.0 - points[:, 3], points[:, 3] - 10.0], dim=1).softmax(dim=1)

    def compute_metrics(
        self, multi_task_batch_inputs: ModelBatchInputs, multi_task_outputs: torch.Tensor
    ) -> dict[str, Any]:
        """The mean score as the loss."""
        return {"loss": multi_task_outputs[:, 1].mean()}

    def decode_outputs(self, multi_task_batch_inputs: ModelBatchInputs, outputs: Any) -> Any:
        """The scores as they are."""
        return outputs

    def build_eval_output(self, batch: ModelBatchInputs, predictions: torch.Tensor) -> EvalOutput:
        """One segmentation frame per sample."""
        points = batch.multi_task_gt_batch.point_cloud_gt_batch.points
        return segmentation_eval_output(
            [
                segmentation_frame(
                    pred=scores.argmax(dim=1),
                    target=(frame[:, 0] > 10.0).long(),
                    coord=frame[:, :3],
                    scores=scores,
                )
                for frame, scores in zip(
                    points.split(_POINTS_PER_FRAME), predictions.split(_POINTS_PER_FRAME)
                )
            ]
        )


def _test_run(devices: int) -> dict[str, float]:
    """Run the test loop on CPU processes and return what it logged."""
    trainer = L.Trainer(
        accelerator="cpu",
        devices=devices,
        strategy="ddp_spawn" if devices > 1 else "auto",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    (logged,) = trainer.test(_ThresholdModel(), datamodule=_FramesDataModule(), verbose=False)
    return logged


@unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
class TestMultiDeviceTest(unittest.TestCase):
    """The test loop on one and on several devices."""

    def test_two_devices_log_what_one_logs(self) -> None:
        """
        Input: nine frames in batches of two, the last one short, tested by one process and by
        two, which run two and three batches.
        Expected: the loop finishes although the ranks run different numbers of batches, no
        frame is repeated, and both runs log the same keys and values. The loss is a float32
        mean over the ranks, so its last digit depends on the order of the sum.
        Check: nine frames counted, equal keys, equal metrics and a loss within float32 rounding.
        """
        one, two = _test_run(devices=1), _test_run(devices=2)

        self.assertEqual(one["test/seg3d_pt/num_frames"], _NUM_FRAMES)
        self.assertGreater(one["test/seg3d_pt/error_cluster_count"], 0.0)
        self.assertEqual(one.keys(), two.keys())
        self.assertAlmostEqual(one.pop("test/loss"), two.pop("test/loss"), places=6)
        for key, value in one.items():
            torch.testing.assert_close(two[key], value, rtol=0.0, atol=0.0, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
