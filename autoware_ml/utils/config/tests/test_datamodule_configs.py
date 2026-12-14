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

"""Unit tests for the datamodule configs a model config composes."""

from __future__ import annotations

import inspect
import unittest

import hydra
from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from autoware_ml.utils.config.resolvers import register_config_resolvers
from autoware_ml.utils.config.settings import CONFIGS_ROOT, Settings
from autoware_ml.utils.config.tests.config_roots import SEARCHPATH_OVERRIDE
from autoware_ml.datamodule.common.detection2d import Detection2DTask
from autoware_ml.datamodule.streaming_data_module import StreamingDataModule
from autoware_ml.datamodule.t4dataset.dataset import T4Dataset
from autoware_ml.types.tasks import TaskType

# An experiment composing a database datamodule, which does not stream.
EXPERIMENT = "tasks/detection3d/centerpoint/t4dataset/voxel024_second_secfpn_b16_30e_t4dataset_120m"


def compose_streaming_experiment(experiment: str) -> DictConfig:
    """
    Compose an experiment with the streaming config after it, as a temporal model's config does.

    The two are composed by the defaults list of a primary config held in the config store.

    Args:
      experiment: Experiment config to compose, relative to the config roots.

    Returns:
      DictConfig: The composed experiment.
    """
    register_config_resolvers(Settings())
    ConfigStore.instance().store(
        name="streaming_experiment",
        node={
            "defaults": [
                f"/{experiment}",
                {"/datamodule/streaming@datamodule": "default_streaming_datamodule"},
                "_self_",
            ]
        },
        package="_global_",
    )
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_ROOT)):
        cfg = compose(
            config_name="streaming_experiment",
            overrides=[SEARCHPATH_OVERRIDE],
            return_hydra_config=True,
        )
    HydraConfig.instance().set_config(cfg)
    return cfg


class TestStreamingDataModuleConfig(unittest.TestCase):
    """The streaming config layered on the database datamodule of an experiment."""

    def test_turns_the_database_datamodule_into_a_streaming_one(self) -> None:
        """
        Input: an experiment whose database datamodule is followed by the streaming config.
        Expected: the streaming config swaps the class for StreamingDataModule and passes it
        the experiment seed, keeping the sources and dataloaders of the database datamodule,
        so the composed node holds exactly the arguments StreamingDataModule takes.
        Check: the class the node instantiates, its seed and its keys against the parameters
        of the constructor.
        """
        cfg = compose_streaming_experiment(EXPERIMENT)

        datamodule = cfg.datamodule
        arguments = set(datamodule) - {"_target_", "_convert_"}
        parameters = set(inspect.signature(StreamingDataModule.__init__).parameters) - {"self"}
        self.assertIs(hydra.utils.get_class(datamodule._target_), StreamingDataModule)
        self.assertEqual(datamodule.seed, cfg.seed)
        self.assertEqual(arguments, parameters)


class TestDetection2DDatamoduleConfig(unittest.TestCase):
    """The 2D detection datamodule config of T4 and its dataset configs."""

    def test_builds_datasets_serving_each_camera_with_its_2d_boxes(self) -> None:
        """
        Test that the 2D detection datamodule config builds the train and test datasets.

        Input: the datamodule config t4dataset/default_detection2d_datamodule, composed with a
            database, no transforms and a taxonomy group holding a distinct sentinel per task.
        Expected: the train and test datasets are T4Datasets serving the six cameras one by
            one with up to 100 boxes each, and their 2D detection task takes the detection2d
            taxonomy; the main source reads them.
        Check: the camera sources, the box limit and the task builder of each dataset, and the
            datasets the main source names.
        """
        register_config_resolvers(Settings())
        ConfigStore.instance().store(
            name="detection2d_datamodule",
            node={
                "defaults": [
                    {"/datamodule@datamodule": "t4dataset/default_detection2d_datamodule"},
                    "_self_",
                ],
                "database": {"root_path": "/data/t4dataset", "lidar_intensity_scale": 255.0},
                "datasets": {"train": {"transforms": None}, "test": {"transforms": None}},
                "taxonomy": {
                    "detection2d": "detection2d-taxonomy",
                    "detection3d": "detection3d-taxonomy",
                },
            },
            package="_global_",
        )
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_ROOT)):
            cfg = compose(config_name="detection2d_datamodule", overrides=[SEARCHPATH_OVERRIDE])

        self.assertEqual(cfg.datamodule.sources.main.train_dataset, cfg.datasets.train)
        self.assertEqual(cfg.datamodule.sources.main.test_dataset, cfg.datasets.test)
        for split in ("train", "test"):
            with self.subTest(split=split):
                dataset = hydra.utils.instantiate(cfg.datasets[split])

                self.assertIsInstance(dataset, T4Dataset)
                self.assertEqual(
                    dataset.camera_sources,
                    (
                        "CAM_FRONT",
                        "CAM_FRONT_LEFT",
                        "CAM_FRONT_RIGHT",
                        "CAM_BACK",
                        "CAM_BACK_LEFT",
                        "CAM_BACK_RIGHT",
                    ),
                )
                self.assertEqual(dataset.max_num_2d_gt_bboxes, 100)
                build_task = dataset.task_builders[TaskType.DETECTION2D]
                self.assertIs(build_task.func, Detection2DTask)
                self.assertEqual(build_task.keywords["taxonomy"], "detection2d-taxonomy")


if __name__ == "__main__":
    unittest.main()
