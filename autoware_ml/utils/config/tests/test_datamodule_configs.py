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
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary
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


class TestDetection2DDatasetConfigs(unittest.TestCase):
    """The 2D detection dataset configs of the T4 datamodule."""

    def test_build_a_dataset_serving_each_camera_with_its_2d_boxes(self) -> None:
        """
        Input: the train and test 2D detection dataset configs, composed with a taxonomy, a
        database and no transforms.
        Expected: each builds a T4Dataset that serves the six cameras one by one with up to
        100 boxes each, and a 2D detection task of the object_ann source with the taxonomy.
        Check: the camera sources, the box limit and the task builder of each dataset.
        """
        register_config_resolvers(Settings())
        taxonomy = LabelTaxonomy(LabelVocabulary({"car": "car"}), ("car",), {"car": "car"}, -1)
        for split in ("train", "test"):
            with self.subTest(split=split):
                ConfigStore.instance().store(
                    name=f"detection2d_{split}_dataset",
                    node={
                        "defaults": [
                            {
                                "/datamodule/t4dataset/datasets/detection2d@dataset": (
                                    f"default_detection2d_{split}_dataset"
                                )
                            },
                            "_self_",
                        ],
                        "database": {
                            "root_path": "/data/t4dataset",
                            "lidar_intensity_scale": 255.0,
                        },
                        "dataset": {"transforms": None},
                        "taxonomy": {"detection2d": None},
                    },
                    package="_global_",
                )
                GlobalHydra.instance().clear()
                with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_ROOT)):
                    cfg = compose(config_name=f"detection2d_{split}_dataset")

                dataset = hydra.utils.instantiate(
                    cfg.dataset, dataset_tasks={"detection2d": {"taxonomy": taxonomy}}
                )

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
                self.assertEqual(build_task.keywords["box2d_sources"], ["object_ann"])
                self.assertIs(build_task.keywords["taxonomy"], taxonomy)


if __name__ == "__main__":
    unittest.main()
