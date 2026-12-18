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

import functools
import inspect
import unittest

import hydra
from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.datamodule.common.motion import MotionTask
from autoware_ml.utils.config.resolvers import register_config_resolvers
from autoware_ml.utils.config.settings import CONFIGS_ROOT, Settings
from autoware_ml.utils.config.tests.config_roots import SEARCHPATH_OVERRIDE
from autoware_ml.datamodule.streaming_data_module import StreamingDataModule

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


class TestMotionTaskConfig(unittest.TestCase):
    """The T4Dataset motion task config, composed with a detection taxonomy."""

    def test_composes_and_instantiates_the_motion_task(self) -> None:
        """
        Input: the default motion task config at ``task`` and a detection taxonomy at
        ``taxonomy.detection3d``, the node a T4Dataset experiment composes them to.
        Expected: the node instantiates a partial MotionTask whose keywords are exactly the
        keyword-only parameters of the task, the taxonomy instantiated.
        Check: the partial function, its keyword names and the taxonomy type.
        """
        register_config_resolvers(Settings())
        ConfigStore.instance().store(
            name="motion_task",
            node={
                "defaults": [
                    {
                        "/database/t4dataset/taxonomy/detection3d@taxonomy.detection3d": "default_coarse"
                    },
                    {"/datamodule/t4dataset/datasets/motion@task": "default_motion"},
                    "_self_",
                ]
            },
            package="_global_",
        )
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_ROOT)):
            cfg = compose(
                config_name="motion_task",
                overrides=[
                    SEARCHPATH_OVERRIDE,
                    "taxonomy.detection3d.class_names=[car,truck,bus,motorcycle,bicycle,pedestrian,animal,barrier,traffic_cone,debris]",
                ],
            )

        task = hydra.utils.instantiate(cfg.task)

        parameters = inspect.signature(MotionTask.__init__).parameters.values()
        keyword_only = {p.name for p in parameters if p.kind is inspect.Parameter.KEYWORD_ONLY}
        self.assertIsInstance(task, functools.partial)
        self.assertIs(task.func, MotionTask)
        self.assertEqual(set(task.keywords), keyword_only)
        self.assertIsInstance(task.keywords["taxonomy"], LabelTaxonomy)


if __name__ == "__main__":
    unittest.main()
