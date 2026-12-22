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

"""The database configs compose the box pipelines they opt into."""

from __future__ import annotations

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

from autoware_ml.utils.config.resolvers import register_config_resolvers
from autoware_ml.utils.config.settings import CONFIGS_ROOT, Settings
from autoware_ml.utils.config.tests.config_roots import SEARCHPATH_OVERRIDE


def _compose_database(name: str) -> DictConfig:
    """Compose a T4 database config the way an experiment selects it."""
    register_config_resolvers(Settings())
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_ROOT)):
        cfg = compose(
            config_name=None,
            overrides=[SEARCHPATH_OVERRIDE, f"+database@database=t4dataset/{name}"],
        )
    return cfg.database


def test_a_t4_database_reads_no_2d_boxes_by_default() -> None:
    """Test that a T4 database that does not opt in reads no 2D boxes.

    Input: the T4 database of the external configs, which only includes t4dataset_common.
    Expected: box2d_pipelines is null, so the object_ann table is not read.
    Check: the composed box2d_pipelines.
    """
    assert _compose_database("t4dataset_base").box2d_pipelines is None


def test_a_t4_database_opts_into_the_2d_boxes_as_the_docs_say() -> None:
    """Test that the defaults entry of the docs gives a database the 2D box pipelines.

    Input: a database that adds the entry of docs/databases/t4dataset.md after
    t4dataset_common, whose box2d_pipelines: null would otherwise override it.
    Expected: the default 2D pipelines, a label resolver over the vocabulary of the database.
    Check: the target of each pipeline and the vocabulary the resolver reads.
    """
    database = _compose_database("t4dataset_detection2d")

    assert [pipeline._target_ for pipeline in database.box2d_pipelines] == [
        "autoware_ml.databases.box2d_pipelines.box2d_label_resolver.Box2DLabelResolver"
    ]
    assert OmegaConf.to_container(
        database.box2d_pipelines[0].vocabulary, resolve=True
    ) == OmegaConf.to_container(database.vocabulary, resolve=True)
