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

"""Every runnable experiment config composes and builds its model and pipelines."""

from __future__ import annotations

import inspect

import hydra
import pytest
from omegaconf import OmegaConf

from autoware_ml.quantization.config import QuantizationConfig
from autoware_ml.quantization.plan import prepare_quantized_tree
from autoware_ml.utils.config.tests.config_roots import compose_task, task_config_names
from autoware_ml.utils.deploy import validate_onnx_names_not_configured

# Building blocks and bases are not runnable on their own, only the leaves are.
_BLOCKS = (
    "base",
    "large",
    "bev_neck",
    "encoder",
    "seg3d_head",
    "focal2d_head",
    "voxel_encoder",
    "default_task",
)
EXPERIMENT_CONFIGS = [
    name for name in task_config_names() if not name.rsplit("/", 1)[-1].startswith(_BLOCKS)
]


@pytest.mark.parametrize("config_name", EXPERIMENT_CONFIGS)
def test_every_experiment_instantiates_its_model_and_pipelines(config_name: str) -> None:
    cfg = compose_task(config_name)

    data_preprocessor = hydra.utils.instantiate(cfg.data_preprocessor)
    hydra.utils.instantiate(cfg.datasets.train.transforms)
    hydra.utils.instantiate(cfg.datasets.test.transforms)
    hydra.utils.instantiate(cfg.model, data_preprocessor=data_preprocessor)


@pytest.mark.parametrize("config_name", EXPERIMENT_CONFIGS)
def test_every_warmup_decay_schedule_spans_the_training_epochs(config_name: str) -> None:
    # The scheduler is a partial, so a `???` epoch count only surfaces when training starts, and
    # a schedule shorter than the run keeps evaluating the cosine past its end and climbs back
    # towards the peak learning rate. Every leaf therefore sets both counts to add up to
    # trainer.max_epochs. A top-level `scheduler` key is read by nothing and is a misplaced one.
    cfg = compose_task(config_name)
    scheduler = cfg.model.get("scheduler")
    if scheduler is None or "warmup_epochs" not in scheduler or "decay_epochs" not in scheduler:
        return

    assert not OmegaConf.is_missing(scheduler, "warmup_epochs"), "warmup_epochs is `???`"
    assert not OmegaConf.is_missing(scheduler, "decay_epochs"), "decay_epochs is `???`"
    assert scheduler.warmup_epochs + scheduler.decay_epochs == cfg.trainer.max_epochs
    assert cfg.get("scheduler") is None, "a top-level `scheduler` key is read by nothing"


@pytest.mark.parametrize("config_name", EXPERIMENT_CONFIGS)
def test_every_database_config_names_only_arguments_of_its_database(config_name: str) -> None:
    # The database is built from the records on disk, so the model and pipeline test above does
    # not build it. A key its class does not take only fails when a run reads the records.
    database = compose_task(config_name).database
    parameters = inspect.signature(hydra.utils.get_class(database._target_)).parameters

    assert set(database) - {"_target_", "_convert_"} <= set(parameters)


@pytest.mark.parametrize("config_name", EXPERIMENT_CONFIGS)
def test_every_experiment_leaves_the_onnx_tensor_names_to_the_export_spec(config_name: str) -> None:
    """Test that every experiment passes the ONNX name check of the deploy command.

    Input: the composed config of every experiment.
    Expected: ``autoware-ml deploy`` refuses tensor names and dynamic axes under
    ``deploy.onnx`` before the run starts, since the export spec declares them, so no
    experiment configures them.
    Check: ``validate_onnx_names_not_configured`` accepts the ``deploy.onnx`` of the config.
    """
    validate_onnx_names_not_configured(compose_task(config_name).deploy.onnx)


@pytest.mark.parametrize("config_name", EXPERIMENT_CONFIGS)
def test_every_quantization_section_prepares_the_model_it_configures(config_name: str) -> None:
    """Test that every enabled ``quantization`` section fits the model of its experiment.

    Input: the composed config of every experiment that enables quantization, and its model.
    Expected: the model declares quantization rules, every ``skip_quantize`` pattern matches a
    module, and at least one module is converted.
    Check: ``prepare_quantized_tree`` succeeds and records a ``replace_module`` decision.
    """
    cfg = compose_task(config_name)
    if cfg.get("quantization") is None or not cfg.quantization.enabled:
        return

    model = hydra.utils.instantiate(
        cfg.model, data_preprocessor=hydra.utils.instantiate(cfg.data_preprocessor)
    )
    config = QuantizationConfig.from_dict(OmegaConf.to_container(cfg.quantization, resolve=True))
    prepared = prepare_quantized_tree(model, config)

    transforms = {decision.transform for decision in prepared.placement_record.decisions}
    assert "replace_module" in transforms
