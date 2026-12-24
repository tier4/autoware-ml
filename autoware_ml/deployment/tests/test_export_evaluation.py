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

"""Unit tests for the evaluation step of a deploy."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, call

from omegaconf import OmegaConf
from pydantic import ValidationError
import tensorrt
import torch

from autoware_ml.datamodule.data_module import DataLoaderConfig, DataModule
from autoware_ml.deployment.evaluation.export_evaluation import (
    EvaluationConfig,
    check_export_can_be_evaluated,
    evaluate_export,
)
from autoware_ml.deployment.evaluation.report import EvaluationBackend
from autoware_ml.deployment.tests.evaluation_fixtures import (
    ScaleWithDropout,
    ToyEvalModel,
    UnscoredModel,
    ValidationModel,
    build_scale_engine,
    toy_split,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.types.dataset import SplitType
from autoware_ml.utils.config.settings import CONFIGS_ROOT

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")

_LOGGER = "autoware_ml.deployment.evaluation.export_evaluation"

_CPU = torch.device("cpu")


def _datamodule(validation_dataloader: DataLoaderConfig | None = None) -> MagicMock:
    """Build a stand-in for the data module of a deploy, which serves the toy split.

    Args:
        validation_dataloader: The dataloader settings of the validation split, if any.

    Returns:
        The stand-in, whose dataloader settings of the test split shuffle batches of 16.
    """
    datamodule = MagicMock(spec=DataModule)
    datamodule.test_dataloader_config = DataLoaderConfig(batch_size=16, num_workers=3, shuffle=True)
    datamodule.validation_dataloader_config = validation_dataloader
    datamodule.split_datasets.return_value = [("toy database", "toy dataset")]
    datamodule.build_dataloader.return_value = toy_split()
    return datamodule


class _NoGraphsModel(ToyEvalModel):
    """A model that keeps the base class's ``deployment_graphs()``, which declares none."""

    deployment_graphs = ModuleBaseModel.deployment_graphs


class _NoDecodingModel(ToyEvalModel):
    """A model that keeps the base class's ``decode_deployed_outputs()``."""

    decode_deployed_outputs = ModuleBaseModel.decode_deployed_outputs


class TestEvaluationConfig(unittest.TestCase):
    """The ``deploy.evaluation`` section is parsed strictly."""

    def test_a_config_without_the_section_is_disabled_with_the_defaults(self) -> None:
        """Test that a deploy config that says nothing about the evaluation leaves it off.

        Input: a deploy config without the section, with the TensorRT export disabled.
        Expected: disabled; the whole test split.
        Check: every field.
        """
        cfg = EvaluationConfig.from_deploy_cfg(OmegaConf.create({"tensorrt": {"enabled": False}}))
        self.assertEqual(cfg, EvaluationConfig(enabled=False, split="test", num_samples=-1))

    def test_an_unknown_key_and_values_that_score_nothing_are_refused(self) -> None:
        """Test that a section that would silently not do what it says is refused.

        Input: ``samples`` for ``num_samples``, the training split, a limit of zero samples
            and a negative one.
        Expected: each is a validation error.
        Check: ``ValidationError`` for every case.
        """
        sections = (
            {"samples": 10},
            {"split": "train"},
            {"num_samples": 0},
            {"num_samples": -2},
        )
        for section in sections:
            with self.subTest(section=section), self.assertRaises(ValidationError):
                EvaluationConfig.model_validate(section)

    def test_the_default_deploy_config_lists_every_key_disabled(self) -> None:
        """Test that the bundled default config lists every key of the section, disabled.

        Input: ``configs/defaults/modules/deploy.yaml``.
        Expected: the section holds every field of the model with its default, so each can be
            overridden on the command line.
        Check: the section equals the fields of the default model.
        """
        defaults = OmegaConf.load(CONFIGS_ROOT / "defaults/modules/deploy.yaml")
        self.assertEqual(
            OmegaConf.to_container(defaults.deploy.evaluation), EvaluationConfig().model_dump()
        )

    def test_enabled_needs_the_tensorrt_engines(self) -> None:
        """Test that the evaluation cannot be enabled without engines to score.

        Input: the evaluation on the validation split, with the TensorRT export disabled and
            then enabled.
        Expected: ValueError that names both sections; the enabled export parses.
        Check: the error message and the parsed split.
        """
        section = {"enabled": True, "split": "val"}
        disabled = OmegaConf.create({"tensorrt": {"enabled": False}, "evaluation": section})
        with self.assertRaisesRegex(ValueError, "deploy.evaluation.*deploy.tensorrt is disabled"):
            EvaluationConfig.from_deploy_cfg(disabled)
        enabled = OmegaConf.create({"tensorrt": {"enabled": True}, "evaluation": section})
        self.assertIs(EvaluationConfig.from_deploy_cfg(enabled).split, EvalStage.VAL)


class TestCheckExportCanBeEvaluated(unittest.TestCase):
    """An evaluation that could not score anything is refused before the export."""

    def setUp(self) -> None:
        """Build the toy graph module and the enabled section on the test split."""
        self.module = ScaleWithDropout()
        self.cfg = EvaluationConfig(enabled=True)

    def test_a_model_and_a_split_that_can_be_scored_pass(self) -> None:
        """Test that a model with graphs, a decoding and a suite passes on a configured split.

        Input: the toy model and a data module with test dataloader settings.
        Expected: no error.
        Check: the call returns.
        """
        check_export_can_be_evaluated(self.cfg, ToyEvalModel(self.module, _CPU), _datamodule())

    def test_a_model_that_cannot_be_scored_is_refused(self) -> None:
        """Test that each missing piece of the model is named.

        Input: a model without deployment graphs, one without ``decode_deployed_outputs()`` and
            one whose metric suite reports at no stage.
        Expected: ValueError naming the section and what the model lacks.
        Check: the error message of each.
        """
        cases = (
            (_NoGraphsModel, "deploy.evaluation needs the deployment graphs of _NoGraphsModel"),
            (_NoDecodingModel, "deploy.evaluation .*_NoDecodingModel.* implement decode_deployed"),
            (UnscoredModel, "deploy.evaluation .*UnscoredModel has no metric suite .* at test"),
        )
        for model_type, message in cases:
            with self.subTest(model=model_type.__name__):
                with self.assertRaisesRegex(ValueError, message):
                    check_export_can_be_evaluated(
                        self.cfg, model_type(self.module, _CPU), _datamodule()
                    )

    def test_a_split_the_data_module_cannot_load_is_refused(self) -> None:
        """Test that the split needs dataloader settings and a dataset source.

        Input: the validation split, a model whose suite reports at that stage only, and a data
            module without settings for the split, one without a source for it and one with
            both.
        Expected: ValueError naming the missing settings, then the missing source; the third
            passes.
        Check: the error messages, the split asked for, and that the third call returns.
        """
        cfg = EvaluationConfig(enabled=True, split="val")
        model = ValidationModel(self.module, _CPU)
        with self.assertRaisesRegex(ValueError, "no dataloader settings for it"):
            check_export_can_be_evaluated(cfg, model, _datamodule())
        unserved = _datamodule(DataLoaderConfig())
        unserved.split_datasets.return_value = []
        with self.assertRaisesRegex(ValueError, "no dataset source of the data module serves it"):
            check_export_can_be_evaluated(cfg, model, unserved)
        unserved.split_datasets.assert_called_once_with(SplitType.VAL)
        check_export_can_be_evaluated(cfg, model, _datamodule(DataLoaderConfig()))


@REQUIRES_CUDA
class TestEvaluateExport(unittest.TestCase):
    """The evaluation step scores the built engines on the configured split."""

    def setUp(self) -> None:
        """Export the toy graph and build its engine in a fresh artifacts directory."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.artifacts_dir = Path(directory.name)
        self.module = ScaleWithDropout()
        build_scale_engine(self.module, self.artifacts_dir)
        self.model = ToyEvalModel(self.module, torch.device("cuda"))
        self.datamodule = _datamodule(DataLoaderConfig(batch_size=8))

    def test_the_split_is_loaded_in_order_one_sample_per_batch_and_scored(self) -> None:
        """Test that the step loads the test split in order, one sample per batch, and scores it.

        Input: the engine of the toy module, the default section, enabled, and a test split of
            12 samples whose dataloader settings say 16 per batch, shuffled, with 3 workers.
        Expected: the data module builds the test split, then its dataloader with batch size 1,
            no shuffle, and the other settings kept; both backends score 12 samples without
            error.
        Check: the calls the data module got and the two results.
        """
        results = evaluate_export(
            EvaluationConfig(enabled=True), self.model, self.datamodule, self.artifacts_dir
        )
        self.assertEqual(
            self.datamodule.method_calls,
            [
                call.split_datasets(SplitType.TEST),
                call.build_dataloader(
                    SplitType.TEST, DataLoaderConfig(batch_size=1, num_workers=3)
                ),
            ],
        )
        self.assertEqual(
            [result.backend for result in results],
            [EvaluationBackend.DEPLOYED_TORCH, EvaluationBackend.TENSORRT],
        )
        for result in results:
            self.assertEqual((result.split, result.num_samples), (EvalStage.TEST, 12))
            self.assertEqual(result.log_dict()[f"test/{result.backend.value}/toy/error"], 0.0)

    def test_the_engines_are_loaded_with_the_configured_plugin_libraries(self) -> None:
        """Test that the step hands its plugin libraries to the engine runner.

        Input: the engine of the toy module and a plugin library that was never built.
        Expected: FileNotFoundError naming the library, raised before the split is built.
        Check: the error message and that the data module built no split.
        """
        missing = self.artifacts_dir / "missing_plugins.so"
        with self.assertRaisesRegex(FileNotFoundError, "plugin library not found.*missing_plugins"):
            evaluate_export(
                EvaluationConfig(enabled=True),
                self.model,
                self.datamodule,
                self.artifacts_dir,
                plugin_libraries=(str(missing),),
            )
        self.datamodule.split_datasets.assert_not_called()

    def test_the_results_are_written_next_to_the_engines(self) -> None:
        """Test that the step writes its settings and both results to ``evaluation.json``.

        Input: the validation split, limited to six samples, and a model whose suite reports at
            that stage only.
        Expected: the dataloader of the validation split, with batch size 1; the file holds the
            settings (batch size, GPU and TensorRT version) and the entries of the two backends
            on six ``val`` samples with their metrics; its path is logged.
        Check: the call that built the dataloader, the logged path, and the parsed file against
            the configuration and the returned results.
        """
        cfg = EvaluationConfig(enabled=True, split="val", num_samples=6)
        model = ValidationModel(self.module, torch.device("cuda"))
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            results = evaluate_export(cfg, model, self.datamodule, self.artifacts_dir)
        path = self.artifacts_dir / "evaluation.json"
        self.assertIn(str(path), logs.output[-1])
        self.datamodule.build_dataloader.assert_called_once_with(
            SplitType.VAL, DataLoaderConfig(batch_size=1)
        )
        written = json.loads(path.read_text())
        self.assertEqual(
            written["settings"],
            {
                "batch_size": 1,
                "device": torch.cuda.get_device_name(model.device),
                "tensorrt_version": tensorrt.__version__,
            },
        )
        entries = written["results"]
        self.assertEqual([entry["backend"] for entry in entries], ["deployed_torch", "tensorrt"])
        for entry, result in zip(entries, results, strict=True):
            self.assertEqual((entry["split"], entry["num_samples"]), ("val", 6))
            self.assertEqual(entry["metrics"], result.log_dict())


if __name__ == "__main__":
    unittest.main()
