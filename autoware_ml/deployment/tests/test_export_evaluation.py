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

from omegaconf import OmegaConf
from pydantic import ValidationError
import tensorrt
import torch

from autoware_ml.datamodule.data_module import DataLoaderConfig
from autoware_ml.deployment.evaluation.export_evaluation import (
    EvaluationConfig,
    check_export_can_be_evaluated,
    evaluate_export,
    limited_cpu_threads,
)
from autoware_ml.deployment.graphs import DeploymentDeclaration
from autoware_ml.deployment.tests.evaluation_fixtures import (
    ErrorSuite,
    ToyEvalBatch,
    ToyEvalModel,
)
from autoware_ml.deployment.tests.verification_fixtures import (
    ScaleWithDropout,
    build_scale_engine,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.types.dataset import SplitType
from autoware_ml.utils.runtime import get_config_path

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")

_LOGGER = "autoware_ml.deployment.evaluation.export_evaluation"

_CPU = torch.device("cpu")


class _DataModule:
    """The data module the evaluation reads: a split of four batches of three samples.

    It records the Lightning stages it was set up for and the dataloaders it built.
    """

    def __init__(
        self,
        validation_dataloader_config: DataLoaderConfig | None = None,
        served_splits: tuple[SplitType, ...] = (SplitType.TEST, SplitType.VAL),
    ) -> None:
        """Hold the dataloader settings and the splits a source serves.

        Args:
            validation_dataloader_config: The settings of the validation split, if any.
            served_splits: The splits a dataset source serves.
        """
        self.test_dataloader_config = DataLoaderConfig(batch_size=16, num_workers=3)
        self.validation_dataloader_config = validation_dataloader_config
        self.served_splits = served_splits
        self.setup_stages: list[str] = []
        self.built: list[tuple[SplitType, DataLoaderConfig]] = []

    def split_sources(self, split: SplitType) -> dict[str, str]:
        """Name the dataset sources serving a split.

        Args:
            split: The split asked for.

        Returns:
            One source for a served split, none otherwise.
        """
        return {"toy": "toy source"} if split in self.served_splits else {}

    def prepare_data(self) -> None:
        """Nothing to prepare."""

    def setup(self, stage: str) -> None:
        """Record the stage.

        Args:
            stage: The Lightning stage.
        """
        self.setup_stages.append(stage)

    def build_dataloader(self, split: SplitType, config: DataLoaderConfig) -> list[ToyEvalBatch]:
        """Record the split and the settings, and give the batches of the split.

        Args:
            split: The split to load.
            config: The dataloader settings.

        Returns:
            Four batches of three samples whose target is twice the input.
        """
        self.built.append((split, config))
        return [
            ToyEvalBatch(torch.full((3,), float(index)), torch.full((3,), 2.0 * index))
            for index in range(1, 5)
        ]


class _NoGraphsModel(ToyEvalModel):
    """A model that declares no deployment graphs."""

    def deployment_declaration(self) -> DeploymentDeclaration | None:
        """Declare nothing.

        Returns:
            None.
        """
        return None


class _UnmappedModel(ToyEvalModel):
    """A model that keeps the base class's ``build_deployed_eval_output()``."""

    build_deployed_eval_output = ModuleBaseModel.build_deployed_eval_output


class _UnscoredModel(ToyEvalModel):
    """A model without metric suites."""

    def clone_metrics(self, stage: EvalStage) -> list[ErrorSuite]:
        """Give no suite.

        Args:
            stage: The stage whose suites are copied.

        Returns:
            An empty list.
        """
        return []


class TestEvaluationConfig(unittest.TestCase):
    """The ``deploy.evaluation`` section is parsed strictly."""

    def test_an_empty_section_is_disabled_with_the_defaults(self) -> None:
        """Test that a config without the section's keys leaves the evaluation off.

        Input: an empty mapping.
        Expected: disabled; the whole test split, two warm-up runs and one CPU thread.
        Check: every field and the stage of the split.
        """
        cfg = EvaluationConfig.model_validate({})
        self.assertFalse(cfg.enabled)
        self.assertEqual((cfg.split, cfg.stage), ("test", EvalStage.TEST))
        self.assertEqual((cfg.num_samples, cfg.num_warmup, cfg.cpu_threads), (-1, 2, 1))

    def test_an_unknown_key_and_values_that_score_nothing_are_refused(self) -> None:
        """Test that a section that would silently not do what it says is refused.

        Input: ``samples`` for ``num_samples``, the training split, a batch size, which the
            evaluation does not take, a limit of zero samples and negative counts.
        Expected: each is a validation error.
        Check: ``ValidationError`` for every case.
        """
        sections = (
            {"samples": 10},
            {"split": "train"},
            {"batch_size": 2},
            {"num_samples": 0},
            {"num_samples": -2},
            {"num_warmup": -1},
            {"cpu_threads": -1},
        )
        for section in sections:
            with self.subTest(section=section), self.assertRaises(ValidationError):
                EvaluationConfig.model_validate(section)

    def test_the_default_deploy_config_parses_as_disabled(self) -> None:
        """Test that the keys of the bundled default config are the section's fields.

        Input: ``configs/defaults/modules/deploy.yaml``.
        Expected: the section parses, disabled, with the model's defaults.
        Check: the parsed section equals the default one.
        """
        defaults = OmegaConf.load(Path(get_config_path()) / "defaults/modules/deploy.yaml")
        self.assertEqual(EvaluationConfig.from_deploy_cfg(defaults.deploy), EvaluationConfig())

    def test_enabled_needs_the_tensorrt_engines(self) -> None:
        """Test that the evaluation cannot be enabled without engines to score.

        Input: no section; the evaluation on the validation split, with the TensorRT export
            disabled and then enabled.
        Expected: no section is disabled; ValueError that names both sections; the enabled
            export parses.
        Check: ``enabled``, the error message and the parsed split.
        """
        section = {"enabled": True, "split": "val"}
        without = OmegaConf.create({"onnx": {}, "tensorrt": {"enabled": False}})
        self.assertFalse(EvaluationConfig.from_deploy_cfg(without).enabled)
        disabled = OmegaConf.create({"tensorrt": {"enabled": False}, "evaluation": section})
        with self.assertRaisesRegex(ValueError, "deploy.evaluation.*deploy.tensorrt is disabled"):
            EvaluationConfig.from_deploy_cfg(disabled)
        enabled = OmegaConf.create({"tensorrt": {"enabled": True}, "evaluation": section})
        self.assertEqual(EvaluationConfig.from_deploy_cfg(enabled).stage, EvalStage.VAL)


class TestCheckExportCanBeEvaluated(unittest.TestCase):
    """An evaluation that could not score anything is refused before the export."""

    def setUp(self) -> None:
        """Build the toy graph module and the enabled section on the test split."""
        self.module = ScaleWithDropout()
        self.cfg = EvaluationConfig(enabled=True)

    def test_a_model_and_a_split_that_can_be_scored_pass(self) -> None:
        """Test that a model with graphs, a mapping and a suite passes on a configured split.

        Input: the toy model and a data module with test dataloader settings.
        Expected: no error.
        Check: the call returns.
        """
        check_export_can_be_evaluated(self.cfg, ToyEvalModel(self.module, _CPU), _DataModule())

    def test_a_model_that_cannot_be_scored_is_refused(self) -> None:
        """Test that each missing piece of the model is named.

        Input: a model without deployment graphs, one without
            ``build_deployed_eval_output()`` and one without metric suites.
        Expected: ValueError naming the section and what the model lacks.
        Check: the error message of each.
        """
        cases = (
            (_NoGraphsModel, "deploy.evaluation needs the deployment graphs of _NoGraphsModel"),
            (_UnmappedModel, r"_UnmappedModel, which does not implement build_deployed_eval"),
            (_UnscoredModel, "_UnscoredModel has no metric suite that reports at test"),
        )
        for model_type, message in cases:
            with self.subTest(model=model_type.__name__):
                with self.assertRaisesRegex(ValueError, message):
                    check_export_can_be_evaluated(
                        self.cfg, model_type(self.module, _CPU), _DataModule()
                    )

    def test_a_split_without_dataloader_settings_or_a_source_is_refused(self) -> None:
        """Test that the split has to be one the data module can load.

        Input: the validation split with a data module that configures only the test split,
            one that configures it but has no source serving it, and one that has both.
        Expected: ValueError naming the missing settings, then the missing source; the third
            passes.
        Check: the error messages and that the third call returns.
        """
        cfg = EvaluationConfig(enabled=True, split="val")
        model = ToyEvalModel(self.module, _CPU)
        with self.assertRaisesRegex(ValueError, "no dataloader settings for it"):
            check_export_can_be_evaluated(cfg, model, _DataModule())
        unserved = _DataModule(DataLoaderConfig(), served_splits=(SplitType.TEST,))
        with self.assertRaisesRegex(ValueError, "no dataset source of the data module serves it"):
            check_export_can_be_evaluated(cfg, model, unserved)
        check_export_can_be_evaluated(cfg, model, _DataModule(DataLoaderConfig()))


class TestLimitedCpuThreads(unittest.TestCase):
    """The thread cap holds during the evaluation only."""

    def setUp(self) -> None:
        """Start from four PyTorch threads and restore the count afterwards."""
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)

    def test_the_cap_holds_inside_and_is_lifted_after_an_error(self) -> None:
        """Test that the pool is capped inside the block and restored when it raises.

        Input: four PyTorch threads, a cap of one, and a block that raises.
        Expected: one thread inside the block, four after it.
        Check: ``torch.get_num_threads()`` inside and after.
        """
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with limited_cpu_threads(1):
                self.assertEqual(torch.get_num_threads(), 1)
                raise RuntimeError("stop")
        self.assertEqual(torch.get_num_threads(), 4)

    def test_a_cap_of_zero_leaves_the_pools_alone(self) -> None:
        """Test that zero means no cap.

        Input: four PyTorch threads and a cap of zero.
        Expected: four threads inside the block.
        Check: ``torch.get_num_threads()`` inside.
        """
        with limited_cpu_threads(0):
            self.assertEqual(torch.get_num_threads(), 4)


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
        self.datamodule = _DataModule(DataLoaderConfig(batch_size=8))

    def test_the_split_is_loaded_one_sample_per_batch_and_scored(self) -> None:
        """Test that the step loads the test split one sample per batch and scores both runs.

        Input: the engine of the toy module, a test split of 12 samples whose dataloader
            settings say 16 per batch with 3 workers, and the default section, enabled.
        Expected: the data module is set up for ``test`` and builds the test dataloader with
            batch size 1 and the other settings kept; both backends score 12 samples
            without error.
        Check: the set-up stage, the built dataloader settings and the two results.
        """
        results = evaluate_export(
            EvaluationConfig(enabled=True), self.model, self.datamodule, self.artifacts_dir
        )
        self.assertEqual(self.datamodule.setup_stages, ["test"])
        self.assertEqual(
            self.datamodule.built, [(SplitType.TEST, DataLoaderConfig(batch_size=1, num_workers=3))]
        )
        self.assertEqual([result.backend for result in results], ["pytorch", "tensorrt"])
        for result in results:
            self.assertEqual((result.split, result.num_samples), ("test", 12))
            self.assertEqual(result.log_dict()[f"test/{result.backend}/toy/error"], 0.0)

    def test_the_engines_are_loaded_with_the_configured_plugin_libraries(self) -> None:
        """Test that the step hands its plugin libraries to the engine runner.

        Input: the engine of the toy module and a plugin library that was never built.
        Expected: FileNotFoundError naming the library, raised before the split is set up.
        Check: the error message and that the data module was not set up.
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
        self.assertEqual(self.datamodule.setup_stages, [])

    def test_the_results_are_written_next_to_the_engines(self) -> None:
        """Test that the step writes its settings and both results to ``evaluation.json``.

        Input: the validation split, limited to six samples, with three warm-up runs.
        Expected: the data module is set up for ``validate`` and builds the validation
            dataloader with batch size 1; the file holds the settings (batch size, warm-up
            runs, thread cap, GPU and TensorRT version) and the PyTorch and the TensorRT
            entry on six ``val`` samples with their metrics and latency statistics; its path
            is logged.
        Check: the set-up stage, the built split and batch size, the logged path, and the
            parsed file against the configuration and the returned results.
        """
        cfg = EvaluationConfig(enabled=True, split="val", num_samples=6, num_warmup=3)
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            results = evaluate_export(cfg, self.model, self.datamodule, self.artifacts_dir)
        path = self.artifacts_dir / "evaluation.json"
        self.assertIn(str(path), logs.output[-1])
        self.assertEqual(self.datamodule.setup_stages, ["validate"])
        ((split, config),) = self.datamodule.built
        self.assertEqual((split, config.batch_size), (SplitType.VAL, 1))
        written = json.loads(path.read_text())
        self.assertEqual(
            written["settings"],
            {
                "batch_size": 1,
                "num_warmup": 3,
                "cpu_threads": 1,
                "device": torch.cuda.get_device_name(self.model.device),
                "tensorrt_version": tensorrt.__version__,
            },
        )
        entries = written["results"]
        self.assertEqual([entry["backend"] for entry in entries], ["pytorch", "tensorrt"])
        for entry, result in zip(entries, results, strict=True):
            self.assertEqual((entry["split"], entry["num_samples"]), ("val", 6))
            self.assertEqual(entry["metrics"], result.log_dict())
            self.assertEqual(entry["run_latency_ms"]["mean"], result.latency.mean)


if __name__ == "__main__":
    unittest.main()
