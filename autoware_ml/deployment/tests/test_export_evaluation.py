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

from collections.abc import Sequence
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
)
from autoware_ml.deployment.graphs import DeploymentDeclaration
from autoware_ml.deployment.evaluation.report import EvaluationBackend
from autoware_ml.deployment.tests.evaluation_fixtures import (
    ScaleWithDropout,
    ToyEvalBatch,
    ToyEvalModel,
    UnscoredModel,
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

    It records the splits it was set up for and the dataloaders it built.
    """

    def __init__(
        self,
        validation_dataloader_config: DataLoaderConfig | None = None,
        served_splits: tuple[SplitType, ...] = (SplitType.TEST, SplitType.VAL),
        empty_splits: tuple[SplitType, ...] = (),
    ) -> None:
        """Hold the dataloader settings and the splits a source serves.

        Args:
            validation_dataloader_config: The settings of the validation split, if any.
            served_splits: The splits a dataset source serves.
            empty_splits: The served splits whose sources hold no record.
        """
        self.test_dataloader_config = DataLoaderConfig(batch_size=16, num_workers=3, shuffle=True)
        self.validation_dataloader_config = validation_dataloader_config
        self.served_splits = served_splits
        self.empty_splits = empty_splits
        self.built_splits: list[SplitType] = []
        self.built: list[tuple[SplitType, DataLoaderConfig]] = []

    def split_datasets(self, split: SplitType) -> list[tuple[str, str]]:
        """Build a split and give its databases and datasets, as the data module does.

        Args:
            split: The split asked for.

        Returns:
            One pair for a served split, none otherwise.

        Raises:
            ValueError: When the split is served but holds no record.
        """
        if split not in self.served_splits:
            return []
        self.setup_splits((split,))
        return [("toy database", "toy dataset")]

    def prepare_data(self) -> None:
        """Nothing to prepare."""

    def setup_splits(self, splits: Sequence[SplitType]) -> None:
        """Record the splits.

        Args:
            splits: The splits to build.

        Raises:
            ValueError: When a split holds no record.
        """
        for split in splits:
            if split in self.empty_splits:
                raise ValueError(f"Split {split.value} holds no record.")
            self.built_splits.append(split)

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


class _NoDecodingModel(ToyEvalModel):
    """A model that keeps the base class's ``decode_deployed_outputs()``."""

    decode_deployed_outputs = ModuleBaseModel.decode_deployed_outputs


class TestEvaluationConfig(unittest.TestCase):
    """The ``deploy.evaluation`` section is parsed strictly."""

    def test_an_empty_section_is_disabled_with_the_defaults(self) -> None:
        """Test that a config without the section's keys leaves the evaluation off.

        Input: an empty mapping.
        Expected: disabled; the whole test split.
        Check: every field and the stage of the split.
        """
        cfg = EvaluationConfig.model_validate({})
        self.assertFalse(cfg.enabled)
        self.assertEqual((cfg.split, cfg.stage), ("test", EvalStage.TEST))
        self.assertEqual(cfg.num_samples, -1)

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
        defaults = OmegaConf.load(Path(get_config_path()) / "defaults/modules/deploy.yaml")
        self.assertEqual(
            OmegaConf.to_container(defaults.deploy.evaluation), EvaluationConfig().model_dump()
        )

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
        """Test that a model with graphs, a decoding and a suite passes on a configured split.

        Input: the toy model and a data module with test dataloader settings.
        Expected: no error.
        Check: the call returns.
        """
        check_export_can_be_evaluated(self.cfg, ToyEvalModel(self.module, _CPU), _DataModule())

    def test_a_model_that_cannot_be_scored_is_refused(self) -> None:
        """Test that each missing piece of the model is named.

        Input: a model without deployment graphs, one without
            ``decode_deployed_outputs()`` and one without metric suites.
        Expected: ValueError naming the section and what the model lacks.
        Check: the error message of each.
        """
        cases = (
            (_NoGraphsModel, "deploy.evaluation needs the deployment graphs of _NoGraphsModel"),
            (_NoDecodingModel, r"_NoDecodingModel, which does not implement decode_deployed"),
            (UnscoredModel, "UnscoredModel has no metric suite that reports at test"),
        )
        for model_type, message in cases:
            with self.subTest(model=model_type.__name__):
                with self.assertRaisesRegex(ValueError, message):
                    check_export_can_be_evaluated(
                        self.cfg, model_type(self.module, _CPU), _DataModule()
                    )

    def test_a_split_the_data_module_cannot_load_is_refused(self) -> None:
        """Test that the split needs dataloader settings, a source and records.

        Input: the validation split with a data module that configures only the test split,
            one that configures it but has no source serving it, one whose source holds no
            record, and one that has all three.
        Expected: ValueError naming the missing settings, the missing source, then the
            missing records; the fourth passes. The model is asked for its validation suites.
        Check: the error messages, that the fourth call returns, and the stages the model was
            asked for.
        """
        cfg = EvaluationConfig(enabled=True, split="val")
        model = ToyEvalModel(self.module, _CPU)
        with self.assertRaisesRegex(ValueError, "no dataloader settings for it"):
            check_export_can_be_evaluated(cfg, model, _DataModule())
        unserved = _DataModule(DataLoaderConfig(), served_splits=(SplitType.TEST,))
        with self.assertRaisesRegex(ValueError, "no dataset source of the data module serves it"):
            check_export_can_be_evaluated(cfg, model, unserved)
        empty = _DataModule(DataLoaderConfig(), empty_splits=(SplitType.VAL,))
        with self.assertRaisesRegex(ValueError, "Split val holds no record"):
            check_export_can_be_evaluated(cfg, model, empty)
        check_export_can_be_evaluated(cfg, model, _DataModule(DataLoaderConfig()))
        self.assertEqual(set(model.cloned_stages), {EvalStage.VAL})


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

    def test_the_split_is_loaded_in_order_one_sample_per_batch_and_scored(self) -> None:
        """Test that the step loads the test split in order, one sample per batch, and scores it.

        Input: the engine of the toy module, a test split of 12 samples whose dataloader
            settings say 16 per batch, shuffled, with 3 workers, and the default section,
            enabled.
        Expected: the data module builds the test split only, and its dataloader with batch
            size 1, no shuffle, and the other settings kept; both backends score 12 samples
            without error.
        Check: the built splits, the built dataloader settings and the two results.
        """
        results = evaluate_export(
            EvaluationConfig(enabled=True), self.model, self.datamodule, self.artifacts_dir
        )
        self.assertEqual(self.datamodule.built_splits, [SplitType.TEST])
        self.assertEqual(
            self.datamodule.built, [(SplitType.TEST, DataLoaderConfig(batch_size=1, num_workers=3))]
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
        self.assertEqual(self.datamodule.built_splits, [])

    def test_the_results_are_written_next_to_the_engines(self) -> None:
        """Test that the step writes its settings and both results to ``evaluation.json``.

        Input: the validation split, limited to six samples.
        Expected: the data module builds the validation split only, and its dataloader with
            batch size 1; the file holds the settings (batch size, GPU and TensorRT version)
            and the entries of the two backends on six ``val`` samples with their metrics;
            its path is logged.
        Check: the built splits, the dataloader's split and batch size, the logged path, and
            the parsed file against the configuration and the returned results.
        """
        cfg = EvaluationConfig(enabled=True, split="val", num_samples=6)
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            results = evaluate_export(cfg, self.model, self.datamodule, self.artifacts_dir)
        path = self.artifacts_dir / "evaluation.json"
        self.assertIn(str(path), logs.output[-1])
        self.assertEqual(self.datamodule.built_splits, [SplitType.VAL])
        ((split, config),) = self.datamodule.built
        self.assertEqual((split, config.batch_size), (SplitType.VAL, 1))
        written = json.loads(path.read_text())
        self.assertEqual(
            written["settings"],
            {
                "batch_size": 1,
                "device": torch.cuda.get_device_name(self.model.device),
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
