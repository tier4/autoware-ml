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

"""Unit tests for the verification step of a deploy."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from jaxtyping import Float32
from omegaconf import OmegaConf
from pydantic import ValidationError
import torch

from autoware_ml.deployment.graphs import DeploymentDeclaration
from autoware_ml.deployment.tests.verification_fixtures import (
    ScaleWithDropout,
    ToyBatch,
    build_scale_engine,
    toy_deployment,
)
from autoware_ml.deployment.verification.export_verification import (
    VerificationConfig,
    verify_export,
)
from autoware_ml.deployment.verification.output_comparison import OutputActivation, OutputRule
from autoware_ml.deployment.verification.proposal_pairing import ProposalPairing
from autoware_ml.utils.runtime import get_config_path

REQUIRES_CUDA = unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")

_LOGGER = "autoware_ml.deployment.verification.export_verification"


class _CollatedBatch:
    """One collated batch of the toy data module: ``x``, moved with ``to_device()``."""

    def __init__(self, x: Float32[torch.Tensor, " n"]) -> None:
        self.x = x

    def to_device(self, device: torch.device) -> _CollatedBatch:
        """Move the batch.

        Args:
            device: Where the batch goes.

        Returns:
            The batch on ``device``.
        """
        return _CollatedBatch(self.x.to(device))


class _DataModule:
    """The data module the verification reads: three prediction batches."""

    def prepare_data(self) -> None:
        """Nothing to prepare."""

    def setup(self, stage: str) -> None:
        """Nothing to set up.

        Args:
            stage: The Lightning stage.
        """

    def predict_dataloader(self) -> list[_CollatedBatch]:
        """Give the prediction batches.

        Returns:
            Three batches of one to three elements.
        """
        return [_CollatedBatch(torch.arange(1.0, n + 2)) for n in range(3)]


class _Model:
    """The model the verification reads: its device, preprocessing and deployment."""

    def __init__(self, module: ScaleWithDropout | None) -> None:
        self.module = module
        self.device = torch.device("cuda")

    def on_after_batch_transfer(self, batch: _CollatedBatch, dataloader_idx: int) -> ToyBatch:
        """Preprocess a collated batch into the deployed function's batch.

        Args:
            batch: The collated batch.
            dataloader_idx: The Lightning dataloader index.

        Returns:
            The batch by name.
        """
        return {"x": batch.x}

    def deployment_declaration(self) -> DeploymentDeclaration | None:
        """Declare the toy deployment.

        Returns:
            The declaration, ``None`` for a model built without a graph module.
        """
        return None if self.module is None else toy_deployment(self.module)


class TestVerificationConfig(unittest.TestCase):
    """The ``deploy.verification`` section is parsed strictly."""

    def test_an_empty_section_is_disabled_with_the_defaults(self) -> None:
        """Test that a config without the section's keys leaves the verification off.

        Input: an empty mapping.
        Expected: disabled, tolerance 0.01, integer outputs matched exactly, one batch, no
            output rule and no pairing.
        Check: the six fields.
        """
        cfg = VerificationConfig.model_validate({})
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.tolerance, 0.01)
        self.assertEqual(cfg.mismatch_tolerance, 0.0)
        self.assertEqual(cfg.num_batches, 1)
        self.assertEqual(cfg.outputs, {})
        self.assertEqual(cfg.proposals, {})

    def test_output_rules_are_read_by_graph_and_output(self) -> None:
        """Test that the rules of ``outputs`` are parsed per graph and output name.

        Input: for the graph ``head``, ``heatmap`` with the sigmoid and tolerance 0.02 and
            ``labels`` skipped.
        Expected: the two rules, the fields they leave out unset.
        Check: the parsed rules.
        """
        cfg = VerificationConfig.model_validate(
            {
                "outputs": {
                    "head": {
                        "heatmap": {"activation": "sigmoid", "tolerance": 0.02},
                        "labels": {"skip": True},
                    }
                }
            }
        )
        self.assertEqual(
            cfg.outputs,
            {
                "head": {
                    "heatmap": OutputRule(activation=OutputActivation.SIGMOID, tolerance=0.02),
                    "labels": OutputRule(skip=True),
                }
            },
        )

    def test_proposal_pairings_are_read_by_graph(self) -> None:
        """Test that the pairings of ``proposals`` are parsed per graph name.

        Input: for the graph ``head``, a pairing with its centre in rows 0 and 1.
        Expected: the pairing, without other outputs.
        Check: the parsed pairing.
        """
        pairing = {
            "labels": "label_pred",
            "scores": "score",
            "centers": "bbox_pred",
            "center_rows": [0, 1],
            "max_center_distance": 0.01,
            "min_score": 0.1,
        }
        cfg = VerificationConfig.model_validate({"proposals": {"head": pairing}})
        expected = ProposalPairing(
            labels="label_pred",
            scores="score",
            centers="bbox_pred",
            center_rows=(0, 1),
            max_center_distance=0.01,
            min_score=0.1,
        )
        self.assertEqual(cfg.proposals, {"head": expected})

    def test_an_unknown_key_and_values_that_compare_nothing_are_refused(self) -> None:
        """Test that a section that would silently not gate anything is refused.

        Input: ``tolerances`` for ``tolerance``, zero batches, a negative and an infinite
            tolerance, mismatch tolerances below 0 and above 1, an output rule with
            ``tolerances``, a negative tolerance or an unknown activation, and a pairing
            without its distance and minimum score or with a zero distance.
        Expected: each is a validation error.
        Check: ``ValidationError`` for every case.
        """
        sections = (
            {"tolerances": 0.5},
            {"num_batches": 0},
            {"tolerance": -1.0},
            {"tolerance": float("inf")},
            {"mismatch_tolerance": -0.1},
            {"mismatch_tolerance": 1.5},
            {"outputs": {"head": {"heatmap": {"tolerances": 0.1}}}},
            {"outputs": {"head": {"heatmap": {"tolerance": -1.0}}}},
            {"outputs": {"head": {"heatmap": {"activation": "softmax"}}}},
            {"proposals": {"head": {"labels": "l", "scores": "s", "centers": "c"}}},
            {
                "proposals": {
                    "head": {
                        "labels": "l",
                        "scores": "s",
                        "centers": "c",
                        "max_center_distance": 0.0,
                        "min_score": 0.1,
                    }
                }
            },
        )
        for section in sections:
            with self.subTest(section=section), self.assertRaises(ValidationError):
                VerificationConfig.model_validate(section)


class TestVerificationConfigFromDeployConfig(unittest.TestCase):
    """The section is read from the ``deploy`` config before anything is built."""

    def test_the_default_deploy_config_parses_as_disabled(self) -> None:
        """Test that the keys of the bundled default config are the section's fields.

        Input: ``configs/defaults/modules/deploy.yaml``.
        Expected: the section parses, disabled, with the documented defaults.
        Check: the parsed fields equal the model's defaults.
        """
        defaults = OmegaConf.load(Path(get_config_path()) / "defaults/modules/deploy.yaml")
        cfg = VerificationConfig.from_deploy_cfg(defaults.deploy)
        self.assertEqual(cfg, VerificationConfig())

    def test_a_deploy_config_without_the_section_is_disabled(self) -> None:
        """Test that a ``deploy`` config that predates the section still deploys.

        Input: a ``deploy`` config with the TensorRT stage disabled and no ``verification``.
        Expected: the section is disabled.
        Check: ``enabled``.
        """
        deploy_cfg = OmegaConf.create({"onnx": {}, "tensorrt": {"enabled": False}})
        self.assertFalse(VerificationConfig.from_deploy_cfg(deploy_cfg).enabled)

    def test_enabled_needs_the_tensorrt_stage(self) -> None:
        """Test that the verification cannot be enabled without engines to verify.

        Input: the verification enabled, with the TensorRT stage disabled and then enabled.
        Expected: ValueError that names both sections; the enabled stage parses.
        Check: the error message and the parsed tolerance.
        """
        section = {"enabled": True, "tolerance": 0.5}
        disabled = OmegaConf.create({"tensorrt": {"enabled": False}, "verification": section})
        with self.assertRaisesRegex(ValueError, "deploy.tensorrt is disabled"):
            VerificationConfig.from_deploy_cfg(disabled)
        enabled = OmegaConf.create({"tensorrt": {"enabled": True}, "verification": section})
        self.assertEqual(VerificationConfig.from_deploy_cfg(enabled).tolerance, 0.5)


class TestVerifyExportOfAModelWithoutGraphs(unittest.TestCase):
    """The verification needs a model that declares its deployment graphs."""

    def test_a_model_without_graphs_is_refused_before_any_engine_is_loaded(self) -> None:
        """Test that a model that declares no deployment graphs cannot be verified.

        Input: a model whose ``deployment_declaration()`` returns ``None``, no artifacts.
        Expected: ValueError that names the model class and ``deploy.verification``.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "deploy.verification needs .* of _Model"):
            verify_export(
                VerificationConfig(enabled=True), _Model(module=None), _DataModule(), Path()
            )


@REQUIRES_CUDA
class TestVerifyExport(unittest.TestCase):
    """The verification step compares the built engines on the first prediction batches."""

    def setUp(self) -> None:
        """Export the toy graph and build its engine in a fresh artifacts directory."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.artifacts_dir = Path(directory.name)
        self.module = ScaleWithDropout()
        build_scale_engine(self.module, self.artifacts_dir)
        self.cfg = VerificationConfig(enabled=True, tolerance=1e-5, num_batches=2)

    def test_the_built_engine_passes_on_the_configured_number_of_batches(self) -> None:
        """Test that the step loads the engine and compares ``num_batches`` batches.

        Input: the engine of the toy module, a data module with three batches, two asked.
        Expected: the step returns and logs that it verified two batches.
        Check: the logged line.
        """
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            verify_export(self.cfg, _Model(self.module), _DataModule(), self.artifacts_dir)
        self.assertEqual(
            logs.output,
            [f"INFO:{_LOGGER}:Verified the TensorRT engines on 2 prediction batch(es)."],
        )

    def test_an_engine_that_differs_from_the_model_fails_the_step(self) -> None:
        """Test that the step raises when the engine is not the model's export.

        Input: the engine exported with scale 2, the module's scale then set to 3.
        Expected: RuntimeError that names the artifacts directory and the tolerance.
        Check: the error message.
        """
        with torch.no_grad():
            self.module.scale.fill_(3.0)
        with self.assertRaisesRegex(
            RuntimeError, rf"engines in {self.artifacts_dir} differ .*tolerance=1e-05"
        ):
            verify_export(self.cfg, _Model(self.module), _DataModule(), self.artifacts_dir)

    def test_the_output_rules_reach_the_verifier(self) -> None:
        """Test that the step compares an output with the tolerance its rule sets.

        Input: the engine exported with scale 2, the module's scale then set to 3 (outputs
            off by up to 2 on the two batches), and a rule giving ``scale/y`` tolerance 10.
        Expected: the step passes.
        Check: the logged line.
        """
        with torch.no_grad():
            self.module.scale.fill_(3.0)
        cfg = self.cfg.model_copy(update={"outputs": {"scale": {"y": OutputRule(tolerance=10.0)}}})
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            verify_export(cfg, _Model(self.module), _DataModule(), self.artifacts_dir)
        self.assertEqual(
            logs.output,
            [f"INFO:{_LOGGER}:Verified the TensorRT engines on 2 prediction batch(es)."],
        )

    def test_the_proposal_pairings_reach_the_verifier(self) -> None:
        """Test that the step hands its pairings to the verifier.

        Input: the engine of the toy module and a pairing of its graph on an output
            ``labels`` it does not declare.
        Expected: ValueError naming ``deploy.verification.proposals`` and the graph.
        Check: the error message.
        """
        pairing = ProposalPairing(
            labels="labels", scores="y", centers="y", max_center_distance=0.01, min_score=0.0
        )
        cfg = self.cfg.model_copy(update={"proposals": {"scale": pairing}})
        with self.assertRaisesRegex(
            ValueError, r"deploy.verification.proposals names .* of the graph 'scale'"
        ):
            verify_export(cfg, _Model(self.module), _DataModule(), self.artifacts_dir)

    def test_the_engines_are_loaded_with_the_configured_plugin_libraries(self) -> None:
        """Test that the step hands its plugin libraries to the engine runner.

        Input: the engine of the toy module and a plugin library that was never built.
        Expected: FileNotFoundError naming the library, raised while the engines are loaded.
        Check: the error message.
        """
        missing = self.artifacts_dir / "missing_plugins.so"
        with self.assertRaisesRegex(FileNotFoundError, "plugin library not found.*missing_plugins"):
            verify_export(
                self.cfg,
                _Model(self.module),
                _DataModule(),
                self.artifacts_dir,
                plugin_libraries=(str(missing),),
            )


if __name__ == "__main__":
    unittest.main()
