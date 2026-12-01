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

"""Tests for the typed ``quantization`` config section."""

from __future__ import annotations

import unittest
from pathlib import Path

from omegaconf import OmegaConf
from pydantic import ValidationError

from autoware_ml.quantization.config import (
    CalibrationConfig,
    CalibrationMethod,
    Mode,
    Precision,
    PTQConfig,
    QuantizationConfig,
)


class TestQuantizationConfig(unittest.TestCase):
    """The top-level config parses, round-trips and rejects unknown keys and values."""

    def test_absent_section_is_disabled(self) -> None:
        """Test that an absent section gives the disabled config.

        Input: ``None`` in place of the section.
        Expected: a disabled PTQ config.
        Check: ``enabled`` is false and ``mode`` is ``Mode.PTQ``.
        """
        config = QuantizationConfig.from_dict(None)
        self.assertFalse(config.enabled)
        self.assertIs(config.mode, Mode.PTQ)

    def test_default_yaml_matches_the_schema(self) -> None:
        """Test that the default config file validates against the schema.

        Input: ``configs/defaults/modules/quantization.yaml``.
        Expected: a disabled INT8 PTQ config with histogram MSE calibration.
        Check: the parsed fields.
        """
        path = Path(__file__).parents[2] / "configs/defaults/modules/quantization.yaml"
        section = OmegaConf.to_container(OmegaConf.load(path), resolve=True)["quantization"]
        config = QuantizationConfig.from_dict(section)
        self.assertFalse(config.enabled)
        self.assertIs(config.default_precision, Precision.INT8)
        self.assertIs(config.calibration.method, CalibrationMethod.MSE)
        self.assertEqual(config.ptq, PTQConfig(calibrate_samples=400, batch_size=1, calib_seed=0))

    def test_round_trip(self) -> None:
        """Test that a config survives its serialized form.

        Input: an enabled PTQ section with a skip pattern and a ``ptq`` block.
        Expected: the fields are parsed and ``to_dict`` reads back to an equal config.
        Check: the parsed fields and the equality after the round trip.
        """
        config = QuantizationConfig.from_dict(
            {
                "enabled": True,
                "mode": "ptq",
                "skip_quantize": ["pts_voxel_encoder"],
                "ptq": {"calibrate_samples": 400, "batch_size": 1, "calib_seed": 0},
            }
        )
        self.assertTrue(config.enabled)
        self.assertEqual(config.skip_quantize, ("pts_voxel_encoder",))
        self.assertEqual(config.ptq, PTQConfig(calibrate_samples=400, batch_size=1, calib_seed=0))
        self.assertEqual(QuantizationConfig.from_dict(config.to_dict()), config)

    def test_unknown_key_is_rejected(self) -> None:
        """Test that a misspelled key is refused.

        Input: a section with ``skip_quantizes`` (plural).
        Expected: ``ValidationError`` naming the key.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "skip_quantizes"):
            QuantizationConfig.from_dict({"enabled": True, "skip_quantizes": ["x"]})

    def test_a_bare_string_is_not_a_pattern_list(self) -> None:
        """Test that ``skip_quantize`` refuses a single string.

        Input: ``skip_quantize: "pts_backbone"``.
        Expected: ``ValidationError`` naming ``skip_quantize``.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "skip_quantize"):
            QuantizationConfig.from_dict({"enabled": True, "skip_quantize": "pts_backbone"})

    def test_a_null_ptq_block_is_accepted(self) -> None:
        """Test that an explicit ``ptq: null`` drops the block.

        Input: an enabled section with ``ptq: None``.
        Expected: a config without a ``ptq`` block.
        Check: ``config.ptq`` is ``None``.
        """
        config = QuantizationConfig.from_dict({"enabled": True, "ptq": None})
        self.assertIsNone(config.ptq)

    def test_default_precision_values(self) -> None:
        """Test that ``default_precision`` accepts ``int8`` and ``fp8`` only.

        Input: sections with ``fp8``, ``int4`` and ``int8``.
        Expected: the two precisions parse and round-trip, ``int4`` is refused.
        Check: the parsed enum members, the error message and the round trip.
        """
        config = QuantizationConfig.from_dict({"enabled": True, "default_precision": "fp8"})
        self.assertIs(config.default_precision, Precision.FP8)
        with self.assertRaisesRegex(ValidationError, "int4"):
            QuantizationConfig.from_dict({"enabled": True, "default_precision": "int4"})
        config = QuantizationConfig.from_dict({"enabled": True, "default_precision": "int8"})
        self.assertIs(config.default_precision, Precision.INT8)
        self.assertEqual(QuantizationConfig.from_dict(config.to_dict()), config)

    def test_unknown_mode_is_rejected(self) -> None:
        """Test that an unknown mode is refused.

        Input: ``mode: aware``.
        Expected: ``ValidationError`` naming ``mode``.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "mode"):
            QuantizationConfig.from_dict({"enabled": True, "mode": "aware"})


class TestCalibrationConfig(unittest.TestCase):
    """The calibration block picks a method, its calibrator and only the knobs it uses."""

    def test_default_is_histogram_mse(self) -> None:
        """Test that the default calibration is histogram MSE.

        Input: an enabled section without a ``calibration`` block.
        Expected: the default block, with the histogram calibrator.
        Check: the block, its method, its calibrator and the serialized method.
        """
        config = QuantizationConfig.from_dict({"enabled": True})
        self.assertEqual(config.calibration, CalibrationConfig())
        self.assertIs(config.calibration.method, CalibrationMethod.MSE)
        self.assertEqual(config.calibration.activation_calibrator, "histogram")
        self.assertEqual(config.to_dict()["calibration"]["method"], "mse")

    def test_accepts_method_string_and_mapping(self) -> None:
        """Test that the block is a method string or a mapping.

        Input: ``"entropy"`` and ``{method: percentile, percentile: 99.9}``.
        Expected: both parse, and the mapping round-trips.
        Check: the method, the knob and the equality after the round trip.
        """
        self.assertIs(CalibrationConfig.model_validate("entropy").method, CalibrationMethod.ENTROPY)
        config = CalibrationConfig.model_validate({"method": "percentile", "percentile": 99.9})
        self.assertEqual(config.percentile, 99.9)
        self.assertEqual(CalibrationConfig.model_validate(config.model_dump(mode="json")), config)

    def test_max_and_smoothquant_use_the_max_calibrator(self) -> None:
        """Test that ``max`` and ``smoothquant`` ask for the max calibrator.

        Input: the ``max`` method and ``smoothquant`` with ``smoothquant_alpha`` 0.8.
        Expected: the ``"max"`` calibrator for both; the description names the alpha.
        Check: ``activation_calibrator`` and the start of ``describe()``.
        """
        self.assertEqual(CalibrationConfig.model_validate("max").activation_calibrator, "max")
        config = CalibrationConfig.model_validate(
            {"method": "smoothquant", "smoothquant_alpha": 0.8}
        )
        self.assertEqual(config.activation_calibrator, "max")
        self.assertTrue(config.describe().startswith("smoothquant (alpha=0.8"))

    def test_knob_must_match_method(self) -> None:
        """Test that a knob of another method is refused.

        Input: ``percentile`` under ``mse`` and ``smoothquant_alpha`` under ``max``.
        Expected: ``ValidationError`` saying the key does not apply.
        Check: the error message of both.
        """
        with self.assertRaisesRegex(ValidationError, "do not apply"):
            CalibrationConfig.model_validate({"method": "mse", "percentile": 99.0})
        with self.assertRaisesRegex(ValidationError, "do not apply"):
            CalibrationConfig.model_validate({"method": "max", "smoothquant_alpha": 0.7})

    def test_a_foreign_knob_at_its_default_is_accepted(self) -> None:
        """Test that a serialized block reads back whatever its method.

        Input: the serialized form of the ``max`` block, which carries every knob.
        Expected: an equal block.
        Check: the equality after the round trip.
        """
        config = CalibrationConfig.model_validate("max")
        self.assertEqual(CalibrationConfig.model_validate(config.model_dump(mode="json")), config)

    def test_unknown_method_and_bounds(self) -> None:
        """Test that an unknown method, key or out-of-range knob is refused.

        Input: method ``kl``, percentile 0, alpha 1.5 and a misspelled key.
        Expected: ``ValidationError`` naming the offending field each time.
        Check: the four error messages.
        """
        with self.assertRaisesRegex(ValidationError, "method"):
            CalibrationConfig.model_validate("kl")
        with self.assertRaisesRegex(ValidationError, "percentile"):
            CalibrationConfig.model_validate({"method": "percentile", "percentile": 0.0})
        with self.assertRaisesRegex(ValidationError, "smoothquant_alpha"):
            CalibrationConfig.model_validate({"method": "smoothquant", "smoothquant_alpha": 1.5})
        with self.assertRaisesRegex(ValidationError, "methods"):
            CalibrationConfig.model_validate({"method": "mse", "methods": "mse"})

    def test_travels_through_the_quantization_config(self) -> None:
        """Test that the block is parsed and serialized as part of the section.

        Input: a section with a percentile ``calibration`` block.
        Expected: the method is parsed and the section round-trips.
        Check: the method and the equality after the round trip.
        """
        config = QuantizationConfig.from_dict(
            {"enabled": True, "calibration": {"method": "percentile", "percentile": 99.99}}
        )
        self.assertIs(config.calibration.method, CalibrationMethod.PERCENTILE)
        self.assertEqual(QuantizationConfig.from_dict(config.to_dict()), config)


class TestPTQConfig(unittest.TestCase):
    """The PTQ block requires its sample count and rejects unknown keys."""

    def test_calibrate_samples_required(self) -> None:
        """Test that ``calibrate_samples`` has no default.

        Input: a block with only ``batch_size``.
        Expected: ``ValidationError`` naming ``calibrate_samples``.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "calibrate_samples"):
            PTQConfig.model_validate({"batch_size": 1})

    def test_unknown_key_is_rejected(self) -> None:
        """Test that a misspelled key is refused.

        Input: a block with ``batchsize``.
        Expected: ``ValidationError`` naming the key.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "batchsize"):
            PTQConfig.model_validate({"calibrate_samples": 400, "batchsize": 2})
