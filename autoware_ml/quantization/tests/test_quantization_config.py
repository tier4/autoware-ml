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

import numpy as np
import torch
from omegaconf import OmegaConf
from pydantic import ValidationError

from autoware_ml.quantization.config import (
    CalibrationConfig,
    CalibrationMethod,
    Mode,
    Precision,
    PTQConfig,
    QATConfig,
    QATScheduleConfig,
    QuantizationConfig,
    ScheduleType,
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

    def test_qat_block_under_ptq_mode_is_rejected(self) -> None:
        """Test that a ``qat`` block needs ``mode: qat``.

        Input: a PTQ section with a ``qat`` block.
        Expected: ``ValidationError`` naming the block and the mode.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "qat block but mode='ptq'"):
            QuantizationConfig.from_dict(
                {"enabled": True, "mode": "ptq", "qat": {"epochs": 1, "lr": 1e-4}}
            )

    def test_ptq_block_under_qat_mode_is_rejected(self) -> None:
        """Test that a ``ptq`` block needs ``mode: ptq``.

        Input: a QAT section with a ``ptq`` block.
        Expected: ``ValidationError`` naming the block and the mode.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "ptq block but mode='qat'"):
            QuantizationConfig.from_dict(
                {"enabled": True, "mode": "qat", "ptq": {"calibrate_samples": 400}}
            )

    def test_a_null_ptq_block_is_accepted(self) -> None:
        """Test that a QAT section can drop an inherited ``ptq`` block with ``null``.

        Input: a QAT section with ``ptq: None`` and a ``qat`` block.
        Expected: a config without a ``ptq`` block and with the ``qat`` block.
        Check: ``config.ptq`` is ``None`` and ``config.qat`` equals the block.
        """
        config = QuantizationConfig.from_dict(
            {"enabled": True, "mode": "qat", "ptq": None, "qat": {"epochs": 3, "lr": 1e-4}}
        )
        self.assertIsNone(config.ptq)
        self.assertEqual(config.qat, QATConfig(epochs=3, lr=1e-4))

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


class TestQATConfig(unittest.TestCase):
    """The QAT block requires epochs and lr, and parses its schedule and training knobs."""

    def test_epochs_and_lr_required(self) -> None:
        """Test that ``epochs`` and ``lr`` have no default.

        Input: a block without ``epochs`` and a block without ``lr``.
        Expected: ``ValidationError`` naming the missing field.
        Check: the two error messages.
        """
        with self.assertRaisesRegex(ValidationError, "epochs"):
            QATConfig.model_validate({"lr": 1e-4})
        with self.assertRaisesRegex(ValidationError, "lr"):
            QATConfig.model_validate({"epochs": 3})

    def test_unknown_key_is_rejected(self) -> None:
        """Test that an unknown key is refused.

        Input: a block with ``work_dir``.
        Expected: ``ValidationError`` naming the key.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "work_dir"):
            QATConfig.model_validate({"epochs": 3, "lr": 1e-4, "work_dir": "/tmp"})

    def test_schedule_defaults_to_cosine(self) -> None:
        """Test that the default schedule is the cosine one.

        Input: a block with only ``epochs`` and ``lr``.
        Expected: a cosine schedule ending at 1 % of the peak.
        Check: the schedule type and ``final_lr_ratio``.
        """
        schedule = QATConfig(epochs=3, lr=1e-5).schedule
        self.assertIs(schedule.type, ScheduleType.COSINE)
        self.assertEqual(schedule.final_lr_ratio, 0.01)

    def test_schedule_accepts_type_string(self) -> None:
        """Test that the schedule can be given as a type string.

        Input: ``schedule: constant`` and ``schedule: one_cycle``.
        Expected: the matching schedule types.
        Check: the parsed type of both.
        """
        constant = QATConfig.model_validate({"epochs": 3, "lr": 1e-5, "schedule": "constant"})
        self.assertIs(constant.schedule.type, ScheduleType.CONSTANT)
        one_cycle = QATConfig.model_validate({"epochs": 3, "lr": 1e-5, "schedule": "one_cycle"})
        self.assertIs(one_cycle.schedule.type, ScheduleType.ONE_CYCLE)

    def test_schedule_accepts_mapping_with_type_knobs(self) -> None:
        """Test that the schedule can be given as a mapping with knobs.

        Input: a ``one_cycle`` schedule with ``pct_start`` and ``cycle_momentum``.
        Expected: the type and the two knobs are parsed.
        Check: the three fields.
        """
        schedule = QATConfig.model_validate(
            {
                "epochs": 3,
                "lr": 1e-4,
                "schedule": {"type": "one_cycle", "pct_start": 0.3, "cycle_momentum": True},
            }
        ).schedule
        self.assertIs(schedule.type, ScheduleType.ONE_CYCLE)
        self.assertEqual(schedule.pct_start, 0.3)
        self.assertIs(schedule.cycle_momentum, True)

    def test_freeze_unquantized_defaults_true(self) -> None:
        """Test that the un-quantized subtrees are frozen unless asked otherwise.

        Input: a block without the key and a block with ``freeze_unquantized=False``.
        Expected: ``True`` by default, ``False`` when set.
        Check: the field of both.
        """
        self.assertIs(QATConfig(epochs=3, lr=1e-4).freeze_unquantized, True)
        self.assertIs(
            QATConfig(epochs=3, lr=1e-4, freeze_unquantized=False).freeze_unquantized, False
        )

    def test_val_check_interval_default_and_bounds(self) -> None:
        """Test that validation runs four times an epoch by default and never zero times.

        Input: a block without the key and a block with ``val_check_interval=0``.
        Expected: 0.25 by default; zero is refused.
        Check: the default and the error message.
        """
        self.assertEqual(QATConfig(epochs=3, lr=1e-4).val_check_interval, 0.25)
        with self.assertRaisesRegex(ValidationError, "val_check_interval"):
            QATConfig(epochs=3, lr=1e-4, val_check_interval=0.0)

    def test_schedule_rejects_unknown_type(self) -> None:
        """Test that an unknown schedule type is refused.

        Input: ``schedule: linear``.
        Expected: ``ValidationError`` naming ``schedule``.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValidationError, "schedule"):
            QATConfig.model_validate({"epochs": 3, "lr": 1e-4, "schedule": "linear"})

    def test_qat_config_round_trips(self) -> None:
        """Test that a QAT section survives its serialized form.

        Input: a QAT section with a ``one_cycle`` schedule and one knob.
        Expected: ``to_dict`` reads back to an equal config.
        Check: the equality after the round trip.
        """
        qat = QuantizationConfig.from_dict(
            {
                "enabled": True,
                "mode": "qat",
                "qat": {
                    "epochs": 2,
                    "lr": 1e-5,
                    "schedule": {"type": "one_cycle", "div_factor": 5},
                },
            }
        )
        self.assertEqual(QuantizationConfig.from_dict(qat.to_dict()), qat)


class TestQATScheduleConfig(unittest.TestCase):
    """The QAT schedule validates its knobs and builds the Lightning scheduler config."""

    def test_knob_must_match_type(self) -> None:
        """Test that a knob of another schedule type, or an unknown one, is refused.

        Input: ``pct_start`` under ``cosine`` and an unknown ``warmup`` key.
        Expected: ``ValidationError`` for both.
        Check: the two error messages.
        """
        with self.assertRaisesRegex(ValidationError, "do not apply to type 'cosine'"):
            QATScheduleConfig.model_validate({"type": "cosine", "pct_start": 0.3})
        with self.assertRaisesRegex(ValidationError, "warmup"):
            QATScheduleConfig.model_validate({"type": "cosine", "warmup": 1})

    def test_value_bounds(self) -> None:
        """Test that out-of-range knobs are refused.

        Input: ``final_lr_ratio`` 0, ``pct_start`` 1.5 and ``div_factor`` 0.5.
        Expected: ``ValidationError`` naming the knob each time.
        Check: the three error messages.
        """
        with self.assertRaisesRegex(ValidationError, "final_lr_ratio"):
            QATScheduleConfig.model_validate({"type": "cosine", "final_lr_ratio": 0.0})
        with self.assertRaisesRegex(ValidationError, "pct_start"):
            QATScheduleConfig.model_validate({"type": "one_cycle", "pct_start": 1.5})
        with self.assertRaisesRegex(ValidationError, "div_factor"):
            QATScheduleConfig.model_validate({"type": "one_cycle", "div_factor": 0.5})

    def test_cosine_builds_no_warmup_one_cycle(self) -> None:
        """Test that the cosine schedule is a ``OneCycleLR`` without warmup.

        Input: the cosine schedule with a peak lr of 1e-5.
        Expected: a partial ``OneCycleLR`` node starting at the peak, stepped every iteration.
        Check: the node's fields, the missing ``total_steps`` and the scheduler config.
        """
        scheduler, scheduler_config = QATScheduleConfig.model_validate(
            "cosine"
        ).build_lightning_scheduler(1e-5)
        self.assertEqual(scheduler["_target_"], "torch.optim.lr_scheduler.OneCycleLR")
        self.assertEqual(scheduler["max_lr"], 1e-5)
        self.assertEqual(scheduler["div_factor"], 1.0)
        self.assertEqual(scheduler["pct_start"], 0.0)
        self.assertEqual(scheduler["final_div_factor"], 100.0)
        self.assertIs(scheduler["cycle_momentum"], False)
        self.assertNotIn("total_steps", scheduler)
        self.assertEqual(scheduler_config, {"interval": "step"})

    def test_one_cycle_passes_its_knobs(self) -> None:
        """Test that the one-cycle schedule forwards its knobs.

        Input: the ``one_cycle`` schedule with momentum cycling.
        Expected: the default knobs and the momentum settings in the node.
        Check: the node's fields.
        """
        scheduler, _ = QATScheduleConfig.model_validate(
            {"type": "one_cycle", "cycle_momentum": True}
        ).build_lightning_scheduler(1e-4)
        self.assertEqual(scheduler["div_factor"], 10.0)
        self.assertEqual(scheduler["pct_start"], 0.4)
        self.assertEqual(scheduler["final_div_factor"], 1.0e4)
        self.assertIs(scheduler["cycle_momentum"], True)
        self.assertEqual(scheduler["base_momentum"], 0.85)

    def test_constant_has_no_scheduler(self) -> None:
        """Test that the constant schedule builds no scheduler.

        Input: the ``constant`` schedule.
        Expected: no scheduler node and no scheduler config.
        Check: the returned pair is ``(None, None)``.
        """
        self.assertEqual(
            QATScheduleConfig.model_validate("constant").build_lightning_scheduler(1e-5),
            (None, None),
        )

    def test_cosine_matches_the_torch_curve(self) -> None:
        """Test that the built node gives a cosine decay from the peak in torch.

        Input: the cosine node passed to ``OneCycleLR`` over 100 steps, peak lr 1e-5.
        Expected: the lr starts at the peak, is about half way down at step 50 and ends
            at 1 % of the peak.
        Check: the lr at steps 0, 50 and 99.
        """
        scheduler_config, _ = QATScheduleConfig.model_validate("cosine").build_lightning_scheduler(
            1e-5
        )
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-5)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            total_steps=100,
            max_lr=scheduler_config["max_lr"],
            anneal_strategy=scheduler_config["anneal_strategy"],
            div_factor=scheduler_config["div_factor"],
            pct_start=scheduler_config["pct_start"],
            final_div_factor=scheduler_config["final_div_factor"],
            cycle_momentum=scheduler_config["cycle_momentum"],
        )
        lrs = []
        for _ in range(100):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        np.testing.assert_allclose(lrs[0], 1e-5, rtol=1e-3)
        np.testing.assert_allclose(lrs[50], 4.9e-6, rtol=0.05)
        np.testing.assert_allclose(lrs[99], 1e-7, rtol=0.05)
