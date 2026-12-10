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

"""Tests for checkpoint-resume support: rolling last checkpoint and config-authoritative
callback state."""

from __future__ import annotations

import torch
from omegaconf import OmegaConf

from autoware_ml.callbacks.early_stopping import EarlyStopping
from autoware_ml.utils.runtime import instantiate_callbacks, set_checkpoint_dir


def _early_stopping_state(patience: int, wait_count: int) -> dict:
    return {
        "wait_count": wait_count,
        "stopped_epoch": 0,
        "best_score": torch.tensor(1.0),
        "patience": patience,
    }


class TestConfigAuthoritativeEarlyStopping:
    def test_configured_patience_wins_over_checkpoint(self, caplog) -> None:
        callback = EarlyStopping(monitor="val/loss", patience=40, mode="min")

        with caplog.at_level("WARNING"):
            callback.load_state_dict(_early_stopping_state(patience=15, wait_count=7))

        assert callback.patience == 40
        assert "patience" in caplog.text

    def test_runtime_state_is_restored(self) -> None:
        callback = EarlyStopping(monitor="val/loss", patience=40, mode="min")

        callback.load_state_dict(_early_stopping_state(patience=15, wait_count=7))

        assert callback.wait_count == 7
        assert float(callback.best_score) == 1.0

    def test_identical_configuration_restores_silently(self, caplog) -> None:
        callback = EarlyStopping(monitor="val/loss", patience=15, mode="min")

        with caplog.at_level("WARNING"):
            callback.load_state_dict(_early_stopping_state(patience=15, wait_count=3))

        assert callback.patience == 15
        assert caplog.text == ""


class TestDefaultCheckpointCallbacks:
    def test_rolling_last_checkpoint_saves_unconditionally(self, tmp_path) -> None:
        cfg = OmegaConf.create(
            {
                "callbacks": {
                    "model_checkpoint": {
                        "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                        "monitor": "val/loss",
                        "dirpath": str(tmp_path),
                        "filename": "best",
                        "save_top_k": 1,
                        "mode": "min",
                    },
                    "model_checkpoint_last": {
                        "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                        "dirpath": str(tmp_path),
                        "filename": "last",
                        "save_top_k": 1,
                        "enable_version_counter": False,
                    },
                }
            }
        )

        set_checkpoint_dir(cfg, tmp_path / "checkpoints")
        callbacks = instantiate_callbacks(cfg)

        assert len(callbacks) == 2
        best_callback, last_callback = callbacks
        assert best_callback.monitor == "val/loss"
        assert last_callback.monitor is None
        assert all(cb.dirpath == str(tmp_path / "checkpoints") for cb in callbacks)
