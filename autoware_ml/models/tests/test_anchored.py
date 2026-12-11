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

"""Unit tests for the anchored modules and the hooks that fill them."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import tempfile
import unittest

import lightning as L
import numpy as np
import torch
from jaxtyping import Float, Float32

from autoware_ml.datamodule.anchors.base import AnchorRecipe
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.models.anchored import AnchoredMixin, AnchoredModelMixin
from autoware_ml.utils.checkpoints import load_matching_weights


class _Offsets(AnchoredMixin, torch.nn.Module):
    """Module holding three data-derived offsets."""

    anchor_names = ("offsets",)

    def __init__(self, anchor_recipe: AnchorRecipe) -> None:
        super().__init__(anchor_recipe)
        self.register_buffer("offsets", torch.zeros(3))

    def load_anchors(self, arrays: Mapping[str, Float32[np.ndarray, "..."]]) -> None:
        self.offsets.copy_(self.anchor_tensor(arrays, "anchors", (3,)))


class _OffsetsRecipe(AnchorRecipe):
    """Recipe of the offsets that counts its builds."""

    name = "offsets"
    task_types = ()

    def __init__(self, cache_path: str) -> None:
        super().__init__(cache_path)
        self.builds = 0

    def hash_repr(self) -> str:
        return "_OffsetsRecipe()"

    def build(self, datasets: Any) -> dict[str, Float[np.ndarray, "..."]]:
        self.builds += 1
        return {"anchors": np.arange(3.0)}


class _AnchoredModel(AnchoredModelMixin, L.LightningModule):
    """A model with one learned scale and one module whose anchors come from the data."""

    def __init__(self, cache_path: Path) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.offsets = _Offsets(_OffsetsRecipe(str(cache_path)))


def _attach_trainer(model: L.LightningModule, datamodule: object | None) -> None:
    """Attach a stand-in trainer carrying the given datamodule."""
    model.trainer = SimpleNamespace(datamodule=datamodule)


def _attach_split(model: L.LightningModule) -> None:
    """Attach a stand-in trainer whose DataModule serves a fixed training split."""
    datamodule = DataModule.__new__(DataModule)
    datamodule.splitter = "splitter"
    datamodule.split_datasets = lambda split: [(SimpleNamespace(database_hash="db"), None)]
    _attach_trainer(model, datamodule)


def _trained(cache_path: Path) -> _AnchoredModel:
    """A model whose anchors were filled with sevens, like weights of a trained model."""
    model = _AnchoredModel(cache_path)
    model.offsets.initialize_anchors({"anchors": np.full(3, 7.0)})
    return model


class TestAnchoredModelMixin(unittest.TestCase):
    """The hooks build the missing anchors once and fill every module that lacks them."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_a_model_trained_from_scratch_builds_its_anchors_once_and_fills_them(self) -> None:
        """
        Input: two models whose module lacks anchors, prepared and configured like two runs.
        Expected: the first preparation builds the anchors into the cache, every configuration
          fills the module from there, a filled module needs nothing more.
        """
        first, second = _AnchoredModel(self.cache_path), _AnchoredModel(self.cache_path)
        for model in (first, second):
            _attach_split(model)
            model.prepare_data()
            model.configure_model()
            model.configure_model()

        self.assertEqual(first.offsets.anchor_recipe.builds, 1)
        self.assertEqual(second.offsets.anchor_recipe.builds, 0)
        torch.testing.assert_close(second.offsets.offsets, torch.arange(3.0))
        self.assertTrue(bool(second.offsets.anchors_ready))

    def test_a_model_from_weights_reads_no_anchor_cache(self) -> None:
        """
        Input: a model whose module took its anchors from the weights of another one.
        Expected: preparation and configuration leave the anchors alone and need no datamodule.
        """
        model = _AnchoredModel(self.cache_path)
        model.load_state_dict(_trained(self.cache_path).state_dict())
        _attach_trainer(model, None)

        model.prepare_data()
        model.configure_model()

        self.assertEqual(model.offsets.anchor_recipe.builds, 0)
        self.assertEqual(list(self.cache_path.iterdir()), [])
        torch.testing.assert_close(model.offsets.offsets, torch.full((3,), 7.0))

    def test_a_model_without_a_datamodule_cannot_build_its_anchors(self) -> None:
        """
        Input: a model whose module lacks anchors, prepared by a trainer without a DataModule.
        Expected: ValueError naming the missing DataModule, the anchors need its data.
        """
        model = _AnchoredModel(self.cache_path)
        _attach_trainer(model, None)

        with self.assertRaisesRegex(ValueError, "the trainer needs a DataModule, got NoneType"):
            model.prepare_data()


class TestAnchoredMixin(unittest.TestCase):
    """The anchors and their ready flag load together, and arrays keep their shape."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_the_anchors_and_their_ready_flag_load_together(self) -> None:
        """
        Input: the weights of an anchored model without its anchors, or without their flag.
        Expected: the flag would vouch for anchors that did not load, or loaded anchors would be
          rebuilt from the cache, so the load is refused with the missing key.
        """
        weights = _trained(self.cache_path).state_dict()
        for left_out in ("offsets.offsets", "offsets.anchors_ready"):
            with self.subTest(left_out=left_out):
                partial = {key: value for key, value in weights.items() if key != left_out}
                with self.assertRaisesRegex(ValueError, left_out):
                    _AnchoredModel(self.cache_path).load_state_dict(partial, strict=False)

    def test_weights_with_all_or_none_of_the_anchor_state_load(self) -> None:
        """
        Input: the full weights of an anchored model, and its weights without the anchored module.
        Expected: both load, the first with ready anchors, the second leaves the anchors pending.
        """
        trained = _trained(self.cache_path)
        full, headless = _AnchoredModel(self.cache_path), _AnchoredModel(self.cache_path)

        full.load_state_dict(trained.state_dict())
        headless.load_state_dict({"scale": trained.scale.detach()}, strict=False)

        self.assertTrue(bool(full.offsets.anchors_ready))
        torch.testing.assert_close(full.offsets.offsets, torch.full((3,), 7.0))
        self.assertFalse(bool(headless.offsets.anchors_ready))

    def test_anchors_skipped_for_their_shape_refuse_the_load(self) -> None:
        """
        Input: weights whose ready anchors have another shape, loaded skipping mismatched shapes.
        Expected: the skip drops the anchors but keeps their ready flag, so the load is refused.
        """
        weights = _AnchoredModel(self.cache_path).state_dict()
        weights["offsets.offsets"] = torch.zeros(4)
        weights["offsets.anchors_ready"] = torch.tensor(True)
        path = self.cache_path / "weights.ckpt"
        torch.save({"state_dict": weights}, path)

        with self.assertRaisesRegex(ValueError, "offsets.offsets"):
            load_matching_weights(
                _AnchoredModel(self.cache_path), path, skip_mismatched_shapes=True
            )

    def test_an_anchor_array_of_another_shape_is_refused(self) -> None:
        """
        Input: a recipe array of four values for a module expecting three.
        Expected: ValueError naming both shapes.
        """
        with self.assertRaisesRegex(
            ValueError, r"anchors have the shape \(4,\), the module expects \(3,\)"
        ):
            AnchoredMixin.anchor_tensor({"anchors": np.zeros(4, dtype=np.float32)}, "anchors", (3,))
