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

"""Unit tests for the label sets of a taxonomy level and the dataset options."""

import pickle
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pydantic import ValidationError

from autoware_ml.databases.argoverse2.av2_motion_scenarios import AV2MotionScenarios
from autoware_ml.databases.nuscenes.nuscenes_scenarios import NuScenesScenarios
from autoware_ml.databases.scenarios import CategoryAliases, DatasetParams, ScenarioData
from autoware_ml.databases.t4dataset import t4records_generator
from autoware_ml.databases.t4dataset.t4dataset import T4Dataset, T4ScenarioRecords
from autoware_ml.databases.t4dataset.t4records_generator import T4RecordsGenerator
from autoware_ml.databases.t4dataset.t4scenarios import T4Scenarios
from autoware_ml.types.sensor import LidarChannel
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary

_VOCABULARY = LabelVocabulary(
    {
        "pole": "pole",
        "traffic_sign": "traffic_sign",
        "vertical_thin": "legacy_vertical_thin",
        "manmade": "legacy_manmade",
        "building": "building",
        "ignored": None,
    }
)
_CLASSES = ["building", "vertical_thin", "traffic_sign"]
_SET_MAPPING = {
    "pole": "vertical_thin",
    "traffic_sign": "traffic_sign",
    "legacy_vertical_thin": "legacy_vertical_thin_set",
    "legacy_manmade": "legacy_manmade_set",
    "building": "building",
}
_SETS = {
    "legacy_vertical_thin_set": ["vertical_thin", "traffic_sign"],
    "legacy_manmade_set": ["building", "vertical_thin", "traffic_sign"],
}


def _taxonomy(
    class_mapping: Mapping[str, str | None] = _SET_MAPPING,
    class_sets: Mapping[str, Sequence[str]] | None = _SETS,
    ignore_index: int = -1,
) -> LabelTaxonomy:
    """Taxonomy over the test vocabulary, with label sets unless told otherwise."""
    return LabelTaxonomy(
        vocabulary=_VOCABULARY,
        class_names=_CLASSES,
        class_mapping=class_mapping,
        ignore_index=ignore_index,
        class_sets=class_sets,
    )


def _dataset_params(**options: object) -> DatasetParams:
    """Dataset parameters of a small test corpus with the given dataset options."""
    return DatasetParams(dataset_name="db", sample_steps=1, **options)


class TestLabelSets(unittest.TestCase):
    """Unit tests for the label sets of LabelTaxonomy."""

    def test_set_fine_names_resolve_past_the_classes(self) -> None:
        """
        Test that fine labels mapped to a set resolve to num_classes + set position.

        Input: a taxonomy of three classes and two label sets.
        Expected: class fine labels resolve to their class index, set fine labels to 3 and 4,
            an ignored label to the ignore index.
        Check: num_classes, the set order and resolve_index of every raw name.
        """
        taxonomy = _taxonomy()

        self.assertEqual(taxonomy.num_classes, 3)
        self.assertEqual(
            tuple(taxonomy.class_sets), ("legacy_vertical_thin_set", "legacy_manmade_set")
        )
        expected_indices = {
            "pole": 1,
            "traffic_sign": 2,
            "vertical_thin": 3,
            "manmade": 4,
            "ignored": -1,
        }
        for raw_name, index in expected_indices.items():
            with self.subTest(raw_name=raw_name):
                self.assertEqual(taxonomy.resolve_index(raw_name), index)
        self.assertEqual(taxonomy.class_name("legacy_vertical_thin"), "legacy_vertical_thin_set")

    def test_sets_are_part_of_the_definition_string(self) -> None:
        """
        Test that sets enter the string form only when the level has some.

        Input: the same taxonomy with label sets and without them.
        Expected: the sets appear in the string form of the first only, so a taxonomy without
            sets keeps the hash it had before label sets existed.
        Check: the string forms, the equality and the empty class_sets.
        """
        with_sets = _taxonomy()
        without = _taxonomy(
            class_mapping={
                "pole": "vertical_thin",
                "traffic_sign": "traffic_sign",
                "legacy_vertical_thin": "vertical_thin",
                "legacy_manmade": "building",
                "building": "building",
            },
            class_sets=None,
        )

        self.assertIn("legacy_vertical_thin_set", str(with_sets))
        self.assertNotEqual(with_sets, without)
        self.assertEqual(dict(without.class_sets), {})
        # A level without sets keeps the string form, and so the hash, it had before sets existed
        self.assertNotIn("class_sets", str(without))

    def test_invalid_sets_are_rejected(self) -> None:
        """
        Test that malformed label sets raise a descriptive error.

        Input: a set named like a class, a singleton set, a set with an untrained class, and
            a fine label mapped to a set that is not declared.
        Expected: LabelTaxonomy raises a ValueError for each.
        Check: the error message of each case.
        """
        cases = {
            "collides with a trained class": {"building": ["building", "vertical_thin"]},
            "at least two distinct classes": {
                "legacy_vertical_thin_set": ["vertical_thin"],
                "legacy_manmade_set": _CLASSES,
            },
            "which are not trained": {
                "legacy_vertical_thin_set": ["vertical_thin", "flag"],
                "legacy_manmade_set": _CLASSES,
            },
            "not a trained class": {"legacy_manmade_set": _CLASSES},
        }
        for message, class_sets in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    _taxonomy(class_sets=class_sets)

    def test_ignore_index_must_not_collide_with_a_set_index(self) -> None:
        """
        Test that the ignore index lies outside the class and the set indices.

        Input: ignore indices 3 and 4, the indices of the two sets, and 5, past them.
        Expected: the first two raise, the last one is accepted.
        Check: the error message and the index an ignored label resolves to.
        """
        for ignore_index in (3, 4):
            with self.subTest(ignore_index=ignore_index):
                with self.assertRaisesRegex(ValueError, "class and label set indices 0..4"):
                    _taxonomy(ignore_index=ignore_index)
        self.assertEqual(_taxonomy(ignore_index=5).resolve_index("ignored"), 5)


class TestDatasetParams(unittest.TestCase):
    """Unit tests for the dataset options of DatasetParams and their scenario data."""

    def test_default_options_keep_the_string_form(self) -> None:
        """
        Test that options at their default stay out of the hash input.

        Input: dataset parameters without options.
        Expected: empty aliases and the hash input the parameters had before options existed.
        Check: category_aliases and hash_repr.
        """
        plain = _dataset_params()

        self.assertEqual(plain.category_aliases, {})
        self.assertEqual(
            plain.hash_repr,
            "DatasetParams(dataset_name='db', sample_steps=1)",
        )

    def test_set_options_enter_the_string_form(self) -> None:
        """
        Test that every dataset option set away from its default enters the hash input.

        Input: dataset parameters with require_semantic_mask and one category alias.
        Expected: both options appended to the hash input, the aliases as sorted pairs.
        Check: hash_repr equals the exact expected string.
        """
        params = _dataset_params(
            require_semantic_mask=True,
            category_aliases={"manmade": "legacy_manmade"},
        )

        self.assertEqual(
            params.hash_repr,
            "DatasetParams(dataset_name='db', sample_steps=1, require_semantic_mask=True, "
            "category_aliases=[('manmade', 'legacy_manmade')])",
        )

    def test_category_aliases_reach_the_scenario(self) -> None:
        """
        Test that the aliases are carried into the scenario data and its hash input.

        Input: dataset parameters with options, passed to the T4 scenario builder.
        Expected: the parameters differ from the defaults, and the scenario data holds the
            aliases and names them in its hash input.
        Check: equality, the aliases of the scenario and both hash inputs.
        """
        aliased = _dataset_params(
            require_semantic_mask=True, category_aliases={"manmade": "legacy_manmade"}
        )

        self.assertNotEqual(aliased, _dataset_params())
        self.assertIn("legacy_manmade", aliased.hash_repr)
        scenario = T4Scenarios._build_scenario_data("scene/0", aliased)
        self.assertEqual(scenario.dataset_params.category_aliases, {"manmade": "legacy_manmade"})
        self.assertIn("legacy_manmade", scenario.hash_repr)

    def test_category_aliases_are_an_immutable_copy(self) -> None:
        """
        Test that the aliases are copied into an immutable mapping with a stable identity.

        Input: dataset parameters built from an alias dictionary that is changed afterwards.
        Expected: the parameters keep the original aliases and hash input, offer no way to
            change them, and survive a pickle round trip, as the records workers need.
        Check: the aliases, hash_repr, item assignment, and the unpickled copy.
        """
        aliases = {"manmade": "legacy_manmade"}
        params = _dataset_params(category_aliases=aliases)
        hash_repr = params.hash_repr

        aliases["manmade"] = "building"
        aliases["sidewalk"] = "legacy_sidewalk"

        self.assertIsInstance(params.category_aliases, CategoryAliases)
        self.assertEqual(params.category_aliases, {"manmade": "legacy_manmade"})
        self.assertEqual(params.hash_repr, hash_repr)
        with self.assertRaises(TypeError):
            params.category_aliases["manmade"] = "building"
        self.assertEqual(
            hash(params.category_aliases),
            hash(CategoryAliases(aliases={"manmade": "legacy_manmade"})),
        )
        restored = pickle.loads(pickle.dumps(params))
        self.assertEqual(restored, params)
        self.assertEqual(restored.category_aliases, {"manmade": "legacy_manmade"})
        self.assertEqual(params.model_dump()["category_aliases"], {"manmade": "legacy_manmade"})


class TestDatasetOptionsOnOtherDatabases(unittest.TestCase):
    """Unit tests for the dataset options on the databases that do not read them."""

    def test_non_t4_scenarios_reject_a_dataset_option(self) -> None:
        """
        Test that the nuScenes and Argoverse 2 scenarios reject a dataset option.

        Input: each option set away from its default, for both scenario builders.
        Expected: the builder raises before reading the corpus, naming the option.
        Check: a ValidationError naming the option for every builder and option.
        """
        builders = {"nuscenes": NuScenesScenarios, "argoverse2": AV2MotionScenarios}
        options = {
            "require_semantic_mask": {"require_semantic_mask": True},
            "category_aliases": {"category_aliases": {"manmade": "legacy_manmade"}},
            "non_key_frames": {"non_key_frames": True},
        }
        for builder_name, builder in builders.items():
            for option_name, option in options.items():
                with self.subTest(builder=builder_name, option=option_name):
                    params = DatasetParams(dataset_name="train", sample_steps=1, **option)
                    with self.assertRaisesRegex(ValidationError, option_name):
                        builder(scenario_root_path="/nonexistent", dataset_params=[params])

    def test_default_options_pass_the_check(self) -> None:
        """
        Test that dataset parameters at their defaults pass the option check.

        Input: dataset parameters without options.
        Expected: reject_dataset_options does not raise.
        Check: the call returns None.
        """
        self.assertIsNone(_dataset_params().reject_dataset_options("NuScenes"))


class StubDevkit:
    """Devkit stub holding the samples and the semantic mask records of one scene."""

    def __init__(self, num_samples: int, labelled_samples: Sequence[int]) -> None:
        """
        Initialize a scene of samples whose lidar frame is named after the sample.

        Args:
          num_samples: Number of samples of the scene.
          labelled_samples: Indices of the samples whose lidar frame has a semantic mask.
        """
        self.sample = [
            SimpleNamespace(token=f"sample{index}", data={LidarChannel.LIDAR_TOP: f"frame{index}"})
            for index in range(num_samples)
        ]
        self.lidarseg = [
            SimpleNamespace(
                sample_data_token=f"frame{index}", filename=f"lidarseg/frame{index}.bin"
            )
            for index in labelled_samples
        ]

    def get(self, schema: str, token: str) -> SimpleNamespace:
        """Every lidar frame of the scene is a key frame."""
        return SimpleNamespace(is_key_frame=True)


class TestRequireSemanticMask(unittest.TestCase):
    """Unit tests for the require_semantic_mask option of the T4 records generator."""

    def setUp(self) -> None:
        """Create a scene directory for the generator under a temporary database root."""
        self._root = tempfile.TemporaryDirectory()
        self.addCleanup(self._root.cleanup)
        scene_dir = Path(self._root.name) / "db" / "scene" / "0"
        (scene_dir / "annotation").mkdir(parents=True)
        # The stubs hand out 1.0 records, so the scene is a 1.0 scene: it has a manifest
        (scene_dir / "manifest.json").write_text("{}")

    def _generator(
        self, devkit: StubDevkit, sample_steps: int, require_semantic_mask: bool
    ) -> T4RecordsGenerator:
        """
        Build a records generator over a stub scene whose records are their sample index.

        Args:
          devkit: Stub scene to read.
          sample_steps: Stride over the samples.
          require_semantic_mask: Whether to keep the labelled samples only.

        Returns:
          T4RecordsGenerator: Generator whose records are the indices of the kept samples.
        """
        params = DatasetParams(
            dataset_name="db",
            sample_steps=sample_steps,
            require_semantic_mask=require_semantic_mask,
        )
        with (
            mock.patch.object(t4records_generator, "T4Devkit", return_value=devkit),
            mock.patch.object(T4RecordsGenerator, "_load_box_table", return_value=[]),
        ):
            generator = T4RecordsGenerator(
                database_root_path=self._root.name,
                scenario_data=ScenarioData(
                    dataset_params=params, scenario_id="scene", scenario_version="0"
                ),
                lidar_channel=LidarChannel.LIDAR_TOP,
                lidar_pointcloud_num_features=5,
                box_annotation_dir="annotation",
                box3d_pipelines=[],
            )
        generator.extract_t4_sample_record = lambda sample, sample_index: SimpleNamespace(
            to_dataset_record=lambda: sample_index
        )
        return generator

    def test_stride_runs_over_the_labelled_samples(self) -> None:
        """
        Test that the stride of sample_steps runs over the labelled samples only.

        Input: a scene of 200 samples labelled every 10th from sample 3, with sample steps 1,
            2, 5 and 10.
        Expected: steps 1 keep the 20 labelled samples, and every larger step keeps every
            step-th labelled sample instead of missing them all.
        Check: the sample indices of the records.
        """
        labelled = list(range(3, 200, 10))
        for sample_steps in (1, 2, 5, 10):
            with self.subTest(sample_steps=sample_steps):
                generator = self._generator(StubDevkit(200, labelled), sample_steps, True)
                self.assertEqual(
                    list(generator.generate_dataset_records()), labelled[::sample_steps]
                )

    def test_without_the_option_every_stride_sample_is_kept(self) -> None:
        """
        Test that without require_semantic_mask the stride runs over every sample.

        Input: the same scene with sample steps 10 and the option off.
        Expected: samples 0, 10, ..., 190, labelled or not.
        Check: the sample indices of the records.
        """
        generator = self._generator(StubDevkit(200, range(3, 200, 10)), 10, False)

        self.assertEqual(list(generator.generate_dataset_records()), list(range(0, 200, 10)))

    def test_scene_without_labelled_samples_is_an_error(self) -> None:
        """
        Test that a scene listed in the split without labelled samples raises.

        Input: a scene of 20 samples without semantic masks and the option on.
        Expected: a ValueError naming the dataset, the scenario and the missing masks.
        Check: the error message.
        """
        generator = self._generator(StubDevkit(20, []), 1, True)

        with self.assertRaisesRegex(
            ValueError,
            "Scenario scene of dataset db contributes no records: none of its 20 samples has "
            "a semantic mask",
        ):
            generator.generate_dataset_records()

    def test_scene_without_samples_is_an_error(self) -> None:
        """
        Test that a scene without samples raises.

        Input: a scene of no samples and the option off.
        Expected: a ValueError naming the scenario and the empty scene.
        Check: the error message.
        """
        generator = self._generator(StubDevkit(0, []), 1, False)

        with self.assertRaisesRegex(
            ValueError,
            "Scenario scene of dataset db contributes no records: its scene has no samples",
        ):
            generator.generate_dataset_records()

    def test_a_sample_without_a_lidar_frame_is_no_record(self) -> None:
        """
        Input: a scene of three labelled samples whose second sample has no frame of the lidar
          channel, read with and without require_semantic_mask. The sample table lists a
          sample for every frame of the recording, so such a sample is a frame of another
          sensor.
        Expected: the first and the third sample are the records, with their position among
          the samples that have a lidar frame.
        """
        for require_semantic_mask in (False, True):
            with self.subTest(require_semantic_mask=require_semantic_mask):
                devkit = StubDevkit(3, [0, 1, 2])
                devkit.sample[1].data = {}
                generator = self._generator(devkit, 1, require_semantic_mask)

                self.assertEqual(generator.generate_dataset_records(), [0, 1])


class TestCategoryAliasCheck(unittest.TestCase):
    """Unit tests for the dataset level check of the category aliases."""

    @staticmethod
    def _scenario(params: DatasetParams, *category_names: str) -> T4ScenarioRecords:
        """Records of one scene without samples whose category table lists the given names."""
        return T4ScenarioRecords(
            dataset_params=params, records=[], mask_category_names=frozenset(category_names)
        )

    def test_alias_matching_some_scene_of_the_dataset_passes(self) -> None:
        """
        Test that an alias key needs to match a mask category in one scene of its dataset only.

        Input: a dataset aliasing sidewalk and manmade, one scene listing sidewalk only and
            another listing manmade only, and a dataset without aliases.
        Expected: no error.
        Check: the check returns None.
        """
        aliased = _dataset_params(
            category_aliases={"sidewalk": "legacy_sidewalk", "manmade": "legacy_manmade"}
        )
        plain = DatasetParams(dataset_name="other", sample_steps=1)
        scenarios = [
            self._scenario(aliased, "sidewalk", "road"),
            self._scenario(aliased, "manmade"),
            self._scenario(plain, "road"),
        ]

        self.assertIsNone(T4Dataset._check_category_aliases(scenarios))

    def test_alias_matching_no_scene_of_the_dataset_raises(self) -> None:
        """
        Test that a misspelt alias key fails instead of renaming nothing.

        Input: a dataset aliasing sidewalk_typo, whose scenes list sidewalk, and another dataset
            whose scene lists sidewalk_typo.
        Expected: a ValueError naming the key and the dataset, since the other dataset's
            categories do not count.
        Check: the error message.
        """
        aliased = _dataset_params(category_aliases={"sidewalk_typo": "legacy_sidewalk"})
        other = DatasetParams(dataset_name="other", sample_steps=1)
        scenarios = [self._scenario(aliased, "sidewalk"), self._scenario(other, "sidewalk_typo")]

        with self.assertRaisesRegex(ValueError, r"\['sidewalk_typo'\] of dataset 'db'"):
            T4Dataset._check_category_aliases(scenarios)

    def test_generator_lists_the_raw_mask_category_names(self) -> None:
        """
        Test that the records generator lists the mask category names before the aliases.

        Input: a scene whose category table lists sidewalk and road, with sidewalk aliased.
        Expected: the raw names, not the renamed one.
        Check: mask_category_names.
        """
        generator = T4RecordsGenerator.__new__(T4RecordsGenerator)
        generator.t4_devkit_dataset = SimpleNamespace(
            get_table=lambda schema_name: [
                SimpleNamespace(name="sidewalk", index=0),
                SimpleNamespace(name="road", index=1),
            ]
        )

        self.assertEqual(generator.mask_category_names(), frozenset({"sidewalk", "road"}))
