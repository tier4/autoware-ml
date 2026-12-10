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

"""Stable integer identities of annotation instance tokens."""

import unittest

from autoware_ml.geometry.bbox_3d.base_bbox3d import BaseBBoxes3D


class TestInstanceIds(unittest.TestCase):
    def test_equal_tokens_map_to_one_non_negative_id(self) -> None:
        """
        Input: three tokens, the first and the last equal.
        Expected: int64 ids, equal for the equal tokens, different otherwise, none negative.
        """
        ids = BaseBBoxes3D.hash_instance_ids(["a3f1", "77c0", "a3f1"])

        self.assertEqual(ids.dtype.name, "int64")
        self.assertEqual(ids[0], ids[2])
        self.assertNotEqual(ids[0], ids[1])
        self.assertTrue((ids >= 0).all())

    def test_an_id_is_the_same_in_every_process(self) -> None:
        """
        Input: a known token.
        Expected: its fixed id, which the salted built-in hash would change from run to run.
        """
        self.assertEqual(BaseBBoxes3D.hash_instance_ids(["a3f1"]).tolist(), [8283816300413596152])

    def test_no_token_gives_an_empty_id_array(self) -> None:
        """
        Input: no token.
        Expected: an empty int64 array.
        """
        ids = BaseBBoxes3D.hash_instance_ids([])

        self.assertEqual(ids.dtype.name, "int64")
        self.assertEqual(ids.shape, (0,))
