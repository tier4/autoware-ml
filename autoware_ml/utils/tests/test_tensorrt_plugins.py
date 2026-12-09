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

"""Tests for the TensorRT plugin libraries of a deploy and the registration of the plugins."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import tensorrt as trt

from autoware_ml.utils import tensorrt_plugins
from autoware_ml.utils.tensorrt_plugins import (
    _load_plugin_library,
    register_tensorrt_plugins,
    resolve_tensorrt_plugin_libraries,
)


class _FakeTensorRT:
    """The parts of the ``tensorrt`` module the registration calls, recording the built-ins."""

    def __init__(self, events: list[str]) -> None:
        self.builtin_loggers: list[trt.Logger] = []
        self._events = events

    def init_libnvinfer_plugins(self, logger: trt.Logger, namespace: str) -> None:
        del namespace
        self.builtin_loggers.append(logger)
        self._events.append("register the built-in plugins")


class _FakeLibraryLoader:
    """``ctypes.CDLL``: records each load, and fails a library's next load when told to."""

    def __init__(self, events: list[str]) -> None:
        self._events = events
        self.paths: list[str] = []
        self.modes: list[int] = []
        self.failing_once: set[str] = set()

    def __call__(self, path: str, mode: int) -> None:
        name = Path(path).name
        self.paths.append(path)
        self.modes.append(mode)
        self._events.append(f"load {name}")
        if name in self.failing_once:
            self.failing_once.discard(name)
            raise OSError("dependency.so: cannot open shared object file")


class _PluginLibrariesTestCase(unittest.TestCase):
    """Plugin library files in a temporary directory, loaded through fake ``tensorrt`` and CDLL."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name).resolve()
        self.events: list[str] = []
        self.tensorrt = _FakeTensorRT(self.events)
        for name in ("core.so", "sparse.so"):
            (self.directory / name).touch()
        self.loader = _FakeLibraryLoader(self.events)
        for patcher in (
            patch.object(tensorrt_plugins, "trt", self.tensorrt),
            patch.object(tensorrt_plugins.ctypes, "CDLL", self.loader),
            patch.object(tensorrt_plugins, "_LOADED_PLUGIN_LIBRARIES", set()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def library(self, name: str) -> str:
        """Return the path of a library file in the temporary directory.

        Args:
            name: The file name.

        Returns:
            The absolute path, as a string.
        """
        return str(self.directory / name)


class TestResolveTensorrtPluginLibraries(_PluginLibrariesTestCase):
    """Unit tests for resolve_tensorrt_plugin_libraries."""

    def test_returns_the_listed_files_in_order_and_none_without_a_list(self) -> None:
        """Test that a list of library files comes back as listed, and no list as no library.

        Input: a section listing two library files, then sections without the key, with null
            and with an empty list.
        Expected: the two paths in the listed order; an empty tuple for the other three.
        Check: the returned tuples.
        """
        listed = [self.library("sparse.so"), self.library("core.so")]
        self.assertEqual(
            resolve_tensorrt_plugin_libraries(OmegaConf.create({"plugin_libraries": listed})),
            tuple(listed),
        )
        for section in ({}, {"plugin_libraries": None}, {"plugin_libraries": []}):
            with self.subTest(section=section):
                self.assertEqual(resolve_tensorrt_plugin_libraries(OmegaConf.create(section)), ())

    def test_refuses_a_value_that_is_not_a_list_of_paths(self) -> None:
        """Test that a value other than a list of strings is refused, naming the key.

        Input: a bare path, true, false, 0, a mapping, and lists holding a number, a boolean
            and null.
        Expected: ValueError naming ``deploy.tensorrt.plugin_libraries`` for each.
        Check: the error message of each value.
        """
        core = self.library("core.so")
        for value in (core, True, False, 0, {"core": core}, [1], [True], [None]):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    ValueError, r"deploy\.tensorrt\.plugin_libraries must be a list"
                ),
            ):
                resolve_tensorrt_plugin_libraries(OmegaConf.create({"plugin_libraries": value}))

    def test_refuses_a_path_that_is_not_a_file(self) -> None:
        """Test that a missing library, a directory and an empty path are refused, naming the path.

        Input: sections listing a file that was never built, a directory and an empty string.
        Expected: FileNotFoundError naming the listed path.
        Check: the error messages.
        """
        for path in (self.library("missing.so"), str(self.directory), ""):
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(FileNotFoundError, rf"not found: {re.escape(path)} "),
            ):
                resolve_tensorrt_plugin_libraries(OmegaConf.create({"plugin_libraries": [path]}))


class TestLoadTensorrtPluginLibrary(_PluginLibrariesTestCase):
    """Unit tests for _load_plugin_library."""

    def test_loads_a_file_once_in_its_own_symbol_scope_whatever_its_spelling(self) -> None:
        """Test that a library is loaded once, by its resolved path, with ``RTLD_LOCAL``.

        Input: a library given by its path, by a path through ``..`` and through a symlink.
        Expected: one load, of the resolved path, in a local symbol scope.
        Check: the paths and modes the fake loader recorded.
        """
        link = self.directory / "link.so"
        link.symlink_to(self.directory / "core.so")

        for spelling in (self.library("core.so"), self.library("nested/../core.so"), str(link)):
            _load_plugin_library(spelling)

        self.assertEqual(self.loader.paths, [self.library("core.so")])
        self.assertEqual(self.loader.modes, [ctypes.RTLD_LOCAL])

    def test_refuses_a_missing_file_before_the_dynamic_loader_runs(self) -> None:
        """Test that a missing library given to the loader is refused and nothing is loaded.

        Input: the path of a library that was never built, given directly, as a runner gets it.
        Expected: FileNotFoundError naming the path; nothing loaded.
        Check: the error message and the recorded loads.
        """
        missing = self.library("missing.so")

        with self.assertRaisesRegex(FileNotFoundError, rf"not found: {re.escape(missing)} "):
            _load_plugin_library(missing)

        self.assertEqual(self.loader.paths, [])

    def test_does_not_remember_a_library_that_failed_to_load(self) -> None:
        """Test that a load error names the library and a later load tries again.

        Input: a library whose first load fails in the dynamic loader, loaded twice.
        Expected: OSError naming the library, raised from the loader's error; the second
            load calls the loader again and succeeds.
        Check: the error message and cause, and the recorded loads.
        """
        self.loader.failing_once.add("core.so")

        with self.assertRaisesRegex(
            OSError, r"Cannot load the TensorRT plugin library .*/core\.so: dependency\.so"
        ) as raised:
            _load_plugin_library(self.library("core.so"))
        self.assertIsInstance(raised.exception.__cause__, OSError)
        _load_plugin_library(self.library("core.so"))

        self.assertEqual(self.events, ["load core.so", "load core.so"])


class TestRegisterTensorrtPlugins(_PluginLibrariesTestCase):
    """Unit tests for register_tensorrt_plugins."""

    def test_loads_each_library_once_before_the_builtin_plugins_with_one_logger(self) -> None:
        """Test that the libraries load once, in order, before the built-in plugins register.

        Input: two calls with ``core.so`` and ``sparse.so``, as a builder and a runner make them.
        Expected: each library loaded once, in order, before the built-in plugins, which
            each call registers with the logger both calls return.
        Check: the recorded order, and the logger of the registrations and of the two calls.
        """
        libraries = [self.library("core.so"), self.library("sparse.so")]

        first = register_tensorrt_plugins(libraries)
        second = register_tensorrt_plugins(libraries)

        self.assertEqual(
            self.events,
            [
                "load core.so",
                "load sparse.so",
                "register the built-in plugins",
                "register the built-in plugins",
            ],
        )
        self.assertIs(first, second)
        self.assertEqual(self.tensorrt.builtin_loggers, [first, first])

    def test_registers_the_builtin_plugins_without_a_library(self) -> None:
        """Test that a call without libraries still registers TensorRT's built-in plugins.

        Input: a call with no library, as a build with the default empty list makes it.
        Expected: nothing loaded; the built-in plugins registered with the returned logger.
        Check: the recorded events and the logger of the registration.
        """
        returned = register_tensorrt_plugins(())

        self.assertEqual(self.events, ["register the built-in plugins"])
        self.assertEqual(self.tensorrt.builtin_loggers, [returned])


if __name__ == "__main__":
    unittest.main()
