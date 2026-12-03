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

from collections.abc import Mapping, Sequence
import ctypes
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf

from autoware_ml.utils import tensorrt_plugins
from autoware_ml.utils.tensorrt_plugins import (
    load_tensorrt_plugin_library,
    register_tensorrt_plugins,
    resolve_tensorrt_plugin_libraries,
)


class _FakeCreator:
    """A creator in the plugin registry: the name, version and namespace that identify it."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.plugin_version = "1"
        self.plugin_namespace = ""


class _FakeRegistry:
    """``tensorrt.IPluginRegistry``: its creators; a name already registered stays as it is."""

    def __init__(self) -> None:
        self.all_creators: list[_FakeCreator] = []

    def register(self, names: Sequence[str]) -> None:
        registered = {creator.name for creator in self.all_creators}
        self.all_creators.extend(_FakeCreator(name) for name in names if name not in registered)


class _FakeLogger:
    """``tensorrt.Logger``: its severity constant and constructor."""

    WARNING = 0

    def __init__(self, severity: int) -> None:
        self.severity = severity


class _FakeTensorRT:
    """The parts of the ``tensorrt`` module the registration calls, recording the built-ins."""

    Logger = _FakeLogger

    def __init__(self, events: list[str]) -> None:
        self.registry = _FakeRegistry()
        self.builtin_loggers: list[_FakeLogger] = []
        self._events = events

    def get_plugin_registry(self) -> _FakeRegistry:
        return self.registry

    def init_libnvinfer_plugins(self, logger: _FakeLogger, namespace: str) -> None:
        del namespace
        self.builtin_loggers.append(logger)
        self._events.append("register the built-in plugins")


class _FakeGetCreators:
    """A library's ``getCreators`` as ctypes exposes it: it writes the creator count."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.restype: type | None = None
        self.argtypes: list[type] | None = None

    def __call__(self, count: ctypes._Pointer[ctypes.c_int32]) -> None:
        count.contents.value = self.count


class _FakePluginLibrary:
    """A plugin library: the creators it registers as it loads, and ``getCreators`` if exported."""

    def __init__(self, creators: Sequence[str], exports_get_creators: bool) -> None:
        self.creators = creators
        if exports_get_creators:
            self.getCreators = _FakeGetCreators(len(creators))  # noqa: N815


class _FakeLibraryLoader:
    """``ctypes.CDLL``: records each load; the library registers its creators as it loads."""

    def __init__(
        self,
        registry: _FakeRegistry,
        libraries: Mapping[str, _FakePluginLibrary],
        events: list[str],
    ) -> None:
        self._registry = registry
        self._libraries = libraries
        self._events = events
        self.paths: list[str] = []
        self.modes: list[int] = []
        self.failing_once: set[str] = set()

    def __call__(self, path: str, mode: int) -> _FakePluginLibrary:
        name = Path(path).name
        self.paths.append(path)
        self.modes.append(mode)
        self._events.append(f"load {name}")
        if name in self.failing_once:
            self.failing_once.discard(name)
            raise OSError("dependency.so: cannot open shared object file")
        library = self._libraries[name]
        self._registry.register(library.creators)
        return library


class _PluginLibrariesTestCase(unittest.TestCase):
    """Plugin library files in a temporary directory, loaded through fake ``tensorrt`` and CDLL.

    ``core.so`` and ``sparse.so`` provide creators of their own; ``other_sparse.so`` provides
    the two of ``sparse.so`` and one more; ``bare.so`` registers nothing and exports no
    ``getCreators``.
    """

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name).resolve()
        self.events: list[str] = []
        self.tensorrt = _FakeTensorRT(self.events)
        libraries = {
            "core.so": _FakePluginLibrary(["SegmentCSR", "Argsort"], True),
            "sparse.so": _FakePluginLibrary(["GetIndicePairsImplicitGemm", "ImplicitGemm"], True),
            "other_sparse.so": _FakePluginLibrary(
                ["GetIndicePairsImplicitGemm", "ImplicitGemm", "SubMConv"], True
            ),
            "bare.so": _FakePluginLibrary([], False),
        }
        for name in libraries:
            (self.directory / name).touch()
        self.loader = _FakeLibraryLoader(self.tensorrt.registry, libraries, self.events)
        for patcher in (
            patch.dict(sys.modules, {"tensorrt": self.tensorrt}),
            patch.object(tensorrt_plugins.ctypes, "CDLL", self.loader),
            patch.object(tensorrt_plugins, "_LOADED_PLUGIN_LIBRARIES", set()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        for cached in (
            tensorrt_plugins._tensorrt_logger,
            tensorrt_plugins._register_builtin_plugins,
        ):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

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
        """Test that a value other than a list of non-empty strings is refused, naming the key.

        Input: a bare path, true, false, 0, a mapping, and lists holding an empty string, a
            number and a boolean.
        Expected: ValueError naming ``deploy.tensorrt.plugin_libraries`` for each.
        Check: the error message of each value.
        """
        core = self.library("core.so")
        for value in (core, True, False, 0, {"core": core}, [""], [1], [True]):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    ValueError, r"deploy\.tensorrt\.plugin_libraries must be a list"
                ),
            ):
                resolve_tensorrt_plugin_libraries(OmegaConf.create({"plugin_libraries": value}))

    def test_refuses_a_path_that_is_not_a_file(self) -> None:
        """Test that a missing library and a directory are refused, naming the path and the key.

        Input: a section listing a file that was never built, then one listing a directory.
        Expected: FileNotFoundError naming the listed path and the key.
        Check: the error messages.
        """
        for path in (self.library("missing.so"), str(self.directory)):
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(
                    FileNotFoundError,
                    rf"not found: {re.escape(path)} .*deploy\.tensorrt\.plugin_libraries",
                ),
            ):
                resolve_tensorrt_plugin_libraries(OmegaConf.create({"plugin_libraries": [path]}))


class TestLoadTensorrtPluginLibrary(_PluginLibrariesTestCase):
    """Unit tests for load_tensorrt_plugin_library."""

    def test_loads_a_file_once_in_its_own_symbol_scope_whatever_its_spelling(self) -> None:
        """Test that a library is loaded once, by its resolved path, with ``RTLD_LOCAL``.

        Input: a library given by its path, by a path through ``..`` and through a symlink.
        Expected: one load, of the resolved path, in a local symbol scope.
        Check: the paths and modes the fake loader recorded.
        """
        link = self.directory / "link.so"
        link.symlink_to(self.directory / "core.so")

        for spelling in (self.library("core.so"), self.library("nested/../core.so"), str(link)):
            load_tensorrt_plugin_library(spelling)

        self.assertEqual(self.loader.paths, [self.library("core.so")])
        self.assertEqual(self.loader.modes, [ctypes.RTLD_LOCAL])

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
            load_tensorrt_plugin_library(self.library("core.so"))
        self.assertIsInstance(raised.exception.__cause__, OSError)
        load_tensorrt_plugin_library(self.library("core.so"))

        self.assertEqual(self.events, ["load core.so", "load core.so"])

    def test_refuses_a_library_whose_creators_a_library_loaded_before_registered(self) -> None:
        """Test that a library registering fewer creators than it provides is refused, each time.

        Input: ``core.so`` and ``sparse.so``, then ``other_sparse.so``, which provides the two
            creators of ``sparse.so`` and one more, loaded twice.
        Expected: the first two load; ``other_sparse.so`` raises ValueError naming it, its
            three creators, the one it registered and the libraries loaded before it, and
            raises again on the second load, having registered none.
        Check: the two error messages.
        """
        load_tensorrt_plugin_library(self.library("core.so"))
        load_tensorrt_plugin_library(self.library("sparse.so"))
        other = re.escape(self.library("other_sparse.so"))
        earlier = re.escape(f"({self.library('core.so')}, {self.library('sparse.so')})")

        with self.assertRaisesRegex(
            ValueError,
            rf"{other} provides 3 plugin creators but registered 1 \(SubMConv\).*{earlier}",
        ):
            load_tensorrt_plugin_library(self.library("other_sparse.so"))
        with self.assertRaisesRegex(ValueError, rf"{other} provides 3 .* registered 0 \(none\)"):
            load_tensorrt_plugin_library(self.library("other_sparse.so"))

    def test_loads_a_library_without_a_creator_entry_point_once(self) -> None:
        """Test that a library exporting no creator entry point is loaded without the count check.

        Input: ``bare.so``, which registers nothing and exports neither ``getCreators`` nor
            ``getPluginCreators``, loaded twice.
        Expected: no error, one load.
        Check: the recorded loads.
        """
        load_tensorrt_plugin_library(self.library("bare.so"))
        load_tensorrt_plugin_library(self.library("bare.so"))

        self.assertEqual(self.events, ["load bare.so"])


class TestRegisterTensorrtPlugins(_PluginLibrariesTestCase):
    """Unit tests for register_tensorrt_plugins."""

    def test_loads_the_libraries_then_the_builtin_plugins_once_per_process(self) -> None:
        """Test that the libraries load in order before the built-in plugins, all once.

        Input: two calls with ``core.so`` and ``sparse.so``, as a builder and a runner make them.
        Expected: each library loaded once, in order, then the built-in plugins registered
            once, with the logger both calls return.
        Check: the recorded order, and the logger of the registration and of the two calls.
        """
        libraries = [self.library("core.so"), self.library("sparse.so")]

        first = register_tensorrt_plugins(libraries)
        second = register_tensorrt_plugins(libraries)

        self.assertEqual(
            self.events, ["load core.so", "load sparse.so", "register the built-in plugins"]
        )
        self.assertIs(first, second)
        self.assertEqual(self.tensorrt.builtin_loggers, [first])


if __name__ == "__main__":
    unittest.main()
