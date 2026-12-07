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


class _FakeCreator:
    """A creator in the plugin registry: the name, version and namespace that identify it."""

    def __init__(self, name: str, version: str, namespace: str) -> None:
        self.name = name
        self.plugin_version = version
        self.plugin_namespace = namespace


class _FakeRegistry:
    """``tensorrt.IPluginRegistry``: the first creator of a name, version and namespace stays."""

    def __init__(self) -> None:
        self.all_creators: list[_FakeCreator] = []

    def register(self, names: Sequence[str], version: str, namespace: str) -> None:
        """Register one creator per name, except the names the version and namespace have.

        Args:
            names: The plugin names.
            version: The plugin version of each.
            namespace: The plugin namespace of each.
        """
        registered = {
            creator.name
            for creator in self.all_creators
            if (creator.plugin_version, creator.plugin_namespace) == (version, namespace)
        }
        self.all_creators.extend(
            _FakeCreator(name, version, namespace) for name in names if name not in registered
        )


class _FakeTensorRT:
    """The parts of the ``tensorrt`` module the registration calls, recording the built-ins."""

    def __init__(self, events: list[str]) -> None:
        self.registry = _FakeRegistry()
        self.builtin_loggers: list[trt.Logger] = []
        self._events = events

    def get_plugin_registry(self) -> _FakeRegistry:
        """Return the process's plugin registry.

        Returns:
            The fake registry.
        """
        return self.registry

    def init_libnvinfer_plugins(self, logger: trt.Logger, namespace: str) -> None:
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
        """Write the creator count.

        Args:
            count: Where the count is written.
        """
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
        self._registry.register(library.creators, "1", "")
        return library


class _PluginLibrariesTestCase(unittest.TestCase):
    """Plugin library files in a temporary directory, loaded through fake ``tensorrt`` and CDLL.

    ``core.so`` and ``sparse.so`` provide creators of their own; ``other_sparse.so`` provides
    the two of ``sparse.so`` and one more; ``empty.so`` provides none; ``bare.so`` registers
    nothing and exports no ``getCreators``.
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
            "empty.so": _FakePluginLibrary([], True),
            "bare.so": _FakePluginLibrary([], False),
        }
        for name in libraries:
            (self.directory / name).touch()
        self.loader = _FakeLibraryLoader(self.tensorrt.registry, libraries, self.events)
        for patcher in (
            patch.object(tensorrt_plugins, "trt", self.tensorrt),
            patch.object(tensorrt_plugins.ctypes, "CDLL", self.loader),
            patch.object(tensorrt_plugins, "_LOADED_PLUGIN_LIBRARIES", set()),
            patch.object(tensorrt_plugins, "_REFUSED_PLUGIN_LIBRARIES", {}),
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

    def test_refuses_a_library_whose_creators_a_library_loaded_before_registered(self) -> None:
        """Test that a library registering fewer creators than it provides is refused for good.

        Input: ``core.so`` and ``sparse.so``, then ``other_sparse.so``, which provides the two
            creators of ``sparse.so`` and one more, loaded twice.
        Expected: the first two load; ``other_sparse.so`` raises ValueError naming it, its
            three creators, the one it registered, the libraries loaded before it and the
            restart; the second load raises the same error without loading it again.
        Check: the two error messages and the recorded loads.
        """
        _load_plugin_library(self.library("core.so"))
        _load_plugin_library(self.library("sparse.so"))
        other = re.escape(self.library("other_sparse.so"))
        earlier = re.escape(f"({self.library('core.so')}, {self.library('sparse.so')})")

        with self.assertRaisesRegex(
            ValueError,
            rf"{other} provides 3 plugin creators but registered 1 \(SubMConv\).*{earlier}"
            r".*restart the process",
        ) as first:
            _load_plugin_library(self.library("other_sparse.so"))
        with self.assertRaises(ValueError) as second:
            _load_plugin_library(self.library("other_sparse.so"))

        self.assertEqual(str(second.exception), str(first.exception))
        self.assertEqual(self.events, ["load core.so", "load sparse.so", "load other_sparse.so"])

    def test_refuses_a_library_whose_creators_were_registered_outside_the_list(self) -> None:
        """Test that creators registered by no listed library still refuse the library.

        Input: the two creators of ``sparse.so`` registered directly in the registry, then
            ``sparse.so``.
        Expected: ValueError saying it registered none of its two creators, with no library
            loaded before it.
        Check: the error message.
        """
        self.tensorrt.registry.register(["GetIndicePairsImplicitGemm", "ImplicitGemm"], "1", "")

        with self.assertRaisesRegex(
            ValueError,
            r"provides 2 plugin creators but registered 0 \(none\).*earlier list \(none\)",
        ):
            _load_plugin_library(self.library("sparse.so"))

    def test_loads_a_library_next_to_another_version_or_namespace_of_its_plugin(self) -> None:
        """Test that the same name under another version or namespace does not refuse a library.

        Input: ``ImplicitGemm`` registered directly with version 2, and with version 1 in the
            namespace ``other``, then ``sparse.so``, whose creators are version 1 without a
            namespace.
        Expected: no error; the registry holds the three ``ImplicitGemm`` creators.
        Check: the versions and namespaces of ``ImplicitGemm`` in the registry.
        """
        self.tensorrt.registry.register(["ImplicitGemm"], "2", "")
        self.tensorrt.registry.register(["ImplicitGemm"], "1", "other")

        _load_plugin_library(self.library("sparse.so"))

        self.assertEqual(
            [
                (creator.plugin_version, creator.plugin_namespace)
                for creator in self.tensorrt.registry.all_creators
                if creator.name == "ImplicitGemm"
            ],
            [("2", ""), ("1", "other"), ("1", "")],
        )

    def test_logs_the_plugins_each_library_registered(self) -> None:
        """Test that each load logs the library with the plugins it registered.

        Input: ``core.so``, then ``empty.so``, which provides no creator.
        Expected: one info record per library: the two plugins of ``core.so`` by name, and
            ``no creators`` for ``empty.so``.
        Check: the logged records.
        """
        with self.assertLogs(tensorrt_plugins.logger, "INFO") as logged:
            _load_plugin_library(self.library("core.so"))
            _load_plugin_library(self.library("empty.so"))

        self.assertEqual(len(logged.output), 2)
        self.assertRegex(logged.output[0], r"core\.so: Argsort, SegmentCSR$")
        self.assertRegex(logged.output[1], r"empty\.so: no creators$")

    def test_loads_a_library_without_get_creators_once_with_a_warning(self) -> None:
        """Test that a library without ``getCreators`` loads unchecked, and a warning says so.

        Input: ``bare.so``, which registers nothing and does not export ``getCreators``, loaded
            twice.
        Expected: no error, one load, one warning naming the library.
        Check: the recorded loads and the logged warning.
        """
        with self.assertLogs(tensorrt_plugins.logger, "WARNING") as logged:
            _load_plugin_library(self.library("bare.so"))
            _load_plugin_library(self.library("bare.so"))

        self.assertEqual(self.events, ["load bare.so"])
        self.assertEqual(len(logged.output), 1)
        self.assertRegex(logged.output[0], r"bare\.so does not export getCreators")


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

    def test_refuses_a_library_whose_creators_an_earlier_call_registered(self) -> None:
        """Test that a list without a repeat is refused after a call that registered its plugins.

        Input: a call with ``core.so`` and ``sparse.so``, then a call with ``core.so`` and
            ``other_sparse.so``.
        Expected: the second call raises ValueError naming ``other_sparse.so`` and, among the
            libraries of an earlier list, ``sparse.so``; it does not register the built-ins.
        Check: the error message and the recorded order.
        """
        register_tensorrt_plugins([self.library("core.so"), self.library("sparse.so")])

        with self.assertRaisesRegex(
            ValueError,
            rf"{re.escape(self.library('other_sparse.so'))} provides 3 .*"
            rf"this or an earlier list \(.*{re.escape(self.library('sparse.so'))}\)",
        ):
            register_tensorrt_plugins([self.library("core.so"), self.library("other_sparse.so")])

        self.assertEqual(
            self.events,
            [
                "load core.so",
                "load sparse.so",
                "register the built-in plugins",
                "load other_sparse.so",
            ],
        )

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
