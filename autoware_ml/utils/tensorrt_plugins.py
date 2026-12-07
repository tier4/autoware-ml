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

"""The TensorRT plugin libraries a deploy config lists, and TensorRT's built-in plugins.

A library is refused when its plugin creators are already registered in the process.
"""

from __future__ import annotations

import ctypes
import logging
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig
from pydantic import TypeAdapter, ValidationError
import tensorrt as trt

logger = logging.getLogger(__name__)

#: The config key that lists the plugin libraries.
_PLUGIN_LIBRARIES_KEY = "deploy.tensorrt.plugin_libraries"

_PLUGIN_LIBRARIES_ADAPTER = TypeAdapter(tuple[str, ...] | None)

#: The process's TensorRT logger. TensorRT keeps a raw pointer to it in the plugins, builders
#: and runtimes given it.
_TENSORRT_LOGGER = trt.Logger(trt.Logger.WARNING)

#: The plugin libraries loaded into this process, by resolved path.
_LOADED_PLUGIN_LIBRARIES: set[Path] = set()

#: The error of each plugin library refused in this process, by resolved path. A library
#: registers its creators only the first time the process loads it.
_REFUSED_PLUGIN_LIBRARIES: dict[Path, str] = {}


def resolve_tensorrt_plugin_libraries(tensorrt_cfg: DictConfig) -> tuple[str, ...]:
    """Return the plugin libraries a ``deploy.tensorrt`` section lists, each checked to be a file.

    Args:
        tensorrt_cfg: The ``deploy.tensorrt`` section.

    Returns:
        The paths as listed, in order; empty when ``plugin_libraries`` is missing, null or empty.

    Raises:
        ValueError: If ``plugin_libraries`` is not a list of strings.
        FileNotFoundError: If a listed path is not a file.
    """
    value = tensorrt_cfg.get("plugin_libraries")
    try:
        libraries = _PLUGIN_LIBRARIES_ADAPTER.validate_python(value) or ()
    except ValidationError as error:
        raise ValueError(
            f"{_PLUGIN_LIBRARIES_KEY} must be a list of library paths, got {value!r}."
        ) from error
    for library in libraries:
        _library_file(library)
    return libraries


def register_tensorrt_plugins(libraries: Sequence[str]) -> trt.Logger:
    """Load plugin libraries, in order, then register TensorRT's built-in plugins.

    Args:
        libraries: Paths of the plugin libraries.

    Returns:
        The process's TensorRT logger, for the builders and runtimes that use the plugins.

    Raises:
        FileNotFoundError: If a library is not a file.
        OSError: If a library cannot be loaded.
        ValueError: If a library's creators were already registered in the process.
    """
    for library in libraries:
        _load_plugin_library(library)
    trt.init_libnvinfer_plugins(_TENSORRT_LOGGER, "")
    return _TENSORRT_LOGGER


def _load_plugin_library(library: str) -> None:
    """Load one plugin library into the process, once per file, in its own symbol scope.

    Args:
        library: Path of the library, absolute or relative to the working directory.

    Raises:
        FileNotFoundError: If the path is not a file.
        OSError: If the dynamic loader cannot load the library or a library it depends on.
        ValueError: If the library registered fewer creators than it provides, now or when the
            process first loaded it.
    """
    path = _library_file(library)
    if path in _LOADED_PLUGIN_LIBRARIES:
        return
    if path in _REFUSED_PLUGIN_LIBRARIES:
        raise ValueError(_REFUSED_PLUGIN_LIBRARIES[path])
    registry = trt.get_plugin_registry()
    before = _registered_creators(registry)
    try:
        # RTLD_LOCAL keeps the libraries a plugin links out of the global symbol scope, where
        # they would replace same-named symbols of Python packages (the C++ spconv breaks
        # `import spconv`).
        handle = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    except OSError as error:
        raise OSError(
            f"Cannot load the TensorRT plugin library {path}: {error}. The libraries it depends "
            "on are looked up through the search path recorded in it, LD_LIBRARY_PATH and the "
            "ld.so cache."
        ) from error
    registered = sorted(name for name, _, _ in _registered_creators(registry) - before)
    provided = _provided_creator_count(handle)
    if provided is None:
        logger.warning(
            "The TensorRT plugin library %s does not export getCreators: its plugins are not "
            "checked against the ones already registered.",
            path,
        )
    elif len(registered) < provided:
        _REFUSED_PLUGIN_LIBRARIES[path] = _refusal(path, provided, registered)
        raise ValueError(_REFUSED_PLUGIN_LIBRARIES[path])
    _LOADED_PLUGIN_LIBRARIES.add(path)
    logger.info(
        "Loaded TensorRT plugin library %s: %s", path, ", ".join(registered) or "no creators"
    )


def _refusal(path: Path, provided: int, registered: Sequence[str]) -> str:
    """Return the error of a library that registered fewer creators than it provides.

    Args:
        path: The resolved path of the library.
        provided: How many creators its ``getCreators`` reports.
        registered: The names of the creators it registered.

    Returns:
        The message, naming the library, both counts and the libraries loaded before it.
    """
    loaded = ", ".join(str(earlier) for earlier in sorted(_LOADED_PLUGIN_LIBRARIES))
    return (
        f"The TensorRT plugin library {path} provides {provided} plugin creators but "
        f"registered {len(registered)} ({', '.join(registered) or 'none'}). TensorRT keeps "
        "the first creator a process registers for a name, version and namespace. The "
        f"others were registered before it, by a library of this or an earlier list "
        f"({loaded or 'none'}) or outside {_PLUGIN_LIBRARIES_KEY}; or the library does not "
        "register its creators as it loads. Let one library provide each plugin, and "
        "restart the process: the library cannot register again in this one."
    )


def _library_file(library: str) -> Path:
    """Return the resolved path of a plugin library.

    Args:
        library: Path of the library, absolute or relative to the working directory.

    Returns:
        The resolved path.

    Raises:
        FileNotFoundError: If the path is not a file.
    """
    # The dynamic loader looks a bare file name up in its directories, not the working one.
    path = Path(library).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"TensorRT plugin library not found: {library} (resolved to {path})."
        )
    return path


def _registered_creators(registry: trt.IPluginRegistry) -> set[tuple[str, str, str]]:
    """Return the name, version and namespace of every creator in the plugin registry.

    Args:
        registry: The process's plugin registry.

    Returns:
        One tuple per registered creator.
    """
    return {
        (creator.name, creator.plugin_version, creator.plugin_namespace)
        for creator in registry.all_creators
    }


def _provided_creator_count(handle: ctypes.CDLL) -> int | None:
    """Return how many creators a loaded plugin library provides.

    Args:
        handle: The loaded library.

    Returns:
        The count its ``getCreators`` reports, or ``None`` if neither it nor a library it
        links exports the function.
    """
    get_creators = getattr(handle, "getCreators", None)
    if get_creators is None:
        return None
    get_creators.restype = ctypes.c_void_p
    get_creators.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    count = ctypes.c_int32(0)
    get_creators(ctypes.pointer(count))
    return count.value
