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

"""The TensorRT plugin libraries a deploy config lists, and TensorRT's built-in plugins."""

from __future__ import annotations

import ctypes
import functools
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from omegaconf import DictConfig
from pydantic import StringConstraints, TypeAdapter, ValidationError

if TYPE_CHECKING:
    import tensorrt as trt

logger = logging.getLogger(__name__)

#: The config key that lists the plugin libraries.
PLUGIN_LIBRARIES_KEY = "deploy.tensorrt.plugin_libraries"

_PLUGIN_LIBRARIES = TypeAdapter(tuple[Annotated[str, StringConstraints(min_length=1)], ...] | None)

#: The plugin libraries loaded into this process, by resolved path.
_LOADED_PLUGIN_LIBRARIES: set[Path] = set()


def resolve_tensorrt_plugin_libraries(tensorrt_cfg: DictConfig) -> tuple[str, ...]:
    """Return the plugin libraries a ``deploy.tensorrt`` section lists, each checked to be a file.

    Args:
        tensorrt_cfg: The ``deploy.tensorrt`` section.

    Returns:
        The paths as listed, in order; empty when ``plugin_libraries`` is missing, null or empty.

    Raises:
        ValueError: If ``plugin_libraries`` is not a list of non-empty strings.
        FileNotFoundError: If a listed path is not a file.
    """
    value = tensorrt_cfg.get("plugin_libraries")
    try:
        libraries = _PLUGIN_LIBRARIES.validate_python(value) or ()
    except ValidationError as error:
        raise ValueError(
            f"{PLUGIN_LIBRARIES_KEY} must be a list of library paths, got {value!r}."
        ) from error
    for library in libraries:
        try:
            _library_file(library)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"{error} It is listed in {PLUGIN_LIBRARIES_KEY}.") from None
    return libraries


def register_tensorrt_plugins(libraries: Sequence[str]) -> trt.Logger:
    """Load plugin libraries, in order, then register TensorRT's built-in plugins once per process.

    Args:
        libraries: Paths of the plugin libraries.

    Returns:
        The process's TensorRT logger, for the builders and runtimes that use the plugins.

    Raises:
        FileNotFoundError: If a library is not a file.
        OSError: If a library cannot be loaded.
    """
    for library in libraries:
        load_tensorrt_plugin_library(library)
    _register_builtin_plugins()
    return _tensorrt_logger()


def load_tensorrt_plugin_library(library: str) -> None:
    """Load one plugin library into the process, once per file, in its own symbol scope.

    Args:
        library: Path of the library, absolute or relative to the working directory.

    Raises:
        FileNotFoundError: If the path is not a file.
        OSError: If the dynamic loader cannot load the library or a library it depends on.
    """
    path = _library_file(library)
    if path in _LOADED_PLUGIN_LIBRARIES:
        return
    try:
        # RTLD_GLOBAL lets the C++ spconv it links replace symbols of the spconv Python package.
        ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    except OSError as error:
        raise OSError(
            f"Cannot load the TensorRT plugin library {path}: {error}. The libraries it depends "
            "on are looked up through the search path recorded in it, LD_LIBRARY_PATH and the "
            "ld.so cache."
        ) from error
    _LOADED_PLUGIN_LIBRARIES.add(path)
    logger.info("Loaded TensorRT plugin library %s", path)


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


@functools.cache
def _tensorrt_logger() -> trt.Logger:
    """Return the process's TensorRT logger.

    Returns:
        The logger, kept for the life of the process.
    """
    import tensorrt as trt  # noqa: PLC0415

    # TensorRT keeps a raw pointer to it in the plugins, builders and runtimes given it.
    return trt.Logger(trt.Logger.WARNING)


@functools.cache
def _register_builtin_plugins() -> None:
    """Register TensorRT's built-in plugins, once per process, with the process's logger."""
    import tensorrt as trt  # noqa: PLC0415

    trt.init_libnvinfer_plugins(_tensorrt_logger(), "")
