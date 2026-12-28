# Copyright 2025 TIER IV, Inc.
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

"""MLflow helper functions used by the CLI."""

import logging
import socket
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def build_backend_uri(db_path: Path, *, create_parent: bool = False) -> str:
    """Convert a SQLite database path into an MLflow backend URI.

    Args:
        db_path: Path to the SQLite database file.
        create_parent: Whether to create the parent directory when missing.

    Returns:
        MLflow backend URI string.
    """
    resolved = db_path if db_path.is_absolute() else (Path.cwd() / db_path)
    if create_parent:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{resolved}"


def resolve_db_path(db_path: str) -> Path:
    """Resolve the global MLflow DB path.

    Args:
        db_path: User-provided database path.

    Returns:
        Absolute path to the MLflow SQLite database.
    """
    resolved = Path(db_path)
    return resolved if resolved.is_absolute() else (Path.cwd() / resolved)


def is_port_free(host: str, port: int) -> bool:
    """Return whether a TCP port is available.

    Args:
        host: Host interface to test.
        port: TCP port number.

    Returns:
        ``True`` when the port is available.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def resolve_port(host: str, port: int) -> int:
    """Validate that the requested port is available.

    Args:
        host: Host interface to bind.
        port: Requested TCP port.

    Returns:
        Requested port when it is free.
    """
    if not is_port_free(host, port):
        raise RuntimeError(f"Port {port} is occupied. Try a different port with --port option.")
    return port


def launch_mlflow_ui(host: str, port: int, backend_uri: str) -> None:
    """Run MLflow UI against the given backend store.

    Args:
        host: Host interface used by the MLflow UI server.
        port: TCP port used by the MLflow UI server.
        backend_uri: MLflow backend store URI.
    """
    resolved_port = resolve_port(host, port)
    logger.info(f"Backend store: {backend_uri}")
    logger.info(f"Starting MLflow UI on port {resolved_port} ...")
    subprocess.run(
        [
            "mlflow",
            "ui",
            "--backend-store-uri",
            backend_uri,
            "--host",
            host,
            "--port",
            str(resolved_port),
        ],
        check=True,
    )


def run_mlflow_ui(
    host: str,
    port: int,
    db_path: str,
) -> None:
    """Run MLflow UI for the global tracking store.

    Args:
        host: Host interface used by the MLflow UI server.
        port: TCP port used by the MLflow UI server.
        db_path: Path to the SQLite backend store.
    """
    resolved_db_path = resolve_db_path(db_path)
    if not resolved_db_path.exists():
        logger.info(
            "MLflow database does not exist at '%s'. A new SQLite store will be created.",
            resolved_db_path,
        )
    backend_uri = build_backend_uri(resolved_db_path, create_parent=True)
    launch_mlflow_ui(host, port, backend_uri)
