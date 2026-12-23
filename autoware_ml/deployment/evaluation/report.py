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

"""The result of scoring an export on one backend, and its reports.

Lightning logs a metric as ``{split}/{prefix}/{metric}``. An export is scored twice on one
split, with its graphs in PyTorch and on TensorRT, so the names carry the backend:
``{split}/{backend}/{prefix}/{metric}``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import json
import logging
import math
from pathlib import Path

from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.report import MetricKey, MetricReport

logger = logging.getLogger(__name__)

#: The file :func:`write_results_json` writes the results of every backend to.
RESULTS_FILE_NAME = "evaluation.json"


class EvaluationBackend(StrEnum):
    """What runs the graphs of the deployed function when an export is scored.

    Attributes:
        DEPLOYED_TORCH: The modules of the graphs, in PyTorch. Not the model's ``forward()``.
        TENSORRT: The engines built from the graphs.
    """

    DEPLOYED_TORCH = "deployed_torch"
    TENSORRT = "tensorrt"


@dataclass(frozen=True)
class EvaluationResult:
    """The metrics of the deployed function on one backend.

    Attributes:
        backend: What ran the deployed function.
        split: The evaluated split.
        num_samples: Number of evaluated samples.
        metrics: The value of every metric, keyed as the suites report it.
        headline_keys: The keys of ``metrics`` that :func:`log_comparison` shows.
    """

    backend: EvaluationBackend
    split: EvalStage
    num_samples: int
    metrics: MetricReport
    headline_keys: tuple[MetricKey, ...]

    def log_dict(self) -> dict[str, float]:
        """Give every metric under its log name, ``{split}/{backend}/{prefix}/{metric}``.

        Returns:
            Log name to value.

        Raises:
            ValueError: When two metric keys render to one log name.
        """
        return self.metrics.to_log_dict(f"{self.split.value}/{self.backend.value}")


def headline_keys(report: MetricReport, suites: Iterable[MetricSuite]) -> tuple[MetricKey, ...]:
    """Give the keys of a report that report a headline metric of their suite.

    A headline name covers its value in every range window, filter slice and view.

    Args:
        report: The values of the suites, each under its prefix.
        suites: The suites, with the headline names they declare.

    Returns:
        The keys, in report order.
    """
    headlines = {(suite.prefix, name) for suite in suites for name in suite.headline_metrics}
    return tuple(key for key in report.metric_names() if (key.prefix, key.name) in headlines)


def flatten_results(results: Sequence[EvaluationResult]) -> dict[str, float]:
    """Give every metric of every backend under its log name.

    Args:
        results: The results of the evaluated backends.

    Returns:
        ``{split}/{backend}/{prefix}/{metric}`` to value.

    Raises:
        ValueError: When two metric keys render to one log name, or two results give one log
            name, as two results of one backend and split do.
    """
    flat: dict[str, float] = {}
    for result in results:
        entries = result.log_dict()
        duplicates = flat.keys() & entries.keys()
        if duplicates:
            raise ValueError(
                f"A second result of backend {result.backend.value!r} (split "
                f"{result.split.value!r}) repeats {len(duplicates)} log name(s), such as "
                f"{min(duplicates)!r}. Give each backend one result per split."
            )
        flat.update(entries)
    return flat


def log_comparison(results: Sequence[EvaluationResult]) -> None:
    """Log the headline metrics of the backends side by side, in report order.

    A metric without a value on any backend, as a filter or a range without ground truth
    reports, is left out.

    Args:
        results: The results of the evaluated backends on one split, one column each; at
            least one.

    Raises:
        ValueError: When there is no result.
        KeyError: When a headline key of one result is not a metric of another one.
    """
    if not results:
        raise ValueError("A comparison needs at least one result, got none.")
    rows = [("metric", "".join(f"{result.backend.value:>16}" for result in results))]
    for key in dict.fromkeys(key for result in results for key in result.headline_keys):
        values = [result.metrics.metric_value(key) for result in results]
        if any(math.isfinite(value) for value in values):
            rows.append((str(key), "".join(f"{value:>16.4f}" for value in values)))
    width = max(len(name) for name, _ in rows)
    for name, columns in rows:
        logger.info("    %-*s%s", width, name, columns)


def write_results_json(
    results: Sequence[EvaluationResult], settings: Mapping[str, str | int], directory: Path
) -> Path:
    """Write the settings and every metric of every backend as JSON, a non-finite value as null.

    Args:
        results: The results of the evaluated backends.
        settings: What the backends were scored with, such as the GPU.
        directory: The directory the file, ``RESULTS_FILE_NAME``, is written to.

    Returns:
        The written file.

    Raises:
        ValueError: When two metric keys render to one log name.
    """
    entries = [
        {
            "backend": result.backend.value,
            "split": result.split.value,
            "num_samples": result.num_samples,
            # NaN (a class without ground truth) and infinity are not JSON; null is.
            "metrics": {
                name: value if math.isfinite(value) else None
                for name, value in sorted(result.log_dict().items())
            },
        }
        for result in results
    ]
    path = directory / RESULTS_FILE_NAME
    path.write_text(json.dumps({"settings": dict(settings), "results": entries}, indent=2) + "\n")
    return path
