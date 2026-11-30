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
split, in PyTorch and on TensorRT, so the names carry the backend:
``{split}/{backend}/{prefix}/{metric}``, and the latency goes under ``latency/{backend}/``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path

from autoware_ml.deployment.evaluation.latency import LatencyStats
from autoware_ml.metrics.base import MetricSuite
from autoware_ml.metrics.report import MetricKey, MetricReport

logger = logging.getLogger(__name__)

#: The two backends an export is scored on: its deployed function in PyTorch, the reference,
#: and on the TensorRT engines.
PYTORCH = "pytorch"
TENSORRT = "tensorrt"

RESULTS_FILE_NAME = "evaluation.json"


@dataclass(frozen=True)
class EvaluationResult:
    """The metrics and the latency of the deployed function on one backend.

    Attributes:
        backend: ``pytorch`` or ``tensorrt``.
        split: The evaluated split, ``val`` or ``test``.
        num_samples: Number of evaluated samples.
        metrics: The value of every metric, keyed as the suites report it.
        latency: Wall time of one run of the deployed function, over the evaluated batches.
        headline_keys: The keys of ``metrics`` the reports lead with.
    """

    backend: str
    split: str
    num_samples: int
    metrics: MetricReport
    latency: LatencyStats
    headline_keys: tuple[MetricKey, ...]

    def log_dict(self) -> dict[str, float]:
        """Give every metric under its log name, ``{split}/{backend}/{prefix}/{metric}``.

        Returns:
            Log name to value.

        Raises:
            ValueError: When two metric keys render to one log name.
        """
        return self.metrics.to_log_dict(f"{self.split}/{self.backend}")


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
    """Give every metric and the mean latency of every backend under its log name.

    Args:
        results: The results of the evaluated backends.

    Returns:
        ``{split}/{backend}/{prefix}/{metric}`` and ``latency/{backend}/run_mean_ms`` to value.

    Raises:
        ValueError: When two metric keys render to one log name.
    """
    flat: dict[str, float] = {}
    for result in results:
        flat.update(result.log_dict())
        flat[f"latency/{result.backend}/run_mean_ms"] = result.latency.mean
    return flat


def log_result(result: EvaluationResult) -> None:
    """Log the number of scored samples and the latency statistics of one backend.

    Args:
        result: The result of the backend.
    """
    latency = result.latency
    logger.info(
        "Backend '%s' evaluated on %d %s sample(s).",
        result.backend,
        result.num_samples,
        result.split,
    )
    logger.info(
        "  run latency [ms]: mean=%.3f std=%.3f min=%.3f max=%.3f median=%.3f",
        latency.mean,
        latency.std,
        latency.min,
        latency.max,
        latency.median,
    )


def log_comparison(results: Sequence[EvaluationResult]) -> None:
    """Log the headline metrics and the mean latency of the backends side by side.

    A metric without a value on any backend, as a filter or a range without ground truth
    reports, is left out.

    Args:
        results: The results of the evaluated backends, one column each.
    """
    shared = set(results[0].headline_keys)
    for result in results[1:]:
        shared &= set(result.headline_keys)
    logger.info("    %-40s%s", "metric", "".join(f"{result.backend:>12}" for result in results))
    for key in sorted(shared, key=str):
        values = [result.metrics.metric_value(key) for result in results]
        if any(math.isfinite(value) for value in values):
            logger.info("    %-40s%s", key, "".join(f"{value:>12.4f}" for value in values))
    logger.info(
        "    %-40s%s",
        "run latency mean [ms]",
        "".join(f"{result.latency.mean:>12.3f}" for result in results),
    )


def write_results_json(
    results: Sequence[EvaluationResult], settings: Mapping[str, str | int], path: Path
) -> Path:
    """Write the settings, every metric and the latency statistics of every backend as JSON.

    Args:
        results: The results of the evaluated backends.
        settings: What the backends were scored with, such as the warmup runs and the GPU.
        path: The file to write.

    Returns:
        ``path``.

    Raises:
        ValueError: When two metric keys render to one log name.
    """
    entries = [
        {
            "backend": result.backend,
            "split": result.split,
            "num_samples": result.num_samples,
            # NaN (a class without ground truth) is not JSON; null is.
            "metrics": {
                name: value if math.isfinite(value) else None
                for name, value in sorted(result.log_dict().items())
            },
            "run_latency_ms": asdict(result.latency),
        }
        for result in results
    ]
    path.write_text(json.dumps({"settings": dict(settings), "results": entries}, indent=2) + "\n")
    return path
