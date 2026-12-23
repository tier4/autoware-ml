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

"""What every user of the metric suites does with them: check the first eval output, and merge
the results under the suites' prefixes."""

from __future__ import annotations

from collections.abc import Iterable

from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.report import MetricReport


def raise_on_missing_requirements(
    suites: Iterable[MetricSuite], eval_output: EvalOutput, model_name: str
) -> None:
    """Check that an eval output provides what every suite reads.

    Args:
        suites: The suites that will read the eval output.
        eval_output: The eval output of one batch.
        model_name: The model whose predictions the eval output was built from, named in the
            error.

    Raises:
        ValueError: When a suite needs a part the eval output lacks; it names the suite, the
            missing parts and the model.
    """
    for suite in suites:
        missing = suite.requirements().check_requirements(eval_output)
        if missing:
            raise ValueError(
                f"Suite {type(suite).__name__!r} needs {list(missing)}, found neither in the "
                f"predictions of {model_name} nor in the batch."
            )


def collect_suite_results(suites: Iterable[MetricSuite], stage: EvalStage) -> MetricReport:
    """Compute the result of every suite into one report, each under its prefix.

    Args:
        suites: The suites to compute, after their last update. In a distributed run each holds
            the batches of its rank and is synced here, so every rank has to make the call.
        stage: The stage the suites report for.

    Returns:
        The values of every suite, keyed under the suite's prefix.

    Raises:
        ValueError: When two suites report the same key.
    """
    report = MetricReport()
    for suite in suites:
        report.merge(suite.result(stage), prefix=suite.prefix)
    return report
