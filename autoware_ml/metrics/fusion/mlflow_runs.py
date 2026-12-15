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

"""Reading the scores of an evaluation run back from MLflow for the fusion comparisons.

Every ``autoware-ml test`` run logs its metrics to the MLflow tracking store of its working
directory. The fusion comparisons take each run as a mapping from metric log name to value,
and this module builds that mapping from a run id, so the runs do not have to be copied by hand.
"""

from __future__ import annotations

from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient

from autoware_ml.metrics.fusion.run_scores import RunScores


def load_run_scores(run_id: str, tracking_uri: str, prefix: str = "") -> RunScores:
    """
    Read the metrics an evaluation run logged.

    A metric logged several times, such as a validation metric logged every epoch, enters
    with its latest value (highest step, then latest time), which is what a test run logs once.
    A metric stored as NaN, such as the AP of a class without ground truth in a range window,
    stays NaN, so the comparisons list it as not finite instead of comparing it.

    Args:
      run_id: Id of the MLflow run, printed by the run and shown in the MLflow UI.
      tracking_uri: URI of the tracking store holding the run, for example
        ``sqlite:///<working directory>/mlruns/mlflow.db``.
      prefix: Only the metrics whose log name starts with it are read, for example
        ``test/`` for the metrics of the test stage; empty to read every metric.

    Returns:
      RunScores: Metric log name to value.

    Raises:
      ValueError: If the run has not finished, since a failed or running run holds only part
        of its metrics, or no metric starts with ``prefix``.
    """
    run = MlflowClient(tracking_uri=tracking_uri).get_run(run_id)
    if run.info.status != RunStatus.to_string(RunStatus.FINISHED):
        raise ValueError(
            f"The MLflow run {run_id} is {run.info.status}, only a finished run holds all "
            "of its metrics."
        )
    scores = {
        name: float(value) for name, value in run.data.metrics.items() if name.startswith(prefix)
    }
    if not scores:
        raise ValueError(f"The MLflow run {run_id} logged no metric starting with {prefix!r}.")
    return scores
