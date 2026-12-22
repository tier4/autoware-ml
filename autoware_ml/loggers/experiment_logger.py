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

"""Interface of the experiment loggers that record the train, test and deploy runs."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from typing import Any, ClassVar, Generic, TypeVar

from lightning.pytorch.loggers import Logger

from autoware_ml.loggers.run import LINEAGE_TAG_KEYS, RUN_TAG_KEYS, RunContext, RunSpec

TrainerLoggerT = TypeVar("TrainerLoggerT", bound=Logger)


class ExperimentLogger(ABC, Generic[TrainerLoggerT]):
    """Records the runs of a task config in an experiment tracking backend.

    The experiment logger creates the run of a stage and decides where the run keeps its files.
    While the stage runs it records the hyperparameters, the metrics the trainer logs, the system
    metrics and whether the run finished or failed.

    The metrics go through the Lightning logger of the backend, which the experiment logger binds
    to the run. Its arguments come from the ``trainer_logger`` node of the logger config, except
    the ones the experiment logger sets for every run.

    Attributes:
        name: Name of the backend, recorded in the run metadata and the ONNX metadata.
        run_arguments: Arguments of the Lightning logger the experiment logger sets for every
            run, so the config must not set them.
        reserved_tags: Tags the backend sets itself, so the tags of the config must not set
            them.
        reserved_tag_prefixes: Prefixes of the tags the backend sets itself, so the tags of the
            config must not use them.
        tags: Tags of the config, added to every run the logger creates.
        trainer_logger_arguments: Arguments of the Lightning logger from the config.
    """

    name: ClassVar[str]
    run_arguments: ClassVar[frozenset[str]]
    reserved_tags: ClassVar[frozenset[str]] = frozenset()
    reserved_tag_prefixes: ClassVar[tuple[str, ...]] = ()

    def __init__(self, tags: Mapping[str, Any], trainer_logger: Mapping[str, Any]) -> None:
        """Initialize the logger.

        Args:
            tags: Tags of the config, added to every run the logger creates.
            trainer_logger: Arguments of the Lightning logger of the backend.

        Raises:
            ValueError: If ``trainer_logger`` sets an argument the experiment logger sets for
                every run, or ``tags`` sets a tag the run gets from Autoware-ML or the backend.
        """
        reserved = sorted(self.run_arguments & trainer_logger.keys())
        if reserved:
            raise ValueError(
                f"logger.trainer_logger must not set {reserved}, the {self.name} experiment "
                "logger sets them for every run."
            )
        self.tags = {str(key): str(value) for key, value in tags.items()}
        framework_tags = RUN_TAG_KEYS | LINEAGE_TAG_KEYS | self.reserved_tags
        refused_tags = sorted(
            key
            for key in self.tags
            if key in framework_tags or key.startswith(self.reserved_tag_prefixes)
        )
        if refused_tags:
            raise ValueError(
                f"logger.tags must not set {refused_tags}, Autoware-ML or the {self.name} "
                "backend sets them on the runs."
            )
        self.trainer_logger_arguments = dict(trainer_logger)

    @abstractmethod
    def create_run(self, spec: RunSpec) -> RunContext:
        """Create a new run.

        Args:
            spec: The run to create.

        Returns:
            The created run, with its directory in place.
        """

    @abstractmethod
    def load_run(self, experiment_name: str, run_id: str, reopened: bool) -> RunContext:
        """Load a run created by an earlier command, such as the CLI before the entrypoint.

        The logger raises when it holds no such run in the experiment.

        Args:
            experiment_name: Experiment the run must belong to.
            run_id: Id of the run.
            reopened: Whether the run continues an earlier invocation.

        Returns:
            The run.
        """

    @abstractmethod
    def reopen_run(self, experiment_name: str, run_id: str) -> RunContext:
        """Load a finished or interrupted run so a new invocation continues it.

        The logger raises when it holds no such run in the experiment.

        Args:
            experiment_name: Experiment the run must belong to.
            run_id: Id of the run.

        Returns:
            The run, marked as reopened.
        """

    @abstractmethod
    def build_trainer_logger(self, run: RunContext) -> TrainerLoggerT:
        """Build the Lightning logger that records the metrics of a run.

        Args:
            run: The run.

        Returns:
            The Lightning logger bound to the run.
        """

    @abstractmethod
    def log_hyperparameters(self, trainer_logger: TrainerLoggerT, params: dict[str, Any]) -> None:
        """Record the resolved config of a run as its hyperparameters.

        Args:
            trainer_logger: Lightning logger bound to the run.
            params: Resolved config.
        """

    @abstractmethod
    def monitor_system_metrics(self, run: RunContext) -> AbstractContextManager[None]:
        """Return a context that records the system metrics of a run while it is entered.

        Args:
            run: The run.

        Returns:
            The context.
        """

    @abstractmethod
    def log_config(self, trainer_logger: TrainerLoggerT, params: dict[str, Any]) -> None:
        """Record the resolved config of a run that has no trainer, such as a deploy run.

        Args:
            trainer_logger: Lightning logger bound to the run.
            params: Resolved config.
        """

    @abstractmethod
    def end_run(self, run: RunContext, succeeded: bool) -> None:
        """Close a run as finished or as failed.

        Args:
            run: The run.
            succeeded: Whether the stage or the command of the run finished without raising.
        """

    @contextmanager
    def hold(self, run: RunContext) -> Iterator[None]:
        """Hold a run while a command runs its stage, closing it as failed when the command raises.

        A command that creates or reopens a run before its stage starts, as the CLI and the
        entrypoints do, holds the run, so a stage that fails before its session starts does not
        leave the run open.

        Args:
            run: The run.

        Yields:
            Nothing, the run is held while the context is entered.
        """
        try:
            yield
        except BaseException:
            self.end_run(run, succeeded=False)
            raise

    @contextmanager
    def session(self, run: RunContext, params: dict[str, Any]) -> Iterator[TrainerLoggerT]:
        """Record one stage of a run that has a trainer, such as a train or test run.

        The session records the hyperparameters, records the system metrics while the stage runs
        and closes the run as finished, or as failed when the stage raises. The error propagates.

        Args:
            run: The run.
            params: Resolved config, recorded as the hyperparameters.

        Yields:
            The Lightning logger the stage logs its metrics to.
        """
        with self.hold(run):
            trainer_logger = self.build_trainer_logger(run)
            self.log_hyperparameters(trainer_logger, params)
            with self.monitor_system_metrics(run):
                yield trainer_logger
        self.end_run(run, succeeded=True)

    @contextmanager
    def record(self, run: RunContext, params: dict[str, Any]) -> Iterator[TrainerLoggerT]:
        """Record one stage of a run that has no trainer, such as a deploy run.

        The context records the config and closes the run as finished, or as failed when the
        stage raises. The error propagates.

        Args:
            run: The run.
            params: Resolved config.

        Yields:
            The Lightning logger bound to the run, for what the stage records, such as its metrics.
        """
        with self.hold(run):
            trainer_logger = self.build_trainer_logger(run)
            self.log_config(trainer_logger, params)
            yield trainer_logger
        self.end_run(run, succeeded=True)
