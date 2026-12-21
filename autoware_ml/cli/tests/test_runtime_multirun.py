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

"""Tests for a Hydra multirun started through the CLI runtime."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

import autoware_ml.cli.runtime as cli_runtime
import autoware_ml.utils.cli.helpers as helpers
from autoware_ml.loggers.run import (
    AUTOWARE_ML_HYDRA_RUN_DIR_ENV,
    AUTOWARE_ML_RUN_ID_ENV,
    AUTOWARE_ML_RUN_REOPENED_ENV,
)
from autoware_ml.scripts.cli import test as test_script
import autoware_ml.utils.runtime as utils_runtime
from autoware_ml.utils.config.settings import Settings

CONFIG_NAME = "default_task"
EXPERIMENT_GROUP_NAME = "multirun_group"
EXPERIMENT_NAME = "multirun_experiment"
MULTIRUN_ARGS = (["-m"], ["--multirun"], ["hydra.mode=MULTIRUN"])
NO_RUN_ENVIRONMENT = {
    AUTOWARE_ML_RUN_ID_ENV: None,
    AUTOWARE_ML_RUN_REOPENED_ENV: None,
    AUTOWARE_ML_HYDRA_RUN_DIR_ENV: None,
}


class TestIsMultirun(unittest.TestCase):
    """Hydra arguments that start a multirun."""

    def test_multirun_flags_and_mode_override_start_a_multirun(self) -> None:
        """
        Test that the multirun flags and the mode override are recognized, and nothing else.

        Input: ``-m``, ``--multirun`` and ``hydra.mode=MULTIRUN`` among other overrides, and
            arguments without any of them.
        Expected: True for the first three, False for the others.
        Check: the result of ``is_multirun`` for each argument list.
        """
        for args in MULTIRUN_ARGS:
            with self.subTest(args=args):
                self.assertTrue(cli_runtime.is_multirun(["seed=1,2", *args]))
        for args in (["seed=1"], ["hydra.mode=RUN"], ["experiment_name=-m"]):
            with self.subTest(args=args):
                self.assertFalse(cli_runtime.is_multirun(args))

    def test_every_spelling_of_the_mode_override_is_parsed(self) -> None:
        """
        Test that a ``hydra.mode`` override is read by its parsed key and last value.

        Input: the mode override with an override prefix, quoted, as ``RunMode.MULTIRUN``,
            followed by ``hydra.mode=RUN``, and deleted.
        Expected: a multirun for the first three, no multirun when a later override sets
            ``RUN`` or the key is deleted.
        Check: the result of ``is_multirun`` for each argument list.
        """
        for args in (
            ["++hydra.mode=MULTIRUN"],
            ["+hydra.mode=MULTIRUN"],
            ['hydra.mode="MULTIRUN"'],
            ["hydra.mode=RunMode.MULTIRUN"],
        ):
            with self.subTest(args=args):
                self.assertTrue(cli_runtime.is_multirun(["seed=1,2", *args]))
        for args in (["hydra.mode=MULTIRUN", "hydra.mode=RUN"], ["~hydra.mode"]):
            with self.subTest(args=args):
                self.assertFalse(cli_runtime.is_multirun(["seed=1,2", *args]))


class TestResolveHydraArgvMultirun(unittest.TestCase):
    """The multirun flag of a CLI command reaches Hydra before the overrides."""

    def test_multirun_flags_move_before_the_overrides(self) -> None:
        """
        Test that a multirun flag between overrides moves in front of all of them.

        Input: overrides with ``-m`` or ``--multirun`` between them, and an override the CLI
            adds after them.
        Expected: the flag comes right after the config options, followed by the overrides
            in their order, so Hydra's parser reads them as one positional list.
        Check: the Hydra argv.
        """
        for flag in ("-m", "--multirun"):
            with self.subTest(flag=flag):
                argv = cli_runtime.resolve_hydra_argv(
                    CONFIG_NAME,
                    "tasks",
                    extra_args=["seed=1,2", flag, "experiment_name=a"],
                    hydra_overrides=["++trainer.devices=1"],
                )

                self.assertEqual(argv[4], flag)
                overrides = argv[5:]
                self.assertNotIn(flag, overrides)
                self.assertEqual(overrides[:2], ["seed=1,2", "experiment_name=a"])
                self.assertEqual(overrides[-1], "++trainer.devices=1")


class TestRuntimeEnvironmentMultirun(unittest.TestCase):
    """A multirun creates no run before the entrypoint starts."""

    def test_multirun_creates_no_run(self) -> None:
        """
        Test that a multirun yields no run and does not compose the config.

        Input: a test command with a sweep override and each of the multirun arguments.
        Expected: the CLI neither composes the config nor builds a logger, and binds the
            entrypoint to no run and no Hydra directory.
        Check: the compose and builder mocks and the yielded environment.
        """
        for args in MULTIRUN_ARGS:
            with (
                self.subTest(args=args),
                patch("autoware_ml.cli.runtime.compose") as compose_mock,
                patch("autoware_ml.cli.runtime.build_experiment_logger") as build_logger_mock,
            ):
                with cli_runtime.runtime_environment(
                    CONFIG_NAME, "tasks", "test", extra_args=[*args, "seed=1,2"]
                ) as env_updates:
                    pass

                compose_mock.assert_not_called()
                build_logger_mock.assert_not_called()
                self.assertEqual(env_updates, NO_RUN_ENVIRONMENT)

    def test_multirun_resume_without_new_run_fails(self) -> None:
        """
        Test that a multirun refuses to continue the source run of a resume checkpoint.

        Input: a train multirun with a resume checkpoint and without ``--new-run``.
        Expected: a ValueError pointing at ``--new-run``, before any run is touched.
        Check: the raised error.
        """
        with self.assertRaisesRegex(ValueError, "--new-run"):
            with cli_runtime.runtime_environment(
                CONFIG_NAME,
                "tasks",
                "train",
                extra_args=["-m", "seed=1,2"],
                resume_checkpoint="/tmp/last.ckpt",
            ):
                pass

    def test_multirun_resume_with_new_run_creates_no_run(self) -> None:
        """
        Test that a multirun resume with ``--new-run`` leaves each job its own fresh run.

        Input: a train multirun with a resume checkpoint and ``--new-run``.
        Expected: no run is reopened or created before the entrypoint starts.
        Check: the yielded environment.
        """
        with cli_runtime.runtime_environment(
            CONFIG_NAME,
            "tasks",
            "train",
            extra_args=["-m", "seed=1,2"],
            resume_checkpoint="/tmp/last.ckpt",
            new_run=True,
        ) as env_updates:
            pass

        self.assertEqual(env_updates, NO_RUN_ENVIRONMENT)


class TestInstantiateTrainerMultirun(unittest.TestCase):
    """A job of a multirun refuses a trainer that uses more than one device."""

    def instantiate(self, devices: int, mode: RunMode | None):
        """Instantiate a CPU trainer on ``devices`` devices under the Hydra ``mode``.

        ``None`` stands for no Hydra run at all.
        """
        hydra_config = MagicMock()
        hydra_config.initialized.return_value = mode is not None
        hydra_config.get.return_value.mode = mode
        cfg = OmegaConf.create(
            {
                "trainer": {
                    "_target_": "lightning.Trainer",
                    "accelerator": "cpu",
                    "devices": devices,
                    "enable_checkpointing": False,
                    "enable_progress_bar": False,
                }
            }
        )
        with patch.object(utils_runtime, "HydraConfig", hydra_config):
            return utils_runtime.instantiate_trainer(cfg, [], None, Path(tempfile.gettempdir()))

    def test_multirun_refuses_more_than_one_device(self) -> None:
        """
        Test that a multirun job stops before fit when its trainer uses two devices.

        Input: a CPU trainer on two devices in a Hydra multirun.
        Expected: a ValueError naming ``trainer.devices=1``, so Lightning never starts the
            processes that would rerun the whole sweep.
        Check: the raised error.
        """
        with self.assertRaisesRegex(ValueError, "trainer.devices=1"):
            self.instantiate(devices=2, mode=RunMode.MULTIRUN)

    def test_one_device_or_a_single_run_is_accepted(self) -> None:
        """
        Test that the check leaves one-device multiruns and multi-device single runs alone.

        Input: one device in a multirun, two devices in a single run, two devices outside
            Hydra.
        Expected: a trainer each time, with the requested number of devices.
        Check: the world size of each trainer.
        """
        for devices, mode in ((1, RunMode.MULTIRUN), (2, RunMode.RUN), (2, None)):
            with self.subTest(devices=devices, mode=mode):
                self.assertEqual(self.instantiate(devices, mode).world_size, devices)


class TestTestMultirunJobs(unittest.TestCase):
    """A test multirun through the CLI runtime runs every job in its own run."""

    def setUp(self) -> None:
        """Create the working directory and isolate the environment, argv and settings."""
        self.tmp_path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp_path)
        environ = patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        for key in NO_RUN_ENVIRONMENT:
            os.environ.pop(key, None)
        argv = patch.object(sys, "argv", list(sys.argv))
        argv.start()
        self.addCleanup(argv.stop)
        settings = patch.object(helpers, "SETTINGS", Settings())
        settings.start()
        self.addCleanup(settings.stop)
        self.addCleanup(GlobalHydra.instance().clear)
        self.addCleanup(lambda: setattr(HydraConfig.instance(), "cfg", None))

    def test_every_job_gets_its_own_run_and_hydra_directory(self) -> None:
        """
        Test that each job of a test multirun records into its own run and Hydra directory.

        Input: ``autoware-ml test`` with ``-m`` between the overrides, a sweep over
            ``seed=1,2`` and an override the CLI adds, on ``default_task.yaml`` with an MLflow
            store in a temporary directory; the evaluation is replaced by a recorder.
        Expected: two jobs, each with its own seed, run and Hydra directory
            ``<working_dir>/tasks/<experiment>/_hydra/multirun/<date>/<time>/<job number>``,
            with its checkpoint directory inside; the store holds two finished runs, each
            tagged with its job's Hydra directory.
        Check: what the recorder saw in every job and the runs of the store.
        """
        tracking_uri = f"sqlite:///{self.tmp_path / 'mlruns' / 'mlflow.db'}"
        checkpoint_path = self.tmp_path / "best.ckpt"
        jobs: list[dict[str, object]] = []

        def record_job(cfg, weight_paths, run, trainer_logger) -> list[dict[str, float]]:
            jobs.append(
                {
                    "seed": cfg.seed,
                    "output_dir": Path(HydraConfig.get().runtime.output_dir),
                    "checkpoint_dir": Path(cfg.callbacks.model_checkpoint.dirpath),
                    "run_id": run.run_id,
                    "hydra_dir": run.hydra_dir,
                }
            )
            return []

        with (
            patch.object(
                test_script,
                "build_weight_checkpoint_paths",
                return_value=([checkpoint_path], checkpoint_path),
            ),
            patch.object(test_script, "configure_torch_runtime"),
            patch.object(test_script, "run_evaluation", MagicMock(side_effect=record_job)),
        ):
            cli_runtime.run_hydra_entrypoint(
                "autoware_ml.scripts.cli.test",
                CONFIG_NAME,
                "test",
                extra_args=[
                    f"working_dir={self.tmp_path}",
                    "-m",
                    f"data_root_path={self.tmp_path}",
                    f"cache_root_path={self.tmp_path}",
                    f"experiment_group_name={EXPERIMENT_GROUP_NAME}",
                    f"experiment_name={EXPERIMENT_NAME}",
                    f"logger.trainer_logger.tracking_uri={tracking_uri}",
                    "seed=1,2",
                ],
                hydra_overrides=["++trainer.devices=1"],
            )

        self.assertEqual([job["seed"] for job in jobs], [1, 2])
        self.assertEqual(len({job["run_id"] for job in jobs}), 2)
        sweep_dirs = {job["output_dir"].parent for job in jobs}
        self.assertEqual(len(sweep_dirs), 1)
        sweep_dir = sweep_dirs.pop()
        self.assertEqual(
            sweep_dir.parent.parent,
            self.tmp_path
            / "tasks"
            / EXPERIMENT_GROUP_NAME
            / EXPERIMENT_NAME
            / "_hydra"
            / "multirun",
        )
        for job_num, job in enumerate(jobs):
            self.assertEqual(job["output_dir"], sweep_dir / str(job_num))
            self.assertEqual(job["hydra_dir"], job["output_dir"])
            self.assertEqual(job["checkpoint_dir"], job["output_dir"] / "checkpoints")

        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name(f"{EXPERIMENT_GROUP_NAME}/{EXPERIMENT_NAME}")
        self.assertIsNotNone(experiment)
        runs = {run.info.run_id: run for run in client.search_runs([experiment.experiment_id])}
        self.assertEqual(set(runs), {job["run_id"] for job in jobs})
        for job in jobs:
            run = runs[job["run_id"]]
            self.assertEqual(run.info.status, RunStatus.to_string(RunStatus.FINISHED))
            self.assertEqual(Path(run.data.tags["hydra_dir"]), job["output_dir"])


if __name__ == "__main__":
    unittest.main()
