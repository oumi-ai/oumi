# Copyright 2025 - Oumi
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

import os
import re
import shlex
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from functools import reduce
from pathlib import Path
from typing import Any

from oumi.core.configs import JobConfig, JobResources
from oumi.core.launcher import BaseCluster, JobStatus
from oumi.launcher.clients.slurm_client import SlurmClient, SlurmLogStream
from oumi.utils.logging import logger

_OUMI_SLURM_CONNECTIONS = "OUMI_SLURM_CONNECTIONS"

# Directory, relative to the controller's home directory, where
# `SlurmCluster.start_job` gathers a job for the allocation with the given job ID.
# It is kept after the job is broadcast, as a record of the started job.
_ALLOCATION_STAGING_DIR = "oumi_launcher/allocation_{job_id}"

# Node-local directory of an allocation, created by the allocation with mode 700
# before its setup runs. `start_job` broadcasts the job into it, with `sbcast`, as
# `job.tgz` and then an empty `ready` marker.
_ALLOCATION_NODE_DIR = "/tmp/oumi_allocation_{job_id}"

# Archive of the job's file mounts, inside the job archive, with paths relative
# to `/`.
_FILE_MOUNTS_ARCHIVE = "oumi_file_mounts.tgz"

# How many times `start_job` tries the first broadcast, 5 seconds apart, while
# the allocation may not have created its directory yet.
_BROADCAST_ATTEMPTS = 12

# The first setup commands of an allocation: create its private node-local
# directory, failing if the path exists, and remove it when the allocation ends.
# On a multi-node allocation, every node gets the directory.
_ALLOCATION_SETUP = "\n".join(
    [
        f'job_dir="{_ALLOCATION_NODE_DIR.format(job_id="$SLURM_JOB_ID")}"',
        'if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then',
        "  srun --overlap --ntasks-per-node=1 --gres=none \\",
        '    mkdir -m 700 "$job_dir" || exit 1',
        "else",
        '  mkdir -m 700 "$job_dir" || exit 1',
        "fi",
        "trap 'rm -rf \"$job_dir\"' EXIT",
    ]
)

# Succeeds if the file is a regular file of the job's user and not a symlink.
_OWN_FILE = '[ -f "{0}" ] && [ -O "{0}" ] && [ ! -L "{0}" ]'

# The run commands of an allocation: wait until `SlurmCluster.start_job` has
# broadcast a job, check and extract it, then run it, so the allocation's Slurm
# state and log become those of the job. File mounts are extracted under `/`
# only if they hold just files and directories, with no absolute or `..` paths.
_ALLOCATION_RUN = "\n".join(
    [
        'while [ ! -e "$job_dir/ready" ]; do sleep 5; done',
        f"{_OWN_FILE.format('$job_dir/ready')} || exit 1",
        f"{_OWN_FILE.format('$job_dir/job.tgz')} || exit 1",
        'mkdir "$job_dir/work" && tar -xzf "$job_dir/job.tgz" -C "$job_dir/work" \\',
        "  || exit 1",
        f'mounts="$job_dir/work/{_FILE_MOUNTS_ARCHIVE}"',
        'if [ -e "$mounts" ]; then',
        f"  {_OWN_FILE.format('$mounts')} || exit 1",
        "  tar -tzvf \"$mounts\" | cut -c1 | grep -qv '[-d]' && exit 1",
        "  tar -tzf \"$mounts\" | grep -qE '^/|(^|/)\\.\\.(/|$)' && exit 1",
        '  tar -xzf "$mounts" -C / || exit 1',
        "fi",
        'cd "$job_dir/work" && bash oumi_job.sh',
    ]
)


def _from_root(remote_path: str) -> str:
    """Returns a controller path relative to `/`, as a shell word."""
    if remote_path == "~":
        return '"${HOME#/}"'
    if remote_path.startswith("~/"):
        return f'"${{HOME#/}}"/{remote_path[2:]}'
    if remote_path.startswith("/"):
        return remote_path.lstrip("/")
    return f'"${{HOME#/}}"/{remote_path}'


def _format_date(date: datetime) -> str:
    """Formats the provided date as a string.

    Args:
        date: The date to format.

    Returns:
        The formatted date.
    """
    return date.strftime("%Y%m%d_%H%M%S%f")


def _last_sbatch_line(script: list[str]) -> int:
    """Finds the last SBATCH instruction line in the script.

    Args:
        script: The lines of the script.

    Returns:
        The index of the last SBATCH instruction line. -1 if not found.
    """
    return reduce(
        lambda acc, val: val[0] if val[1].startswith("#SBATCH") else acc,
        enumerate(script),
        -1,
    )


def _create_job_script(job: JobConfig) -> str:
    """Creates a job script for the specified job.

    Args:
        job: The job to create a script for.

    Returns:
        The script as a string.
    """
    setup_lines = [] if not job.setup else job.setup.strip().split("\n")
    run_lines = job.run.strip().split("\n")
    # Find the last SBATCH instruction line.
    last_run_sbatch = _last_sbatch_line(run_lines) + 1
    last_setup_sbatch = _last_sbatch_line(setup_lines) + 1
    # Inject environment variables into the script after SBATCH instructions.
    env_lines = [
        f"export {key}={shlex.quote(str(value))}" for key, value in job.envs.items()
    ]
    # Pad the environment variables with newlines.
    env_lines = [""] + env_lines + [""] if env_lines else []
    # Generate the job script.
    # The script should have the following structure:
    # 1. SBATCH instructions from Setup and Run commands (in that order).
    # 2. Environment variables.
    # 3. Setup commands.
    # 4. Run commands.
    output_lines = (
        setup_lines[:last_setup_sbatch]
        + run_lines[:last_run_sbatch]
        + env_lines
        + setup_lines[last_setup_sbatch:]
        + run_lines[last_run_sbatch:]
    )
    # Always start the script with #!/bin/bash.
    script_prefix = "#!/bin/bash"
    if len(output_lines) > 0:
        if not output_lines[0].startswith(script_prefix):
            output_lines.insert(0, script_prefix)
    # Join each line. Always end the script with a new line.
    return "\n".join(output_lines) + "\n"


def _parse_accelerators_to_gres(accelerators: str | None) -> str | None:
    """Translates an oumi accelerator string into a Slurm ``--gres`` value.

    Slurm's typed-GRES requires the type string to match an entry in the
    cluster's ``gres.conf``. If the user gave a type, we emit it; if the
    cluster only has untyped GRES configured, the user can pass ``":8"``
    or ``"8"`` to skip the type.

    Args:
        accelerators: The oumi accelerator string, e.g. ``"H100:8"``.

    Returns:
        The ``--gres`` value (e.g. ``"gpu:H100:8"``, ``"gpu:8"``), or
        ``None`` if ``accelerators`` is unset.

    Examples:
        ``"H100:8"``      -> ``"gpu:H100:8"``
        ``"H100"``        -> ``"gpu:H100:1"``
        ``"A100-80GB:4"`` -> ``"gpu:A100-80GB:4"``
        ``":8"``          -> ``"gpu:8"`` (untyped count)
        ``"8"``           -> ``"gpu:8"`` (untyped count)
    """
    spec = _strip_modifier(accelerators)
    if not spec:
        return None
    if ":" in spec:
        gpu_type, _, count = spec.partition(":")
        gpu_type = gpu_type.strip()
        # Count may still carry a SkyPilot ``+`` if it came after the colon
        # (e.g. ``"H100:8+"``). Strip it before formatting.
        count = _strip_modifier(count) or "1"
        if gpu_type:
            return f"gpu:{gpu_type}:{count}"
        return f"gpu:{count}"
    if spec.isdigit():
        return f"gpu:{spec}"
    return f"gpu:{spec}:1"


def _strip_modifier(value: str | None) -> str | None:
    """Strips the SkyPilot ``+`` modifier from a numeric resource string.

    Args:
        value: A string like ``"4"``, ``"4+"``, or ``None``.

    Returns:
        The numeric string with any trailing ``+`` removed, or ``None``
        if the input was ``None`` or empty after stripping.
    """
    if value is None:
        return None
    stripped = value.strip().rstrip("+").strip()
    return stripped or None


def _resources_to_sbatch_kwargs(resources: JobResources) -> dict[str, Any]:
    """Translates :class:`JobResources` fields into ``sbatch`` kwargs.

    Anything left unset on ``resources`` is omitted so the cluster
    defaults take effect. Returned keys use Python underscore form
    (e.g. ``cpus_per_task``); :meth:`SlurmClient.submit_job` converts
    them to ``--cpus-per-task`` automatically.

    The return type is ``dict[str, Any]`` because :meth:`SlurmClient.submit_job`
    has typed kwargs (e.g. ``ntasks: int``) that ``**``-unpacking could
    collide with; ``Any`` lets the call type-check.

    Args:
        resources: The job's resource request.

    Returns:
        Kwargs to pass to :meth:`SlurmClient.submit_job`.
    """
    kwargs: dict[str, Any] = {}
    gres = _parse_accelerators_to_gres(resources.accelerators)
    if gres:
        kwargs["gres"] = gres
    cpus = _strip_modifier(resources.cpus)
    if cpus:
        kwargs["cpus_per_task"] = cpus
    memory = _strip_modifier(resources.memory)
    if memory:
        # JobResources.memory is GiB. sbatch --mem accepts a unit suffix
        # (K|M|G|T); preserve an explicit one if the caller provided it.
        kwargs["mem"] = memory if memory[-1] in "KMGTkmgt" else f"{memory}G"
    return kwargs


def _validate_job_config(job: JobConfig) -> None:
    """Validates the provided job configuration.

    Args:
        job: The job to validate.
    """
    if not job.user:
        raise ValueError("User must be provided for Slurm jobs.")
    if not job.run:
        raise ValueError("Run script must be provided for Slurm jobs.")
    if job.num_nodes < 1:
        raise ValueError("Number of nodes must be at least 1.")
    if job.resources.cloud != "slurm":
        raise ValueError(
            f"`Resources.cloud` must be `slurm`. "
            f"Unsupported cloud: {job.resources.cloud}"
        )
    if not job.working_dir:
        logger.warning("Working directory is not set. This is not recommended.")
    # Resource fields that don't map to sbatch flags — warn so users know
    # they're inert. ``accelerators``, ``cpus``, ``memory`` are forwarded
    # via ``_resources_to_sbatch_kwargs`` and are NOT warned here.
    if job.resources.region:
        logger.warning("Region is unused for Slurm jobs.")
    if job.resources.zone:
        logger.warning("Zone is unused for Slurm jobs.")
    if job.resources.instance_type:
        logger.warning("Instance type is unused for Slurm jobs.")
    if job.resources.disk_size:
        logger.warning("Disk size is unused for Slurm jobs.")
    if len(job.storage_mounts.items()) > 0:
        logger.warning("Storage mounts are currently unsupported for Slurm jobs.")


class SlurmCluster(BaseCluster):
    """A cluster implementation backed by a Slurm scheduler."""

    @dataclass
    class ConnectionInfo:
        """Dataclass to hold information about a connection."""

        hostname: str
        user: str

        @property
        def name(self):
            """Gets the name of the connection in the form user@hostname."""
            return f"{self.user}@{self.hostname}"

    def __init__(self, name: str, client: SlurmClient) -> None:
        """Initializes a new instance of the SlurmCluster class."""
        self._client = client
        self._connection = self.parse_cluster_name(name)

    def __eq__(self, other: Any) -> bool:
        """Checks if two SlurmClusters are equal."""
        if not isinstance(other, SlurmCluster):
            return False
        return self.name() == other.name()

    @staticmethod
    def parse_cluster_name(name: str) -> ConnectionInfo:
        """Parses the cluster name into queue and user components.

        Args:
            name: The name of the cluster.

        Returns:
            _ConnectionInfo: The parsed cluster information.
        """
        # Expected format: <user>@<hostname>
        connection_regex = r"^([a-zA-Z0-9\.\-\_]+)\@([a-zA-Z0-9\.\-\_]+$)"
        match = re.match(connection_regex, name)
        if not match:
            raise ValueError(
                f"Invalid cluster name: {name}. Must be in the format 'user@hostname'."
            )
        return SlurmCluster.ConnectionInfo(hostname=match.group(2), user=match.group(1))

    @staticmethod
    def get_slurm_connections() -> list[ConnectionInfo]:
        """Gets Slurm connections from the OUMI_SLURM_CONNECTIONS env variable."""
        connections_str = os.getenv(_OUMI_SLURM_CONNECTIONS, "")
        if not connections_str:
            return []
        valid_connections = []

        for connection in [h.strip() for h in connections_str.split(",")]:
            try:
                valid_connections.append(SlurmCluster.parse_cluster_name(connection))
            except ValueError:
                logger.warning(
                    f"Invalid Slurm connection string: {connection}. Skipping."
                )
        return valid_connections

    def name(self) -> str:
        """Gets the name of the cluster."""
        return self._connection.name

    def get_job(self, job_id: str) -> JobStatus | None:
        """Gets the job's status if it exists on this cluster, else returns None."""
        status = self._client.get_job(job_id)
        if status is not None:
            status.cluster = self._connection.name
        return status

    def get_jobs(self) -> list[JobStatus]:
        """Lists the jobs on this cluster."""
        jobs = self._client.list_jobs()
        for job in jobs:
            job.cluster = self._connection.name
        return jobs

    def cancel_job(self, job_id: str) -> JobStatus:
        """Cancels the specified job on this cluster."""
        self._client.cancel(job_id)
        job = self.get_job(job_id)
        if job is None:
            raise RuntimeError(f"Job {job_id} not found.")
        return job

    def run_job(self, job: JobConfig) -> JobStatus:
        """Runs the specified job on this cluster.

        For Slurm this method consists of 4 parts:

        1. Copy the working directory to ~/oumi_launcher/<submission_time>.
        2. Copy all file mounts.
        3. Create a job script with all env vars, setup, and run commands.
        4. CD into the working directory and submit the job.

        Args:
            job: The job to run.

        Returns:
            JobStatus: The job status.
        """
        _validate_job_config(job)
        job_name = job.name or uuid.uuid1().hex
        submission_time = _format_date(datetime.now())
        remote_working_dir = Path(f"~/oumi_launcher/{submission_time}")
        self._copy_job_files(job, remote_working_dir)
        # Create the job script by merging envs, setup, and run commands.
        job_script = _create_job_script(job)
        script_path = remote_working_dir / "oumi_job.sh"
        self._client.put(job_script, str(script_path))
        # Set the proper CHMOD permissions.
        self._client.run_commands([f"chmod +x {script_path}"])
        # Submit the job.
        sbatch_kwargs = _resources_to_sbatch_kwargs(job.resources)
        try:
            job_id = self._client.submit_job(
                str(script_path),
                str(remote_working_dir),
                job.num_nodes,
                name=job_name,
                **sbatch_kwargs,
            )
        finally:
            # The script holds the job's env vars, and sbatch keeps its own copy.
            self._client.run_commands([f"rm -f {script_path}"])
        max_retries = 3
        wait_time = 5
        for _ in range(max_retries):
            job_status = self.get_job(job_id)
            if job_status is not None:
                return job_status
            logger.info(f"Job {job_id} not found. Retrying in {wait_time} seconds.")
            time.sleep(wait_time)
        job_status = self.get_job(job_id)
        if job_status is None:
            raise RuntimeError(f"Job {job_id} not found after submission.")
        return job_status

    def allocate(self, job: JobConfig) -> JobStatus:
        """Allocates nodes on this cluster that wait for a job to be started.

        The allocation is submitted like `run_job` submits the job, with the same
        resources, envs, setup commands and `#SBATCH` directives, but in place of
        the job's other run commands it waits for `start_job`. Its status, log
        and cancellation are those of a regular job: use `get_job`,
        `get_logs_stream` and `cancel_job` with the returned ID. It stays
        RUNNING while it waits, until the job's `#SBATCH --time` limit or the
        cluster's default limit.

        Args:
            job: The job whose resources, setup and `#SBATCH` directives are used.

        Returns:
            The status of the allocation. Its ID is passed to `start_job`.
        """
        run_lines = job.run.strip().split("\n")
        sbatch_lines = run_lines[: _last_sbatch_line(run_lines) + 1]
        setup_lines = job.setup.strip().split("\n") if job.setup else []
        setup_sbatch = _last_sbatch_line(setup_lines) + 1
        setup = "\n".join(
            setup_lines[:setup_sbatch]
            + [_ALLOCATION_SETUP]
            + setup_lines[setup_sbatch:]
        )
        return self.run_job(
            replace(job, setup=setup, run="\n".join(sbatch_lines + [_ALLOCATION_RUN]))
        )

    def start_job(self, allocation_id: str, job: JobConfig) -> JobStatus:
        """Starts a job in an allocation made by `allocate`.

        The job's working directory, file mounts and script are gathered on the
        controller, archived, and broadcast with `sbcast` into the allocation's
        private node-local directory on every node, where its envs, setup and run
        commands are run as `run_job` would run them in a new job. File mounts are also
        copied to the controller, as `run_job` does. `#SBATCH` directives in the
        job have no effect: the allocation's resources apply. Only one job can be
        started in an allocation; it ends when the job ends, with the job's
        outcome as its state.

        Args:
            allocation_id: The ID of the status returned by `allocate`.
            job: The job to run.

        Returns:
            The status of the allocation, which is the status of the job.
        """
        _validate_job_config(job)
        allocation = self.get_job(allocation_id)
        if allocation is None or allocation.done:
            raise RuntimeError(f"Allocation {allocation_id} is not active.")
        staging_dir = Path(f"~/{_ALLOCATION_STAGING_DIR.format(job_id=allocation_id)}")
        node_dir = _ALLOCATION_NODE_DIR.format(job_id=allocation_id)
        self._copy_job_files(job, staging_dir)
        self._client.put(_create_job_script(job), str(staging_dir / "oumi_job.sh"))
        commands = []
        if job.file_mounts:
            mounts = " ".join(_from_root(path) for path in job.file_mounts)
            # -h stores what symlinks point to, as the allocation refuses links.
            commands.append(
                f"tar -czhf {staging_dir}/{_FILE_MOUNTS_ARCHIVE} -C / {mounts}"
            )
        # Broadcast the ready marker last, so the allocation never extracts a
        # partly broadcast archive.
        sbcast = f"sbcast --force --jobid={allocation_id}"
        commands += [
            f"tar -czf {staging_dir}.tgz -C {staging_dir} .",
            f"(for i in $(seq {_BROADCAST_ATTEMPTS}); do"
            f" {sbcast} {staging_dir}.tgz {node_dir}/job.tgz && exit 0;"
            " sleep 5; done; exit 1)",
            f"touch {staging_dir}.ready",
            f"{sbcast} {staging_dir}.ready {node_dir}/ready",
        ]
        result = self._client.run_commands(
            [
                " && ".join(commands),
                "status=$?",
                f"rm -f {staging_dir}.tgz {staging_dir}.ready",
                # Kept as the record of the started job, but emptied of its env vars.
                f": > {staging_dir}/oumi_job.sh",
                "exit $status",
            ]
        )
        if result.exit_code != 0:
            raise RuntimeError(f"Failed to start job. stderr: {result.stderr}")
        return allocation

    def _copy_job_files(self, job: JobConfig, remote_working_dir: Path) -> None:
        """Copies the job's working directory and file mounts to the cluster."""
        if job.working_dir:
            self._client.put_recursive(job.working_dir, str(remote_working_dir))
        else:
            self._client.run_commands([f"mkdir -p {remote_working_dir}"])
        for remote_path, local_path in job.file_mounts.items():
            self._client.put_recursive(local_path, remote_path)

    def stop(self) -> None:
        """This is a no-op for Slurm clusters."""
        pass

    def down(self) -> None:
        """This is a no-op for Slurm clusters."""
        pass

    def get_logs_stream(
        self, cluster_name: str, job_id: str | None = None
    ) -> SlurmLogStream:
        """Gets a stream that tails the logs of the target job.

        Args:
            cluster_name: The name of the cluster the job was run in.
            job_id: The ID of the job to tail the logs of.

        Returns:
            A SlurmLogStream object that can be used to read the logs.
        """
        return self._client.get_logs_stream(cluster_name, job_id)
