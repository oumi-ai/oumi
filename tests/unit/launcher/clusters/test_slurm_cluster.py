import os
import re
import subprocess
import uuid
from datetime import datetime
from unittest.mock import Mock, call, patch

import pytest

from oumi.core.configs import JobConfig, JobResources, StorageMount
from oumi.core.launcher import JobState, JobStatus
from oumi.launcher.clients.slurm_client import SlurmClient
from oumi.launcher.clusters.slurm_cluster import (
    _ALLOCATION_RUN,
    _ALLOCATION_SETUP,
    SlurmCluster,
    _create_job_script,
    _from_root,
    _parse_accelerators_to_gres,
    _resources_to_sbatch_kwargs,
)


#
# Fixtures
#
@pytest.fixture
def mock_slurm_client():
    client = Mock(spec=SlurmClient)
    client.get_job.return_value = None
    yield client


@pytest.fixture
def mock_time():
    with patch("oumi.launcher.clusters.slurm_cluster.time") as mock_t:
        yield mock_t


@pytest.fixture
def mock_datetime():
    with patch("oumi.launcher.clusters.slurm_cluster.datetime") as mock_dt:
        mock_dt.now.return_value = datetime(2024, 10, 9, 13, 4, 24, 513094)
        yield mock_dt


@pytest.fixture
def mock_os():
    with patch("oumi.launcher.clusters.slurm_cluster.os") as os_mock:
        os_mock.getenv.return_value = ""
        yield os_mock


def _get_default_job(cloud: str) -> JobConfig:
    resources = JobResources(
        cloud=cloud,
        region="us-central1",
        zone=None,
        accelerators="A100-80GB",
        cpus="4",
        memory="64",
        instance_type=None,
        use_spot=True,
        disk_size=512,
        disk_tier="low",
    )
    return JobConfig(
        name="myjob",
        user="user",
        working_dir="./",
        num_nodes=2,
        resources=resources,
        envs={"var1": "val1"},
        file_mounts={
            "~/home/remote/path.bar": "~/local/path.bar",
            "~/home/remote/path2.txt": "~/local/path2.txt",
        },
        storage_mounts={
            "~/home/remote/path/gcs/": StorageMount(
                source="gs://mybucket/", store="gcs"
            )
        },
        setup=(
            "#SBATCH --gpus-per-task=8 \n#SBATCH --cpus-per-task=4\n"
            "pip install -r requirements.txt"
        ),
        run="./hello_world.sh",
    )


#
# Tests
#


def test_slurm_cluster_parse_cluster_name():
    assert SlurmCluster.parse_cluster_name("user@host") == SlurmCluster.ConnectionInfo(
        user="user", hostname="host"
    )
    assert SlurmCluster.parse_cluster_name(
        "user.-dotdash@192.168.0.1"
    ) == SlurmCluster.ConnectionInfo(user="user.-dotdash", hostname="192.168.0.1")


@pytest.mark.parametrize(
    "invalid_name",
    [
        "multiple@at@signs",
        "white space@hostname",
        "extra$!characters@hostname",
        "@nouser",
        "nohost@",
        "",
    ],
)
def test_slurm_cluster_parse_cluster_name_invalid(invalid_name):
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"Invalid cluster name: {invalid_name}. "
            "Must be in the format 'user@hostname'."
        ),
    ):
        SlurmCluster.parse_cluster_name(invalid_name)


def test_slurm_cluster_get_slurm_connections(mock_os):
    mock_os.getenv.return_value = "user@host1,user@host2"
    connections = SlurmCluster.get_slurm_connections()
    assert connections == [
        SlurmCluster.ConnectionInfo(user="user", hostname="host1"),
        SlurmCluster.ConnectionInfo(user="user", hostname="host2"),
    ]


def test_slurm_cluster_get_slurm_connections_whitespace(mock_os):
    mock_os.getenv.return_value = "user@host1 , user2@host2"
    connections = SlurmCluster.get_slurm_connections()
    assert connections == [
        SlurmCluster.ConnectionInfo(user="user", hostname="host1"),
        SlurmCluster.ConnectionInfo(user="user2", hostname="host2"),
    ]


def test_slurm_cluster_get_slurm_connections_empty(mock_os):
    mock_os.getenv.return_value = ""
    connections = SlurmCluster.get_slurm_connections()
    assert connections == []


def test_slurm_cluster_get_slurm_connections_skips_malformed(mock_os):
    mock_os.getenv.return_value = (
        "user1@host1,foob@@@ar, user2@host2 , \", ', user3@host3"
    )
    connections = SlurmCluster.get_slurm_connections()
    assert connections == [
        SlurmCluster.ConnectionInfo(user="user1", hostname="host1"),
        SlurmCluster.ConnectionInfo(user="user2", hostname="host2"),
        SlurmCluster.ConnectionInfo(user="user3", hostname="host3"),
    ]


def test_slurm_cluster_name(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("demand@einstein", mock_slurm_client)
    assert cluster.name() == "demand@einstein"

    cluster = SlurmCluster("user@192.168.0.1", mock_slurm_client)
    assert cluster.name() == "user@192.168.0.1"

    cluster = SlurmCluster("debug-scaling@a", mock_slurm_client)
    assert cluster.name() == "debug-scaling@a"

    cluster = SlurmCluster("1-.foo@2-.foobar", mock_slurm_client)
    assert cluster.name() == "1-.foo@2-.foobar"


def test_slurm_cluster_get_job_valid_id(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.get_job.return_value = JobStatus(
        id="myjob",
        name="some name",
        status="running",
        metadata="",
        cluster="mycluster",
        done=False,
        state=JobState.PENDING,
    )
    job = cluster.get_job("myjob")
    mock_slurm_client.get_job.assert_called_once_with("myjob")
    assert job is not None
    assert job.id == "myjob"
    assert job.cluster == "debug@host"


def test_slurm_cluster_get_job_not_found(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    job = cluster.get_job("myjob")
    mock_slurm_client.get_job.assert_called_once_with("myjob")
    assert job is None


def test_slurm_cluster_get_job_found(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.get_job.return_value = JobStatus(
        id="myjob",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="",
        done=False,
        state=JobState.RUNNING,
    )
    job = cluster.get_job("myjob")
    assert job is not None
    assert job.id == "myjob"
    assert job.cluster == "debug@host"


def test_slurm_cluster_get_jobs_nonempty(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.list_jobs.return_value = [
        JobStatus(
            id="myjob",
            name="some name",
            status="running",
            metadata="",
            cluster="mycluster",
            done=False,
            state=JobState.PENDING,
        ),
        JobStatus(
            id="job2",
            name="some",
            status="running",
            metadata="",
            cluster="mycluster",
            done=False,
            state=JobState.PENDING,
        ),
        JobStatus(
            id="final job",
            name="name3",
            status="running",
            metadata="",
            cluster="mycluster",
            done=False,
            state=JobState.PENDING,
        ),
    ]
    jobs = cluster.get_jobs()
    mock_slurm_client.list_jobs.assert_called_once_with()
    expected_jobs = [
        JobStatus(
            id="myjob",
            name="some name",
            status="running",
            metadata="",
            cluster="debug@host",
            done=False,
            state=JobState.PENDING,
        ),
        JobStatus(
            id="job2",
            name="some",
            status="running",
            metadata="",
            cluster="debug@host",
            done=False,
            state=JobState.PENDING,
        ),
        JobStatus(
            id="final job",
            name="name3",
            status="running",
            metadata="",
            cluster="debug@host",
            done=False,
            state=JobState.PENDING,
        ),
    ]
    assert jobs == expected_jobs


def test_slurm_cluster_get_jobs_empty(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.list_jobs.return_value = []
    jobs = cluster.get_jobs()
    mock_slurm_client.list_jobs.assert_called_once_with()
    expected_jobs = []
    assert jobs == expected_jobs


def test_slurm_cluster_cancel_job(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("prod@host", mock_slurm_client)
    mock_slurm_client.get_job.return_value = JobStatus(
        id="job2",
        name="some",
        status="running",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job_status = cluster.cancel_job("job2")
    expected_status = JobStatus(
        id="job2",
        name="some",
        status="running",
        metadata="",
        cluster="prod@host",
        done=False,
        state=JobState.PENDING,
    )
    mock_slurm_client.cancel.assert_called_once_with(
        "job2",
    )
    assert job_status == expected_status


def test_slurm_cluster_cancel_job_fails(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("prod@host", mock_slurm_client)
    mock_slurm_client.list_jobs.return_value = [
        JobStatus(
            id="job2",
            name="some",
            status="running",
            metadata="",
            cluster="debug@host",
            done=False,
            state=JobState.PENDING,
        ),
    ]
    with pytest.raises(RuntimeError):
        _ = cluster.cancel_job("myjobid")


def test_slurm_cluster_run_job(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="mycluster",
        done=False,
        state=JobState.PENDING,
    )
    expected_status = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job_status = cluster.run_job(_get_default_job("slurm"))
    mock_slurm_client.put_recursive.assert_has_calls(
        [
            call(
                "./",
                "~/oumi_launcher/20241009_130424513094",
            ),
            call(
                "~/local/path.bar",
                "~/home/remote/path.bar",
            ),
            call(
                "~/local/path2.txt",
                "~/home/remote/path2.txt",
            ),
        ],
    )
    mock_slurm_client.run_commands.assert_has_calls(
        [
            call(["chmod +x ~/oumi_launcher/20241009_130424513094/oumi_job.sh"]),
        ]
    )
    job_script = (
        "#!/bin/bash\n#SBATCH --gpus-per-task=8 \n#SBATCH --cpus-per-task=4\n\n"
        "export var1=val1\n\n"
        "pip install -r requirements.txt\n./hello_world.sh\n"
    )
    mock_slurm_client.put.assert_called_once_with(
        job_script, "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    )
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        2,
        name="myjob",
        gres="gpu:A100-80GB:1",
        cpus_per_task="4",
        mem="64G",
    )
    mock_slurm_client.get_job.assert_called_with("1234")
    assert job_status == expected_status


def test_slurm_cluster_run_job_deletes_the_script_after_submitting(
    mock_datetime, mock_slurm_client
):
    """The script carries the job's env vars, so it must not stay on the cluster."""
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="mycluster",
        done=False,
        state=JobState.PENDING,
    )
    manager = Mock()
    manager.attach_mock(mock_slurm_client.submit_job, "submit_job")
    manager.attach_mock(mock_slurm_client.run_commands, "run_commands")

    cluster.run_job(_get_default_job("slurm"))

    script_path = "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    submit_index = [c[0] for c in manager.mock_calls].index("submit_job")
    assert (
        call.run_commands([f"rm -f {script_path}"])
        in manager.mock_calls[submit_index + 1 :]
    )


def test_slurm_cluster_run_job_deletes_the_script_when_submitting_fails(
    mock_datetime, mock_slurm_client
):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    mock_slurm_client.submit_job.side_effect = RuntimeError("Failed to submit job.")

    with pytest.raises(RuntimeError, match="Failed to submit job"):
        cluster.run_job(_get_default_job("slurm"))

    mock_slurm_client.run_commands.assert_called_with(
        ["rm -f ~/oumi_launcher/20241009_130424513094/oumi_job.sh"]
    )


def test_slurm_cluster_run_job_no_working_dir(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="mycluster",
        done=False,
        state=JobState.PENDING,
    )
    expected_status = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job_config = _get_default_job("slurm")
    job_config.working_dir = None
    job_config.file_mounts = {}
    job_status = cluster.run_job(job_config)
    mock_slurm_client.put_recursive.assert_not_called()
    mock_slurm_client.run_commands.assert_has_calls(
        [
            call(["mkdir -p ~/oumi_launcher/20241009_130424513094"]),
            call(["chmod +x ~/oumi_launcher/20241009_130424513094/oumi_job.sh"]),
        ]
    )
    job_script = (
        "#!/bin/bash\n#SBATCH --gpus-per-task=8 \n#SBATCH --cpus-per-task=4\n\n"
        "export var1=val1\n\n"
        "pip install -r requirements.txt\n./hello_world.sh\n"
    )
    mock_slurm_client.put.assert_called_once_with(
        job_script, "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    )
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        2,
        name="myjob",
        gres="gpu:A100-80GB:1",
        cpus_per_task="4",
        mem="64G",
    )
    mock_slurm_client.get_job.assert_called_with("1234")
    assert job_status == expected_status


def test_slurm_cluster_run_job_with_polling_succeeds(
    mock_time, mock_datetime, mock_slurm_client
):
    mock_time.sleep.side_effect = [None, None, None, None, None]
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_failed_cmd = Mock()
    mock_failed_cmd.exit_code = 1
    mock_slurm_client.run_commands.side_effect = [
        mock_failed_cmd,
        mock_successful_cmd,
        mock_successful_cmd,
        mock_successful_cmd,
    ]
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.side_effect = [
        None,
        None,
        JobStatus(
            id="1234",
            name="some name",
            status="RUNNING",
            metadata="",
            cluster="mycluster",
            done=False,
            state=JobState.PENDING,
        ),
    ]
    expected_status = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job_status = cluster.run_job(_get_default_job("slurm"))
    mock_slurm_client.put_recursive.assert_has_calls(
        [
            call(
                "./",
                "~/oumi_launcher/20241009_130424513094",
            ),
            call(
                "~/local/path.bar",
                "~/home/remote/path.bar",
            ),
            call(
                "~/local/path2.txt",
                "~/home/remote/path2.txt",
            ),
        ],
    )
    mock_slurm_client.run_commands.assert_has_calls(
        [
            call(["chmod +x ~/oumi_launcher/20241009_130424513094/oumi_job.sh"]),
        ]
    )
    job_script = (
        "#!/bin/bash\n#SBATCH --gpus-per-task=8 \n#SBATCH --cpus-per-task=4\n\n"
        "export var1=val1\n\n"
        "pip install -r requirements.txt\n./hello_world.sh\n"
    )
    mock_slurm_client.put.assert_called_once_with(
        job_script, "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    )
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        2,
        name="myjob",
        gres="gpu:A100-80GB:1",
        cpus_per_task="4",
        mem="64G",
    )
    mock_slurm_client.get_job.assert_has_calls(
        [call("1234"), call("1234"), call("1234")]
    )
    mock_time.sleep.assert_has_calls([call(5), call(5)])
    assert job_status == expected_status


def test_slurm_cluster_run_job_no_name(mock_datetime, mock_slurm_client):
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="mycluster",
        done=False,
        state=JobState.PENDING,
    )
    expected_status = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job = _get_default_job("slurm")
    job.name = None
    with patch("oumi.launcher.clusters.slurm_cluster.uuid") as mock_uuid:
        mock_hex = Mock()
        mock_hex.hex = "1-2-3"
        mock_uuid.uuid1.return_value = mock_hex
        job_status = cluster.run_job(job)
    mock_slurm_client.put_recursive.assert_has_calls(
        [
            call(
                "./",
                "~/oumi_launcher/20241009_130424513094",
            ),
            call(
                "~/local/path.bar",
                "~/home/remote/path.bar",
            ),
            call(
                "~/local/path2.txt",
                "~/home/remote/path2.txt",
            ),
        ],
    )
    mock_slurm_client.run_commands.assert_has_calls(
        [
            call(["chmod +x ~/oumi_launcher/20241009_130424513094/oumi_job.sh"]),
        ]
    )
    job_script = (
        "#!/bin/bash\n#SBATCH --gpus-per-task=8 \n#SBATCH --cpus-per-task=4\n\n"
        "export var1=val1\n\n"
        "pip install -r requirements.txt\n./hello_world.sh\n"
    )
    mock_slurm_client.put.assert_called_once_with(
        job_script, "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    )
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        2,
        name="1-2-3",
        gres="gpu:A100-80GB:1",
        cpus_per_task="4",
        mem="64G",
    )
    mock_slurm_client.get_job.assert_called_with("1234")
    assert job_status == expected_status


def test_slurm_cluster_run_job_no_mounts(mock_datetime, mock_slurm_client):
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="mycluster",
        done=False,
        state=JobState.PENDING,
    )
    expected_status = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job = _get_default_job("slurm")
    job.file_mounts = {}
    job_status = cluster.run_job(job)
    mock_slurm_client.put_recursive.assert_has_calls(
        [
            call(
                "./",
                "~/oumi_launcher/20241009_130424513094",
            ),
        ],
    )
    mock_slurm_client.run_commands.assert_has_calls(
        [
            call(["chmod +x ~/oumi_launcher/20241009_130424513094/oumi_job.sh"]),
        ]
    )
    job_script = (
        "#!/bin/bash\n#SBATCH --gpus-per-task=8 \n#SBATCH --cpus-per-task=4\n\n"
        "export var1=val1\n\n"
        "pip install -r requirements.txt\n./hello_world.sh\n"
    )
    mock_slurm_client.put.assert_called_once_with(
        job_script, "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    )
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        2,
        name="myjob",
        gres="gpu:A100-80GB:1",
        cpus_per_task="4",
        mem="64G",
    )
    mock_slurm_client.get_job.assert_called_with("1234")
    assert job_status == expected_status


def test_slurm_cluster_run_job_no_pbs(mock_datetime, mock_slurm_client):
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="mycluster",
        done=False,
        state=JobState.PENDING,
    )
    expected_status = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job = _get_default_job("slurm")
    job.file_mounts = {}
    job.setup = "small setup"
    job.run = "./hello_world.sh"
    job_status = cluster.run_job(job)
    mock_slurm_client.put_recursive.assert_has_calls(
        [
            call(
                "./",
                "~/oumi_launcher/20241009_130424513094",
            ),
        ],
    )
    mock_slurm_client.run_commands.assert_has_calls(
        [
            call(["chmod +x ~/oumi_launcher/20241009_130424513094/oumi_job.sh"]),
        ]
    )
    job_script = "#!/bin/bash\n\nexport var1=val1\n\nsmall setup\n./hello_world.sh\n"
    mock_slurm_client.put.assert_called_once_with(
        job_script, "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    )
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        2,
        name="myjob",
        gres="gpu:A100-80GB:1",
        cpus_per_task="4",
        mem="64G",
    )
    mock_slurm_client.get_job.assert_called_with("1234")
    assert job_status == expected_status


def test_slurm_cluster_run_job_no_setup(mock_datetime, mock_slurm_client):
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="mycluster",
        done=False,
        state=JobState.PENDING,
    )
    expected_status = JobStatus(
        id="1234",
        name="some name",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job = _get_default_job("slurm")
    job.file_mounts = {}
    job.setup = None
    job.run = "./hello_world.sh"
    job_status = cluster.run_job(job)
    mock_slurm_client.put_recursive.assert_has_calls(
        [
            call(
                "./",
                "~/oumi_launcher/20241009_130424513094",
            ),
        ],
    )
    mock_slurm_client.run_commands.assert_has_calls(
        [
            call(["chmod +x ~/oumi_launcher/20241009_130424513094/oumi_job.sh"]),
        ]
    )
    job_script = "#!/bin/bash\n\nexport var1=val1\n\n./hello_world.sh\n"
    mock_slurm_client.put.assert_called_once_with(
        job_script, "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    )
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        2,
        name="myjob",
        gres="gpu:A100-80GB:1",
        cpus_per_task="4",
        mem="64G",
    )
    mock_slurm_client.get_job.assert_called_with("1234")
    assert job_status == expected_status


def test_slurm_cluster_run_job_fails(mock_time, mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.submit_job.return_value = "234"
    # get_job returns None for the submitted id — fixture default already covers this.
    with pytest.raises(RuntimeError):
        _ = cluster.run_job(_get_default_job("slurm"))
    mock_time.sleep.assert_has_calls([call(5), call(5), call(5)])


def _running_status(job_id: str, done: bool = False) -> JobStatus:
    return JobStatus(
        id=job_id,
        name="myjob",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=done,
        state=JobState.RUNNING,
    )


def test_slurm_cluster_allocate(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = _running_status("1234")
    job = _get_default_job("slurm")
    job.run = "#SBATCH --time=01:00:00\n./hello_world.sh"

    assert cluster.allocate(job) == _running_status("1234")

    # The job's setup and #SBATCH directives are kept, after the creation of the
    # node-local directory; its run commands are replaced by the wait for
    # `start_job`.
    allocation_script = (
        "#!/bin/bash\n#SBATCH --gpus-per-task=8 \n#SBATCH --cpus-per-task=4\n"
        "#SBATCH --time=01:00:00\n\n"
        "export var1=val1\n\n"
        f"{_ALLOCATION_SETUP}\n"
        "pip install -r requirements.txt\n"
        f"{_ALLOCATION_RUN}\n"
    )
    mock_slurm_client.put.assert_called_once_with(
        allocation_script, "~/oumi_launcher/20241009_130424513094/oumi_job.sh"
    )
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        2,
        name="myjob",
        gres="gpu:A100-80GB:1",
        cpus_per_task="4",
        mem="64G",
    )


def test_slurm_cluster_allocate_invalid_job(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    job = _get_default_job("slurm")
    job.user = None
    with pytest.raises(ValueError, match="User must be provided"):
        cluster.allocate(job)
    mock_slurm_client.submit_job.assert_not_called()


def test_slurm_cluster_start_job(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.get_job.return_value = _running_status("1234")
    mock_slurm_client.run_commands.return_value = Mock(exit_code=0)

    assert cluster.start_job("1234", _get_default_job("slurm")) == _running_status(
        "1234"
    )

    staging = "~/oumi_launcher/allocation_1234"
    mock_slurm_client.put_recursive.assert_has_calls(
        [
            call("./", staging),
            call("~/local/path.bar", "~/home/remote/path.bar"),
            call("~/local/path2.txt", "~/home/remote/path2.txt"),
        ]
    )
    job_script = (
        "#!/bin/bash\n#SBATCH --gpus-per-task=8 \n#SBATCH --cpus-per-task=4\n\n"
        "export var1=val1\n\n"
        "pip install -r requirements.txt\n./hello_world.sh\n"
    )
    mock_slurm_client.put.assert_called_once_with(job_script, f"{staging}/oumi_job.sh")
    # The ready marker is broadcast only after the archive, both into the
    # allocation's directory. Either way, the broadcast files are removed from the
    # controller and the staged script is emptied of its env vars.
    sbcast = "sbcast --force --jobid=1234"
    mock_slurm_client.run_commands.assert_called_once_with(
        [
            f"tar -czhf {staging}/oumi_file_mounts.tgz -C / "
            '"${HOME#/}"/home/remote/path.bar "${HOME#/}"/home/remote/path2.txt'
            f" && tar -czf {staging}.tgz -C {staging} ."
            " && (for i in $(seq 12); do"
            f" {sbcast} {staging}.tgz /tmp/oumi_allocation_1234/job.tgz && exit 0;"
            " sleep 5; done; exit 1)"
            f" && touch {staging}.ready"
            f" && {sbcast} {staging}.ready /tmp/oumi_allocation_1234/ready",
            "status=$?",
            f"rm -f {staging}.tgz {staging}.ready",
            f": > {staging}/oumi_job.sh",
            "exit $status",
        ]
    )
    mock_slurm_client.submit_job.assert_not_called()


def test_slurm_cluster_start_job_without_file_mounts(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.get_job.return_value = _running_status("1234")
    mock_slurm_client.run_commands.return_value = Mock(exit_code=0)
    job = _get_default_job("slurm")
    job.file_mounts = {}

    cluster.start_job("1234", job)

    commands = mock_slurm_client.run_commands.call_args.args[0]
    assert "oumi_file_mounts" not in commands[0]
    assert commands[0].startswith("tar -czf ~/oumi_launcher/allocation_1234.tgz")


@pytest.mark.parametrize(
    "remote_path,expected",
    [
        ("~", '"${HOME#/}"'),
        ("~/a/b", '"${HOME#/}"/a/b'),
        ("/abs/c", "abs/c"),
        ("rel/d", '"${HOME#/}"/rel/d'),
    ],
)
def test_from_root(remote_path, expected):
    assert _from_root(remote_path) == expected


def _run_allocation(job_id: str, start_job: str) -> subprocess.CompletedProcess:
    """Runs an allocation's own commands, with `start_job` run in between."""
    script = "\n".join([_ALLOCATION_SETUP, start_job, _ALLOCATION_RUN])
    return subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "SLURM_JOB_ID": job_id, "SLURM_JOB_NUM_NODES": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_create_job_script_exports_env_values_literally(tmp_path):
    marker = tmp_path / "injected"
    value = f'key; touch {marker} $(id) "quoted"'
    job = JobConfig(envs={"SECRET": value}, run='printf %s "$SECRET"')

    result = subprocess.run(
        ["bash", "-c", _create_job_script(job)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.stdout == value
    assert not marker.exists()


def test_allocation_runs_the_broadcast_job_and_removes_its_directory(tmp_path):
    job_id = f"test{uuid.uuid4().hex}"
    (tmp_path / "oumi_job.sh").write_text("echo ran in $PWD; exit 3\n")
    start_job = f'tar -czf "$job_dir/job.tgz" -C {tmp_path} . && touch "$job_dir/ready"'

    result = _run_allocation(job_id, start_job)

    job_dir = f"/tmp/oumi_allocation_{job_id}"
    assert result.returncode == 3
    assert f"ran in {job_dir}/work" in result.stdout
    assert not os.path.exists(job_dir)


def test_allocation_refuses_a_directory_that_exists(tmp_path):
    job_id = f"test{uuid.uuid4().hex}"
    job_dir = f"/tmp/oumi_allocation_{job_id}"
    os.symlink(tmp_path, job_dir)
    try:
        result = _run_allocation(job_id, "echo started")
        assert result.returncode == 1
        assert "started" not in result.stdout
        assert os.path.islink(job_dir)
    finally:
        os.unlink(job_dir)


def test_allocation_refuses_a_symlinked_ready_marker(tmp_path):
    job_id = f"test{uuid.uuid4().hex}"
    (tmp_path / "oumi_job.sh").write_text("echo ran\n")
    start_job = (
        f'tar -czf "$job_dir/job.tgz" -C {tmp_path} .'
        f' && ln -s {tmp_path}/oumi_job.sh "$job_dir/ready"'
    )

    result = _run_allocation(job_id, start_job)

    assert result.returncode == 1
    assert "ran" not in result.stdout
    assert not os.path.exists(f"/tmp/oumi_allocation_{job_id}")


def test_slurm_cluster_start_job_broadcast_fails(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.get_job.return_value = _running_status("1234")
    mock_slurm_client.run_commands.return_value = Mock(
        exit_code=1, stderr="sbcast: error"
    )
    with pytest.raises(RuntimeError, match="Failed to start job. stderr: sbcast"):
        cluster.start_job("1234", _get_default_job("slurm"))


def test_slurm_cluster_start_job_allocation_ended(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_slurm_client.get_job.return_value = _running_status("1234", done=True)
    with pytest.raises(RuntimeError, match="Allocation 1234 is not active."):
        cluster.start_job("1234", _get_default_job("slurm"))
    mock_slurm_client.put.assert_not_called()


def test_slurm_cluster_down(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug-scaling@host", mock_slurm_client)
    cluster.down()
    # Nothing to assert, this method is a no-op.


def test_slurm_cluster_stop(mock_datetime, mock_slurm_client):
    cluster = SlurmCluster("debug-scaling@host", mock_slurm_client)
    cluster.stop()
    # Nothing to assert, this method is a no-op.


#
# Resource → sbatch translation
#
@pytest.mark.parametrize(
    "accelerators, expected_gres",
    [
        ("H100:8", "gpu:H100:8"),
        ("H100", "gpu:H100:1"),
        ("A100-80GB:4", "gpu:A100-80GB:4"),
        (":8", "gpu:8"),
        ("8", "gpu:8"),
        ("  H100:2  ", "gpu:H100:2"),
        # SkyPilot "at least" modifier — accelerators behaves like cpus/memory.
        ("H100:8+", "gpu:H100:8"),
        ("8+", "gpu:8"),
        (" H100:8+ ", "gpu:H100:8"),
        (None, None),
        ("", None),
        ("   ", None),
        ("+", None),
    ],
)
def test_parse_accelerators_to_gres(accelerators, expected_gres):
    assert _parse_accelerators_to_gres(accelerators) == expected_gres


def test_resources_to_sbatch_kwargs_all_fields():
    kwargs = _resources_to_sbatch_kwargs(
        JobResources(
            cloud="slurm",
            accelerators="H100:8",
            cpus="16",
            memory="128",
        )
    )
    assert kwargs == {"gres": "gpu:H100:8", "cpus_per_task": "16", "mem": "128G"}


def test_resources_to_sbatch_kwargs_strips_skypilot_modifier():
    kwargs = _resources_to_sbatch_kwargs(
        JobResources(cloud="slurm", cpus="8+", memory="256+")
    )
    assert kwargs == {"cpus_per_task": "8", "mem": "256G"}


def test_resources_to_sbatch_kwargs_keeps_explicit_memory_unit():
    kwargs = _resources_to_sbatch_kwargs(JobResources(cloud="slurm", memory="32G"))
    assert kwargs == {"mem": "32G"}

    kwargs = _resources_to_sbatch_kwargs(JobResources(cloud="slurm", memory="2T"))
    assert kwargs == {"mem": "2T"}


def test_resources_to_sbatch_kwargs_empty():
    assert _resources_to_sbatch_kwargs(JobResources(cloud="slurm")) == {}


def test_slurm_cluster_run_job_skips_sbatch_resource_flags_when_unset(
    mock_datetime, mock_slurm_client
):
    """Cluster defaults take effect when ``JobResources`` doesn't pin GPU/CPU/mem."""
    cluster = SlurmCluster("debug@host", mock_slurm_client)
    mock_successful_cmd = Mock()
    mock_successful_cmd.exit_code = 0
    mock_slurm_client.run_commands.return_value = mock_successful_cmd
    mock_slurm_client.submit_job.return_value = "1234"
    mock_slurm_client.get_job.return_value = JobStatus(
        id="1234",
        name="x",
        status="RUNNING",
        metadata="",
        cluster="debug@host",
        done=False,
        state=JobState.PENDING,
    )
    job = JobConfig(
        name="bare",
        user="user",
        working_dir="./",
        num_nodes=1,
        resources=JobResources(cloud="slurm"),  # accelerators/cpus/memory all None
        envs={},
        run="./go.sh",
    )
    cluster.run_job(job)
    mock_slurm_client.submit_job.assert_called_once_with(
        "~/oumi_launcher/20241009_130424513094/oumi_job.sh",
        "~/oumi_launcher/20241009_130424513094",
        1,
        name="bare",
    )
