"""Run the CPU-only Ray Jobs network-isolation check with local images."""

from __future__ import annotations

import argparse
import importlib.util
import os
import secrets
import shutil
import signal
import subprocess
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory


def _stage_s3_dependencies(directory: Path) -> None:
    # The Ray image predates S3 conditional writes. Use the project's locked
    # pure Python packages on both nodes without downloading in the containers.
    for name in ("boto3", "botocore", "dateutil", "jmespath", "s3transfer", "urllib3"):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("Run the CPU I/O test with the locked dev environment")
        source = Path(next(iter(spec.submodule_search_locations)))
        shutil.copytree(
            source, directory / name, ignore=shutil.ignore_patterns("__pycache__")
        )
    spec = importlib.util.find_spec("six")
    if spec is None or spec.origin is None:
        raise RuntimeError("The locked dev environment is missing six")
    shutil.copyfile(spec.origin, directory / "six.py")


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    wheel = parser.parse_args().wheel.resolve()
    if not wheel.is_file() or wheel.suffix != ".whl":
        parser.error("--wheel must point to a built Tributo Wheel")
    with TemporaryDirectory(prefix="tributo-cpu-io-deps-") as directory:
        dependencies = Path(directory)
        dependencies.chmod(0o755)
        _stage_s3_dependencies(dependencies)
        _run(wheel, directory)


def _stop(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def _run(wheel: Path, dependencies: str) -> None:
    repository = Path(__file__).resolve().parents[1]
    project = f"tributo-cpu-io-{uuid.uuid4().hex[:10]}"
    compose = [
        "docker",
        "compose",
        "--project-name",
        project,
        "--file",
        str(repository / "tests/integrations/docker-compose.cpu-io.yml"),
    ]
    env = {
        key: value
        for key, value in os.environ.items()
        if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
    }
    env["TRIBUTO_CPU_IO_ACCESS_KEY"] = secrets.token_hex(12)
    env["TRIBUTO_CPU_IO_SECRET_KEY"] = secrets.token_hex(24)
    env["TRIBUTO_CPU_IO_WHEEL_DIR"] = str(wheel.parent)
    env["TRIBUTO_CPU_IO_WHEEL"] = wheel.name
    env["TRIBUTO_CPU_IO_DEPS_DIR"] = dependencies
    try:
        subprocess.run(
            [*compose, "up", "--detach", "--no-build", "--pull", "never"],
            env=env,
            check=True,
            timeout=75,
        )
        for _ in range(45):
            probe = subprocess.run(
                [
                    *compose,
                    "exec",
                    "-T",
                    "cpu",
                    "python",
                    "-c",
                    "import urllib.request as u; "
                    "assert u.urlopen('http://storage:9000/minio/health/live', timeout=1).status == 200; "
                    "assert u.urlopen('http://127.0.0.1:8265/api/version', timeout=1).status == 200",
                ],
                env=env,
                capture_output=True,
                timeout=5,
            )
            if probe.returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError(
                "The Ray Jobs server and test object store did not become ready"
            )
        subprocess.run(
            [
                *compose,
                "exec",
                "-T",
                "cpu",
                "ray",
                "job",
                "submit",
                "--address=http://127.0.0.1:8265",
                '--entrypoint-label-selector={"tributo-pool":"cpu"}',
                "--",
                "python",
                "tests/integrations/jobs/cpu_io_isolation.py",
            ],
            env=env,
            check=True,
            timeout=210,
        )
    except Exception:
        subprocess.run(
            [*compose, "logs", "--tail", "40", "cpu", "compute"],
            env=env,
            check=False,
            timeout=20,
        )
        raise
    finally:
        subprocess.run(
            [*compose, "down", "--volumes", "--remove-orphans"],
            env=env,
            check=True,
            timeout=35,
        )


if __name__ == "__main__":
    main()
