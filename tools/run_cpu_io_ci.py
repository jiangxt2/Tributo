"""Run the CPU-only Ray Jobs network-isolation check with local images."""

from __future__ import annotations

import argparse
import os
import platform
import secrets
import signal
import subprocess
import time
import tomllib
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

# The Ray image uses Python 3.13. Use CPU wheels matching the SDK's Torch
# version so the isolation test needs neither CUDA libraries nor a GPU.
_TORCH_CPU_HASHES = {
    "aarch64": "0b8f7d0423027ae8b90c7977c627f3379f325363a08224dffad9b4b2d684a83d",
    "x86_64": "3fbf9c9d1f3c10c2d59d04aca426dee9ccc6ceb32d255c61e93acc3b4f75fae6",
}


def _stage_dependencies(directory: Path) -> None:
    """Prepare one read-only S3 and DNN dependency overlay for both Ray nodes."""
    arch = platform.machine()
    if arch == "arm64":
        arch = "aarch64"
    lock = Path(__file__).resolve().parents[1] / "uv.lock"
    packages = {p["name"]: p for p in tomllib.loads(lock.read_text())["package"]}
    torch_version = packages["torch"]["version"]
    requirements = [
        f"torch @ https://download-r2.pytorch.org/whl/cpu/torch-{torch_version}"
        f"%2Bcpu-cp313-cp313-manylinux_2_28_{arch}.whl "
        f"--hash=sha256:{_TORCH_CPU_HASHES[arch]}"
    ]
    # The base image supplies Ray, NumPy and Arrow. Its S3 SDK predates
    # conditional writes, and the DNN and ONNX packages are absent.
    for name in (
        "boto3",
        "botocore",
        "jmespath",
        "python-dateutil",
        "s3transfer",
        "six",
        "urllib3",
        "ml-dtypes",
        "mpmath",
        "networkx",
        "onnx",
        "onnx-ir",
        "onnxruntime",
        "onnxscript",
        "safetensors",
        "sympy",
    ):
        package = packages[name]
        hashes = " ".join(f"--hash={wheel['hash']}" for wheel in package["wheels"])
        requirements.append(f"{name}=={package['version']} {hashes}")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--target",
            str(directory),
            "--python-version",
            "3.13",
            "--python-platform",
            f"{arch}-manylinux_2_28",
            "--only-binary",
            ":all:",
            "--no-deps",
            "--require-hashes",
            "-r",
            "-",
        ],
        input="\n".join(requirements),
        text=True,
        check=True,
        timeout=150,
    )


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
        _stage_dependencies(dependencies)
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
