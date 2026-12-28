"""Single-user Studio launch with a file database and an owned local Ray runtime."""

import json
import logging
import os
import socket
import sys
import tempfile
import threading
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import sqlalchemy as sa
import uvicorn
from filelock import FileLock, Timeout

from .app import create_app, validate_access_token
from .connections import Local
from .demo import seed_demo
from .platform_store import PlatformStore, database_engine, migrate
from .run_store import RunStore
from .training_controller import TrainingController
from .tributo_platform_worker.contracts import ClusterTarget, Deployment, PlatformError

_LOG = logging.getLogger(__name__)


def local_deployment(directory: Path) -> Deployment:
    try:
        outputs = json.loads(os.environ.get("TRIBUTO_STUDIO_DORIS_OUTPUTS", "{}"))
        target = ClusterTarget(
            dashboard="http://127.0.0.1:0",
            instance="studio-local",
            environment="host-cpu",
            kind="local",
            doris_outputs=outputs,
        )
    except ValueError:
        raise ValueError("Invalid TRIBUTO_STUDIO_DORIS_OUTPUTS.") from None
    return Deployment(
        project="local",
        sources={},
        prediction_output=directory / "predictions",
        clusters={"local": target},
    )


class LocalRuntime:
    def __init__(self, platform: PlatformStore, deployment: Deployment):
        self.deployment = deployment
        self.controller = TrainingController(RunStore(platform), deployment)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        """Called by execution entry points, never by catalog or validation reads."""
        import ray

        with self.lock:
            if self.thread is not None:
                return
            if ray.is_initialized():
                raise PlatformError(
                    "Start local Studio in a separate Python process.", 409
                )
            try:
                context = ray.init(
                    address="local",
                    include_dashboard=True,
                    dashboard_host="127.0.0.1",
                    dashboard_port=0,
                    _node_ip_address="127.0.0.1",
                    _temp_dir=tempfile.mkdtemp(
                        prefix="ts-", dir="/tmp" if sys.platform == "darwin" else None
                    ),
                    log_to_driver=False,
                )
                url = urlsplit(
                    "http://"
                    + context.address_info["webui_url"].removeprefix("http://")
                )
                if not url.port:
                    raise ValueError("Ray Jobs is unavailable")
                target = self.deployment.clusters["local"]
                self.deployment.clusters["local"] = target.model_copy(
                    update={"dashboard": f"http://127.0.0.1:{url.port}"}
                )
                thread = threading.Thread(
                    target=self.controller.run,
                    args=(self.stop,),
                    name="studio-controller",
                    daemon=True,
                )
                thread.start()
                self.thread = thread
            except Exception:
                ray.shutdown()
                _LOG.exception("Local Ray startup failed")
                raise PlatformError(
                    "Could not start local Ray. Check the Studio logs.", 503
                ) from None

    def close(self) -> None:
        if self.thread is None:
            return
        import ray

        self.stop.set()
        self.thread.join()
        ray.shutdown()


@contextmanager
def local_workspace(directory: Path, demo: bool):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = FileLock(directory / "studio.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise ValueError(
            "Another Studio process is using this data directory."
        ) from exc
    try:
        deployment = local_deployment(directory)
        for folder in ("models", "checkpoints", "predictions", "logs"):
            (directory / folder).mkdir(mode=0o700, exist_ok=True)
        engine = database_engine(
            sa.URL.create("sqlite", database=str(directory / "studio.db"))
        )
        try:
            migrate(engine)
            if demo:
                seed_demo(engine)
            store = PlatformStore(engine, deployment.project)
            root = str(directory.resolve())
            if not any(
                row.get("settings", {}).get("kind") == "local"
                and row["settings"].get("root") == root
                for row in store.list("connection")
            ):
                disk = Local(kind="local", name="Local Disk", root=root)
                store.save(
                    "connection",
                    {"name": disk.name, "settings": disk.model_dump(mode="json")},
                )
            target = deployment.clusters["local"]
            if not store.list("profile"):
                store.save(
                    "profile",
                    {
                        "name": "Local CPU",
                        "target": "local",
                        "kind": target.kind,
                        "instance": target.instance,
                        "environment": target.environment,
                    },
                )
            runtime = LocalRuntime(store, deployment)
            runtime.controller.store.interrupt_local_attempts()
            try:
                yield store, deployment, runtime
            finally:
                runtime.close()
        finally:
            engine.dispose()
    finally:
        lock.release()


def launch(
    directory: Path,
    port: int,
    demo: bool,
    browser: bool,
    dist: Path | None,
    *,
    container: bool = False,
) -> None:
    token = ""
    if container:
        # Validate before opening the workspace and keep the credential out
        # of the environment inherited by Ray workers.
        token = os.environ.pop("TRIBUTO_STUDIO_TOKEN", "")
        validate_access_token(token)
    assets = dist or Path(__file__).with_name("static")
    if not (assets / "index.html").is_file() and dist is None:
        assets = Path(__file__).resolve().parents[3] / "studio" / "dist"
    if not (assets / "index.html").is_file():
        raise ValueError(
            "Install a Studio wheel with assets or pass --studio-dist to a built frontend."
        )
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("0.0.0.0" if container else "127.0.0.1", port))
        with local_workspace(directory, demo) as (store, deployment, runtime):
            target = deployment.clusters["local"]
            environment = {
                "TRIBUTO_PLATFORM_CONFIG": deployment.model_dump_json(),
                "TRIBUTO_PLATFORM_INSTANCE": target.instance,
                "TRIBUTO_PLATFORM_ENVIRONMENT": target.environment,
                "PATH": str(Path(sys.executable).parent)
                + os.pathsep
                + os.environ.get("PATH", ""),
            }
            previous = {key: os.environ.get(key) for key in environment}
            os.environ.update(environment)
            try:
                app = create_app(
                    token,
                    assets,
                    store=store,
                    deployment=deployment,
                    local_preview=not container,
                    demo_enabled=demo,
                    start_runtime=runtime.start,
                    local_dir=directory,
                )
                url = f"http://127.0.0.1:{port}/"
                if container:
                    print(
                        f"Tributo Studio on container port {port}. "
                        "Open the published port on 127.0.0.1.",
                        flush=True,
                    )
                else:
                    print(f"Tributo Studio {url}", flush=True)
                listener.listen()
                if browser:
                    webbrowser.open(url)
                uvicorn.Server(uvicorn.Config(app, proxy_headers=False)).run(
                    sockets=[listener]
                )
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
