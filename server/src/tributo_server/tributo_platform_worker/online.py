"""One fixed, cluster-side command for a named Studio Serve application."""

import json
import os

from pydantic import Field, model_serializer, model_validator

from tributo._common.ray_options import RayOptions, scopes, serialize_ray_options
from tributo.exporting.bundle_reader import BundleReader
from tributo.exporting.models import BundleRef

from .contracts import Identifier, PlatformModel, read_deployment


class Command(PlatformModel):
    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, repr=False)

    @model_validator(mode="after")
    def _check_deployment(self) -> "Command":
        options = scopes(self.ray_options, "deployment")["deployment"]
        if set(options) & {
            "name",
            "num_replicas",
            "autoscaling_config",
            "user_config",
            "ray_actor_options",
            "deployment_actors",
            "placement_group_bundles",
            "request_router_config",
        }:
            raise ValueError("Managed service topology cannot be overridden")
        return self

    project: Identifier
    target: Identifier
    instance: str
    environment: str
    name: Identifier
    app: str
    route: str
    stop: bool
    previous: float | None
    replicas: int = Field(ge=1, le=32)
    bundle: BundleRef
    storage_profile: str | None = None


def inspect_app(details, cmd: Command, port: int):
    """Reject another configuration owner and overlapping application routes."""
    options = details.get("http_options")
    if options and (
        options.get("host") != "127.0.0.1"
        or options.get("port") != port
        or options.get("root_path")
    ):
        raise ValueError("Expected the configured loopback Serve proxy.")
    apps = details["applications"]
    for name, app in apps.items():
        if app.get("deployed_app_config") is not None:
            raise ValueError("Another controller owns this cluster.")
        path = app.get("route_prefix")
        if name == cmd.app:
            if path != cmd.route:
                raise ValueError("Application route changed.")
        elif path and (
            path == cmd.route
            or cmd.route.startswith(path.rstrip("/") + "/")
            or path.startswith(cmd.route + "/")
        ):
            raise ValueError("Overlapping application route.")
    return apps.get(cmd.app)


def verify_owner(app, previous):
    if app is None:
        if previous is not None:
            raise ValueError("The original application is missing.")
    elif previous is None or previous != app.get("last_deployed_time_s"):
        raise ValueError("The target changed outside this operation.")


def main():
    import ray
    from ray import serve
    from ray.job_submission import JobSubmissionClient

    from tributo.serving import start_serving, stop_serving

    cmd = Command.model_validate_json(os.environ["TRIBUTO_STUDIO_SERVICE"])
    deployment = read_deployment(os.environ["TRIBUTO_PLATFORM_CONFIG"])
    target = deployment.clusters[cmd.target]
    policy = target.serving
    if (
        not policy
        or deployment.project != cmd.project
        or (cmd.instance, cmd.environment) != (target.instance, target.environment)
        or cmd.route != f"/{policy.prefix}/{cmd.name}"
        or not cmd.app.startswith(policy.prefix + "-")
        or not policy.allows(cmd.bundle.canonical_uri)
    ):
        raise ValueError("The deployment is no longer authorized.")
    ray.init(address="auto")
    # Never initialize the SDK HTTP defaults on an unconfigured interface.
    client = JobSubmissionClient(target.dashboard)

    def observe():
        response = client._do_request(
            "GET", "/api/serve/applications/", timeout=(3, 10)
        )
        response.raise_for_status()
        return inspect_app(response.json(), cmd, policy.port)

    verify_owner(observe(), cmd.previous)
    if cmd.stop:
        if not stop_serving(cmd.app):
            raise RuntimeError("The application could not be stopped.")
    else:
        manifest, _ = BundleReader().read_manifest_with_bytes(
            cmd.bundle, storage_profile=cmd.storage_profile
        )
        if manifest.bundle_id != cmd.bundle.bundle_id:
            raise ValueError("Bundle identity mismatch.")
        serve.start(
            http_options={"host": "127.0.0.1", "port": policy.port},
            proxy_location="HeadOnly",
        )
        verify_owner(observe(), cmd.previous)
        start_serving(
            bundle_uri=cmd.bundle.canonical_uri,
            expected_manifest_sha256=cmd.bundle.manifest_sha256,
            role="inference",
            storage_profile=cmd.storage_profile,
            app_name=cmd.app,
            route_prefix=cmd.route,
            num_replicas=cmd.replicas,
            ray_options=dict(cmd.ray_options),
        )
    app = observe()
    if not cmd.stop and (not app or not app.get("last_deployed_time_s")):
        raise RuntimeError("Application revision is not observable.")
    print(
        "\nSTUDIO_SERVE_RESULT "
        + json.dumps(
            {"app": cmd.app, "revision": app["last_deployed_time_s"] if app else None}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
