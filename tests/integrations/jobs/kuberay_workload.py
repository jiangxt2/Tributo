"""Minimal RayJob entrypoint for the KubeRay submission test."""

import sys
import time

import ray


def main() -> None:
    expected_nodes = int(sys.argv[1]) + 1
    ray.init(address="auto")
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            alive = [node for node in ray.nodes() if node["Alive"]]
            if len(alive) == expected_nodes:
                print("TRIBUTO_KUBERAY_SUBMISSION_OK", flush=True)
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"expected {expected_nodes} active Ray nodes")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
