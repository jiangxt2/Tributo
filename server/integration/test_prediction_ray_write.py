"""Exercise Ray Data's successful write result after a real task retry."""

import os
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import ray
from ray.cluster_utils import Cluster
from tributo_server.tributo_platform_worker.prediction import LocalParquetDatasink


@pytest.mark.timeout(65)
def test_ray_write_retry_excludes_abandoned_fragments(tmp_path, monkeypatch):
    class RetryOnce(LocalParquetDatasink):
        def write(self, blocks, ctx):
            result = super().write(blocks, ctx)
            marker = self.directory / "first-write"
            try:
                with marker.open("x") as stream:
                    stream.write(result[0].name)
            except FileExistsError:
                return result
            raise RuntimeError("Synthetic retry after writing a Parquet fragment.")

    ray_dir = os.environ["TRIBUTO_TEST_RAY_TMPDIR"]
    monkeypatch.setenv("RAY_TMPDIR", ray_dir)
    cluster = Cluster(shutdown_at_exit=False)
    try:
        cluster.add_node(
            num_cpus=2,
            include_dashboard=False,
            temp_dir=str(Path(ray_dir) / "ray"),
            node_ip_address="127.0.0.1",
        )
        ray.init(address=cluster.address)
        writer = RetryOnce(tmp_path, "zstd")
        ray.data.from_items([{"row_id": 17}], override_num_blocks=1).write_datasink(
            writer, ray_remote_args={"max_retries": 1, "retry_exceptions": True}
        )
        (fragment,) = writer.manifest.fragments
        abandoned = (tmp_path / "first-write").read_text()
        assert abandoned != fragment.name
        assert (tmp_path / abandoned).is_file()
        assert pq.read_table(tmp_path / fragment.name)["row_id"].to_pylist() == [17]
        assert writer.manifest.rows == 1
    finally:
        ray.shutdown()
        cluster.shutdown()
