"""Ray Data HDFS file Bindings using PyArrow's public filesystem adapter."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlsplit, urlunsplit

import pyarrow as pa
import pyarrow.fs as pafs

from tributo.data.bindings._file import RayFileBinding
from tributo.data.bindings._file import importlib as importlib
from tributo.data.bindings._shared import ray_file_options
from tributo.data.engine_binding import BindingCompileRequest
from tributo.data.scan_plan import FileScan
from tributo.data.transform_compiler import CompiledPipeline


@dataclass(frozen=True)
class _RayHdfsNativePlan:
    dataset: Any
    input_schema: pa.Schema
    transforms: CompiledPipeline


class _RayHdfsFileBinding(RayFileBinding):
    filesystem_ids = frozenset({"hdfs"})
    native_plan_type = _RayHdfsNativePlan
    plan_includes_transport = False
    split_detail = "HDFS discovery and physical blocks are delegated to Ray Data"

    def _read_target(
        self, request: BindingCompileRequest, plan: FileScan
    ) -> tuple[str, dict[str, Any]]:
        filesystem, path = self._filesystem(plan.uri)
        return path, {
            "filesystem": filesystem,
            **ray_file_options(plan, request.read_options),
        }

    def _filesystem(self, uri: str) -> tuple[pafs.FileSystem, str]:
        try:
            filesystem, path = pafs.HadoopFileSystem.from_uri(uri)
            return cast(pafs.FileSystem, filesystem), cast(str, path)
        except OSError as error:
            if self.connector_id != "parquet" or not any(
                marker in str(error)
                for marker in ("Unable to load libhdfs", "Unable to load libjvm")
            ):
                raise
            parsed = urlsplit(uri)
            if parsed.scheme != "hdfs" or parsed.hostname is None:
                raise
            webhdfs_port_value = os.environ.get("TRIBUTO_HDFS_WEB_PORT")
            if webhdfs_port_value is None:
                raise
            webhdfs_port = int(webhdfs_port_value)
            from fsspec.implementations.webhdfs import WebHDFS

            data_proxy = None
            proxy_host = os.environ.get("TRIBUTO_HDFS_DATA_PROXY_HOST")
            if proxy_host:

                def data_proxy(url: str) -> str:
                    redirected = urlsplit(url)
                    netloc = proxy_host
                    if redirected.port is not None:
                        netloc = f"{netloc}:{redirected.port}"
                    return urlunsplit(
                        (
                            redirected.scheme,
                            netloc,
                            redirected.path,
                            redirected.query,
                            redirected.fragment,
                        )
                    )

            webhdfs = WebHDFS(
                parsed.hostname,
                port=webhdfs_port,
                user=os.environ.get("HADOOP_USER_NAME"),
                data_proxy=data_proxy,
            )
            return pafs.PyFileSystem(pafs.FSSpecHandler(webhdfs)), parsed.path or "/"


class RayHdfsParquetBinding(_RayHdfsFileBinding):
    connector_id = "parquet"
    reader_api = "ray.data.read_parquet"


class RayHdfsCsvBinding(_RayHdfsFileBinding):
    connector_id = "csv"
    reader_api = "ray.data.read_csv"
