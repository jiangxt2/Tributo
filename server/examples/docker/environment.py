"""Load the isolated Studio demo credentials without putting them on command lines."""

import json
import os
import secrets
import sys
from pathlib import Path

ENV = Path(__file__).with_name(".env")
ENDPOINT = "http://127.0.0.1:19000"
CATALOG = "http://127.0.0.1:19001/iceberg"
BUCKET = "tributo-studio"
WAREHOUSE = f"s3://{BUCKET}/warehouse"


def configure():
    os.environ["PYICEBERG_HOME"] = str(ENV.parent / "iceberg")
    if not ENV.exists():
        with open(
            os.open(ENV, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
        ) as stream:
            for name in (
                "S3_USER",
                "S3_SECRET",
                "CLICKHOUSE_SECRET",
                "DORIS_SECRET",
                "CATALOG_SECRET",
            ):
                print(
                    name + "=" + secrets.token_hex(9 if name == "S3_USER" else 20),
                    file=stream,
                )
    values = dict(line.split("=", 1) for line in ENV.read_text().splitlines() if line)
    for name in ("DORIS", "CLICKHOUSE"):
        os.environ["TRIBUTO_PLATFORM_CREDENTIAL_" + name] = json.dumps(
            {"username": "studio", "password": values[name + "_SECRET"]}
        )
    os.environ["TRIBUTO_STORAGE_PROFILE_MINIO"] = json.dumps(
        {
            "endpoint": ENDPOINT,
            "region": "us-east-1",
            "access_key_id": values["S3_USER"],
            "secret_access_key": values["S3_SECRET"],
            "use_ssl": False,
            "path_style": True,
        }
    )
    return values


if __name__ == "__main__":
    configure()
    if len(sys.argv) > 1:
        os.execvp(sys.argv[1], sys.argv[1:])
