#!/bin/bash
# Use only a clean, disposable project and images already present on this host.
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export RAY_USAGE_STATS_ENABLED=0
root="$(git rev-parse --show-toplevel)"
cd "$root"
temp="$(mktemp -d /tmp/ts-it-XXXXXX)"
owned=0
members() {
  if [[ $1 == container ]]; then
    docker container ls -aq --filter "label=com.docker.compose.project=$project"
  else
    docker "$1" ls -q --filter "label=com.docker.compose.project=$project"
  fi
}
cleanup() {
  code=$?
  trap - EXIT
  set +e
  if [[ $owned == 1 ]]; then
    "${compose[@]}" down --volumes --timeout 10 || code=1
    for type in container network volume; do
      remaining="$(members "$type")" || code=1
      if [[ -n $remaining ]]; then echo "Remaining $type: $remaining"; code=1; fi
    done
    docker ps -a --format '{{.ID}} {{.Names}} {{.Image}} {{.State}}' > "$temp/after" || code=1
    diff -u "$temp/before" "$temp/after" || echo 'Pre-existing container inventory changed, review separately.'
    snapshot || code=1
  fi
  if command -v trash >/dev/null && command -v lsof >/dev/null; then
    in_use="$(lsof -t +D "$temp" 2>/dev/null)"
    if [[ -z $in_use ]]; then trash "$temp" || code=1; else code=1; fi
  else
    code=1
  fi
  if [[ -d $temp ]]; then echo "Check retained test directory: $temp"; code=1; fi
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
echo "Test directory: $temp"
export TRIBUTO_TEST_RAY_TMPDIR="$temp" TRIBUTO_TEST_INFERENCE_ROWS=1024
export PYTHONPATH="$root/server/src:$root/src:$root/server/examples/docker:$root"
project="studio-cluster-$(basename "$temp" | tr '[:upper:]' '[:lower:]')"
export COMPOSE_PROJECT_NAME="$project"
compose=(docker compose -p "$project" -f server/examples/docker/compose.yml -f "$temp/db.json")
for type in container network volume; do
  initial="$(members "$type")"
  test -z "$initial"
done
for img in apache/doris:fe-4.0.6 apache/doris:be-4.0.6 clickhouse/clickhouse-server:26.8.1.2041 minio/minio:RELEASE.2025-09-07T16-13-09Z postgres:16.14; do
  docker image inspect "$img" --format '{{.Id}} {{.Architecture}}'
done
docker ps -a --format '{{.ID}} {{.Names}} {{.Image}} {{.State}}' > "$temp/before"
snapshot() {
  docker image ls --filter dangling=true --format '{{.ID}}' | sort -u
  docker system df
}
snapshot
docker network ls -q > "$temp/networks"
while IFS= read -r network; do
  docker network inspect "$network" --format '{{range .IPAM.Config}}{{.Subnet}} {{end}}'
done < "$temp/networks" > "$temp/subnets"
if grep -Fq '172.29.215.0/24' "$temp/subnets"; then
  echo "The Studio example network is in use."; exit 1
fi
CLICKHOUSE_SECRET="$(python -c 'import secrets;print(secrets.token_hex(16))')"
export CLICKHOUSE_SECRET
DORIS_SECRET="$(python -c 'import secrets;print(secrets.token_hex(16))')"
export DORIS_SECRET
S3_USER="$(python -c 'import secrets;print(secrets.token_hex(9))')"
export S3_USER
S3_SECRET="$(python -c 'import secrets;print(secrets.token_hex(16))')"
export S3_SECRET
CATALOG_SECRET="$(python -c 'import secrets;print(secrets.token_hex(16))')"
export CATALOG_SECRET
POSTGRES_PASSWORD="$(python -c 'import secrets;print(secrets.token_hex(16))')"
export POSTGRES_PASSWORD
printf '%s\n' '{"services":{"pg":{"image":"postgres:16.14","pull_policy":"never","environment":["POSTGRES_PASSWORD"],"ports":["127.0.0.1::5432"]}}}' > "$temp/db.json"
owned=1
"${compose[@]}" up -d --pull never --no-build pg fe be clickhouse minio
TRIBUTO_TEST_PLATFORM_POSTGRES="postgresql://postgres:$POSTGRES_PASSWORD@$("${compose[@]}" port pg 5432)/postgres"
export TRIBUTO_TEST_PLATFORM_POSTGRES
python -B - <<'PY'
from contextlib import closing
import os,time
from pathlib import Path
import psycopg,pymysql,clickhouse_connect,boto3
from seed import data,doris,clickhouse,s3
from environment import ENDPOINT
env=os.environ
for n in range(90):
    try:
        with psycopg.connect(env["TRIBUTO_TEST_PLATFORM_POSTGRES"],connect_timeout=3): pass
        with pymysql.connect(host="127.0.0.1",port=19030,user="root",connect_timeout=3,read_timeout=4) as db, db.cursor(pymysql.cursors.DictCursor) as cur:
            cur.execute("SHOW BACKENDS")
            if not any(str(r["Alive"]).lower()=="true" for r in cur.fetchall()): raise RuntimeError("BE")
        with clickhouse_connect.get_client(host="127.0.0.1",port=18123,username="studio",password=env["CLICKHOUSE_SECRET"]) as client:
            assert client.command("SELECT 1")==1
        with closing(boto3.client("s3",endpoint_url=ENDPOINT,aws_access_key_id=env["S3_USER"],aws_secret_access_key=env["S3_SECRET"])) as client:
            client.list_buckets()
        break
    except Exception as exc:
        if n%10==0:print("Waiting for fixtures",type(exc).__name__,flush=True)
        time.sleep(2)
else: raise RuntimeError("Database readiness timeout")
parts=[(name,table.slice(0,1024)) for name,table in data(Path(env["TRIBUTO_TEST_RAY_TMPDIR"])) if name in ("train","inference")]
import pyarrow.parquet as pq
pq.write_table(dict(parts)["inference"],Path(env["TRIBUTO_TEST_RAY_TMPDIR"])/"oracle.parquet")
doris(env,parts,preserve_float32=True)
for task in (clickhouse,s3):
    task(env,parts)
    print(task.__name__,"ready",flush=True)
PY
TRIBUTO_PLATFORM_CREDENTIAL_DORIS="$(python -c 'import json,os;print(json.dumps(dict(username="studio",password=os.environ["DORIS_SECRET"])))')"
export TRIBUTO_PLATFORM_CREDENTIAL_DORIS
TRIBUTO_PLATFORM_CREDENTIAL_CLICKHOUSE="$(python -c 'import json,os;print(json.dumps(dict(username="studio",password=os.environ["CLICKHOUSE_SECRET"])))')"
export TRIBUTO_PLATFORM_CREDENTIAL_CLICKHOUSE
TRIBUTO_STORAGE_PROFILE_MINIO="$(python -c 'import json,os;print(json.dumps(dict(endpoint="http://127.0.0.1:19000",region="us-east-1",access_key_id=os.environ["S3_USER"],secret_access_key=os.environ["S3_SECRET"],use_ssl=False,path_style=True)))')"
export TRIBUTO_STORAGE_PROFILE_MINIO
python -m pytest --tb=short -s -v server/integration/test_distributed_prediction.py
