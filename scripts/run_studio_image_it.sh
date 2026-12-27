#!/usr/bin/env bash
# Exercise an already built image. Never pull, rebuild or remove the candidate.
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

cd "$(dirname "${BASH_SOURCE[0]}")/.."
image=${TRIBUTO_STUDIO_IMAGE:?Set TRIBUTO_STUDIO_IMAGE to the local Studio image}
image_id=$(docker image inspect --format '{{.Id}}' "$image")
evidence=$(mktemp -d "${TMPDIR:-/tmp}/tributo-studio-image-it.XXXXXXXX")
echo "Studio validation logs: $evidence"
network=
volume=

snapshot() {
    docker image inspect --format '{{.Id}} {{.RepoTags}} {{.Size}}' "$image_id"
    docker image ls --filter dangling=true --no-trunc
    docker system df
}

cleanup() {
    local status=$? file id
    trap - EXIT INT TERM
    for file in "$evidence"/*.cid; do
        [[ -s "$file" ]] || continue
        id=$(cat "$file")
        docker logs "$id" >"$file.log" 2>&1 || status=1
        docker container rm -f "$id" || status=1
    done
    if [[ -n "$volume" ]]; then docker volume rm "$volume" || status=1; fi
    if [[ -n "$network" ]]; then docker network rm "$network" || status=1; fi
    snapshot >"$evidence/after.log" || status=1
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

snapshot >"$evidence/before.log"
network=$(docker network create "${evidence##*/}")
volume=$(docker volume create)
export TRIBUTO_STUDIO_IT_DIR="$evidence" TRIBUTO_STUDIO_IT_IMAGE="$image_id"
export TRIBUTO_STUDIO_IT_NETWORK="$network" TRIBUTO_STUDIO_IT_VOLUME="$volume"
uv run --locked --no-sync --offline python -m pytest -m manual_it -v -s \
    --junitxml="$evidence/results.xml" server/integration/test_studio_image.py \
    2>&1 | tee "$evidence/pytest.log"
