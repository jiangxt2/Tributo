"""Real Ray Serve LLM streaming contract; requires a prepared LLM environment."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import httpx
import pytest

from tributo.serving.llm_runner import (
    get_llm_serving_status,
    start_llm_serving,
    stop_llm_serving,
)

pytestmark = [pytest.mark.integration, pytest.mark.manual_it]


def test_llm_streaming_lifecycle():
    config = json.loads(Path(os.environ["TRIBUTO_LLM_CONFIG"]).read_text())
    model_id = config["llm_configs"][0]["model_loading_config"]["model_id"]
    app_name = f"tributo-llm-it-{uuid.uuid4().hex}"
    route = f"/{app_name}"
    address = os.environ.get("RAY_ADDRESS", "auto")
    base_url = os.environ.get("SERVE_HTTP", "http://127.0.0.1:8000")
    try:
        start_llm_serving(
            config, app_name=app_name, route_prefix=route, ray_address=address
        )
        assert get_llm_serving_status(app_name, ray_address=address)["running"]
        with httpx.stream(
            "POST",
            f"{base_url}{route}/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 8,
                "stream": True,
            },
            timeout=120,
        ) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]
            events = [
                line for line in response.iter_lines() if line.startswith("data:")
            ]
        assert events[-1] == "data: [DONE]"
        chunks = [
            json.loads(line.removeprefix("data:").strip()) for line in events[:-1]
        ]
        assert any(
            choice.get("delta", {}).get("content")
            for chunk in chunks
            for choice in chunk.get("choices", [])
        )
    finally:
        stopped = stop_llm_serving(app_name, ray_address=address)
    assert stopped
    assert not get_llm_serving_status(app_name, ray_address=address)["running"]
