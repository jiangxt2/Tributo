"""serving.streaming_deployment 单元测试。"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.requests import Request

from tributo.serving.streaming_deployment import StreamingInferenceService

# ---------------------------------------------------------------------------
# 测试用的具体子类
# ---------------------------------------------------------------------------


class DummyStreamingService(StreamingInferenceService):
    """用于测试基类的简单子类。"""

    def __init__(self) -> None:
        super().__init__()
        self._model_loaded = True
        self.received_input: dict | None = None

    async def _generate_stream(self, input_data: dict) -> AsyncGenerator[str, None]:
        """返回固定 token 流。"""
        self.received_input = input_data
        yield json.dumps({"choices": [{"delta": {"content": "Hello"}}]})
        yield json.dumps({"choices": [{"delta": {"content": " World"}}]})


# ---------------------------------------------------------------------------
# StreamingInferenceService 基类测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_format():
    """SSE 响应格式正确：data: 前缀 + [DONE] 结束标记。"""
    service = DummyStreamingService()

    # 构造 mock request
    mock_request = MagicMock(spec=Request, headers={})
    mock_request.json = AsyncMock(return_value={"prompt": "test"})

    response = await service(mock_request)

    # 收集所有 SSE 事件
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)

    # 验证格式
    assert len(chunks) == 3  # Hello + World + [DONE]
    assert chunks[0] == 'data: {"choices": [{"delta": {"content": "Hello"}}]}\n\n'
    assert chunks[1] == 'data: {"choices": [{"delta": {"content": " World"}}]}\n\n'
    assert chunks[2] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_invalid_json():
    """Invalid JSON 请求返回 400 错误。"""
    service = DummyStreamingService()

    mock_request = MagicMock(spec=Request, headers={})
    mock_request.json = AsyncMock(side_effect=ValueError("Invalid JSON"))

    response = await service(mock_request)

    assert response.status_code == 400
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)
    assert "Invalid JSON" in chunks[0]


@pytest.mark.asyncio
async def test_streaming_error():
    """流式生成过程中出错，返回错误信息。"""

    class ErrorStreamingService(StreamingInferenceService):
        def __init__(self) -> None:
            super().__init__()
            self._model_loaded = True

        async def _generate_stream(self, input_data: dict) -> AsyncGenerator[str, None]:
            raise RuntimeError("Model crashed")
            # 必须包含 yield，否则该函数会被识别为普通协程而非 async generator。
            yield  # pragma: no cover

    service = ErrorStreamingService()
    mock_request = MagicMock(spec=Request, headers={})
    mock_request.json = AsyncMock(return_value={"prompt": "test"})

    response = await service(mock_request)

    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)

    # 错误信息 + [DONE]
    assert any("Model crashed" in c for c in chunks)
    assert any("[DONE]" in c for c in chunks)


@pytest.mark.asyncio
async def test_health_model_loaded():
    """模型加载成功时 health 返回 healthy。"""
    service = DummyStreamingService()
    health = await service.health()

    assert health["status"] == "healthy"
    assert health["model_loaded"] is True


@pytest.mark.asyncio
async def test_health_model_not_loaded():
    """模型未加载时 health 返回 unhealthy。"""
    service = DummyStreamingService()
    service._model_loaded = False
    health = await service.health()

    assert health["status"] == "unhealthy"
    assert health["model_loaded"] is False


# ---------------------------------------------------------------------------
# U-01 ~ U-06：扩展测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_headers():
    """U-01: SSE 响应 Headers 正确性。"""
    service = DummyStreamingService()
    mock_request = MagicMock(spec=Request, headers={})
    mock_request.json = AsyncMock(return_value={"prompt": "test"})

    response = await service(mock_request)

    assert response.media_type == "text/event-stream"
    assert response.headers["Cache-Control"] == "no-cache"
    assert response.headers["Connection"] == "keep-alive"
    assert response.headers["X-Accel-Buffering"] == "no"


@pytest.mark.asyncio
async def test_openai_messages_format():
    """U-02: OpenAI messages 格式透传到 _generate_stream。"""
    service = DummyStreamingService()
    mock_request = MagicMock(spec=Request, headers={})
    mock_request.json = AsyncMock(
        return_value={
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ]
        }
    )

    response = await service(mock_request)
    async for _ in response.body_iterator:
        pass

    # 原始 messages 数据透传到 _generate_stream
    assert service.received_input is not None
    assert "messages" in service.received_input
    assert len(service.received_input["messages"]) == 2
    assert service.received_input["messages"][0]["content"] == "You are helpful."
    assert service.received_input["messages"][1]["content"] == "Hello"


@pytest.mark.asyncio
async def test_simple_prompt_format():
    """U-03: 简化 prompt 格式解析。"""
    service = DummyStreamingService()
    mock_request = MagicMock(spec=Request, headers={})
    mock_request.json = AsyncMock(return_value={"prompt": "直接输入"})

    response = await service(mock_request)
    async for _ in response.body_iterator:
        pass

    assert service.received_input is not None
    assert service.received_input["prompt"] == "直接输入"


@pytest.mark.asyncio
async def test_max_tokens_and_temperature_passthrough():
    """U-04: max_tokens / temperature 参数透传。"""

    class ParamCaptureService(StreamingInferenceService):
        def __init__(self) -> None:
            super().__init__()
            self._model_loaded = True
            self.captured: dict | None = None

        async def _generate_stream(self, input_data: dict) -> AsyncGenerator[str, None]:
            self.captured = input_data
            yield json.dumps({"choices": [{"delta": {"content": "ok"}}]})

    service = ParamCaptureService()
    mock_request = MagicMock(spec=Request, headers={})
    mock_request.json = AsyncMock(
        return_value={"prompt": "test", "max_tokens": 100, "temperature": 0.5}
    )

    response = await service(mock_request)
    async for _ in response.body_iterator:
        pass

    assert service.captured is not None
    assert service.captured["max_tokens"] == 100
    assert service.captured["temperature"] == 0.5


@pytest.mark.asyncio
async def test_chunk_concatenation():
    """U-05: 多 chunk 拼接等于完整结果。"""
    service = DummyStreamingService()
    mock_request = MagicMock(spec=Request, headers={})
    mock_request.json = AsyncMock(return_value={"prompt": "test"})

    response = await service(mock_request)

    contents = []
    async for chunk in response.body_iterator:
        line = chunk.strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            data = json.loads(line[6:])
            delta = data["choices"][0]["delta"]
            if "content" in delta:
                contents.append(delta["content"])

    assert "".join(contents) == "Hello World"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-sv", __file__]))
