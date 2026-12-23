import logging
import types

import pytest

from app.agents import frontend_developer
from app.agents.frontend_developer import (
    FrontendGenerationError,
    FrontendGenerationTruncatedError,
    generate_frontend,
)
from app.llm.ollama_client import OllamaClient, OllamaResponse, ollama_client

_ORIG_GENERATE = OllamaClient.generate


@pytest.mark.parametrize(
    ("done", "done_reason", "expected"),
    [
        (True, "stop", False),
        (True, "length", True),
        (True, " LENGTH ", True),
        (False, "stop", True),
        (False, None, True),
        (None, None, False),
    ],
)
def test_ollama_response_is_truncated(done, done_reason, expected):
    response = OllamaResponse(
        content="{}",
        done=done,
        done_reason=done_reason,
    )
    assert response.is_truncated is expected


def test_parse_chat_result_logs_metadata_without_print(caplog):
    client = OllamaClient()
    payload = {
        "message": {"content": "hello world"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 42,
        "eval_count": 15,
    }

    with caplog.at_level(logging.INFO, logger="app.llm.ollama_client"):
        parsed = client._parse_chat_result(payload)

    assert parsed == OllamaResponse(
        content="hello world",
        done=True,
        done_reason="stop",
        prompt_eval_count=42,
        eval_count=15,
    )
    assert "done_reason=stop" in caplog.text
    assert "prompt_tokens=42" in caplog.text
    assert "generated_tokens=15" in caplog.text
    assert any(
        record.name == "app.llm.ollama_client"
        and record.levelname == "INFO"
        and "done_reason=stop" in record.message
        and "generated_tokens=15" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("payload", "expected_message"),
    [
        (
            {"error": "model 'qwen2.5:3b' not found"},
            "model 'qwen2.5:3b' not found",
        ),
        (
            {"error": "runner terminated", "message": {"role": "assistant", "content": ""}},
            "runner terminated",
        ),
        (
            {},
            "missing 'message.content'",
        ),
        (
            {"done": True},
            "missing 'message.content'",
        ),
        (
            {"message": {}},
            "missing 'message.content'",
        ),
        (
            {"message": {"content": None}},
            "missing 'message.content'",
        ),
        (
            "unexpected-string",
            "expected a JSON object",
        ),
    ],
)
def test_parse_chat_result_raises_explicit_error_without_content(
    payload,
    expected_message,
):
    client = OllamaClient()

    with pytest.raises(ValueError, match=expected_message):
        client._parse_chat_result(payload)


@pytest.mark.asyncio
async def test_generate_preserves_str_contract(monkeypatch):
    client = OllamaClient()

    async def fake_generate_with_metadata(prompt, format=None, num_predict=2048):
        return OllamaResponse(
            content="plain string response",
            done=True,
            done_reason="stop",
            prompt_eval_count=10,
            eval_count=5,
        )

    monkeypatch.setattr(
        client,
        "generate",
        types.MethodType(_ORIG_GENERATE, client),
    )
    monkeypatch.setattr(
        client,
        "generate_with_metadata",
        fake_generate_with_metadata,
    )

    result = await client.generate("Say hi")

    assert isinstance(result, str)
    assert result == "plain string response"


@pytest.mark.asyncio
async def test_conftest_blocks_generate_and_generate_with_metadata():
    with pytest.raises(RuntimeError, match="Appel Ollama réel interdit"):
        await ollama_client.generate("test prompt")

    with pytest.raises(RuntimeError, match="Appel Ollama réel interdit"):
        await ollama_client.generate_with_metadata("test prompt")


@pytest.mark.asyncio
async def test_generate_frontend_detects_truncated_output(monkeypatch):
    async def fake_truncated(prompt, format=None, num_predict=2048):
        return OllamaResponse(
            content='{"package.json": "{\\"name\\":',
            done=True,
            done_reason="length",
            prompt_eval_count=120,
            eval_count=2048,
        )

    monkeypatch.setattr(
        frontend_developer.ollama_client,
        "generate_with_metadata",
        fake_truncated,
    )

    with pytest.raises(FrontendGenerationTruncatedError, match="truncated.*length"):
        await generate_frontend(
            requirements="Build a task app",
            architecture={"frontend": {"framework": "react", "components": ["App"]}},
            frontend_framework="react",
        )


@pytest.mark.asyncio
async def test_generate_frontend_raises_generation_error_on_invalid_json(monkeypatch):
    async def fake_invalid_json(prompt, format=None, num_predict=2048):
        return OllamaResponse(
            content="not valid json",
            done=True,
            done_reason="stop",
            prompt_eval_count=100,
            eval_count=20,
        )

    monkeypatch.setattr(
        frontend_developer.ollama_client,
        "generate_with_metadata",
        fake_invalid_json,
    )

    with pytest.raises(FrontendGenerationError, match="did not return valid JSON"):
        await generate_frontend(
            requirements="Build a task app",
            architecture={"frontend": {"framework": "react", "components": ["App"]}},
            frontend_framework="react",
        )
