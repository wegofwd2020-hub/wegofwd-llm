"""Registry: role resolution, the BYOK factory, and error cases. The factory
constructs providers without network I/O (Anthropic SDK client construction is
offline; the OpenAI-compatible provider takes an injected mock client)."""

from __future__ import annotations

import httpx
import pytest

from wegofwd_llm.anthropic_native import AnthropicNativeProvider
from wegofwd_llm.contract import LLMRequest
from wegofwd_llm.errors import LLMConfigurationError
from wegofwd_llm.openai_compatible import OpenAICompatibleProvider
from wegofwd_llm.registry import (
    PROVIDER_REGISTRY,
    available_providers,
    build_provider,
    resolve_role,
)


def test_registry_has_the_known_providers():
    assert set(available_providers()) == {
        "anthropic",
        "openai",
        "deepseek",
        "qwen",
        "qwen-intl",
        "gemma",
        "groq",
        "openrouter",
        "gemini",
        "zai",
    }


def test_qwen_regions_are_distinct_endpoints():
    """DashScope is region-split and the halves do not share credentials.

    A key issued in one region fails auth against the other's host, surfacing
    as LLMAuthError "qwen authentication failed" — indistinguishable from a bad
    key unless you already know the split exists. Pinning both URLs keeps a
    well-meaning consolidation of the two entries from silently reintroducing
    that misdiagnosis.
    """
    mainland = PROVIDER_REGISTRY["qwen"]
    intl = PROVIDER_REGISTRY["qwen-intl"]

    assert "dashscope.aliyuncs.com" in mainland.base_url
    assert "dashscope-intl.aliyuncs.com" in intl.base_url
    assert mainland.base_url != intl.base_url

    # Same vendor, so everything except the host must agree — a divergence here
    # means one region silently drifted from the other.
    assert mainland.default_model == intl.default_model
    assert mainland.managed_env_key == intl.managed_env_key
    assert mainland.capabilities == intl.capabilities

    # Only the endpoint actually called is claimed as verified.
    assert intl.model_verified is True
    assert mainland.model_verified is False


def test_qwen_declares_its_output_ceiling():
    """Left at 0 ("uncapped") the seam sends its 16384 default and DashScope
    rejects the request outright:

        HTTP 400 InternalError.Algo.InvalidParameter:
        "Range of max_tokens should be [1, 8192]"

    Measured live 2026-09-14 — 8192 succeeds, 16384 does not. The ceiling is a
    property of the model, so both regions carry it.
    """
    for provider_id in ("qwen", "qwen-intl"):
        assert PROVIDER_REGISTRY[provider_id].capabilities.max_output_tokens == 8192, provider_id


def test_anthropic_default_model_is_sonnet_not_opus():
    # ADR-005: Anthropic default stays claude-sonnet-4-6.
    assert PROVIDER_REGISTRY["anthropic"].default_model == "claude-sonnet-4-6"


def test_resolve_role_and_unknown_role():
    assert resolve_role("authoring") == ("anthropic", "claude-sonnet-4-6")
    with pytest.raises(LLMConfigurationError):
        resolve_role("nope")


def test_build_openai_compatible_with_injected_client():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        )
    )
    p = build_provider("deepseek", api_key="byok-key", http_client=client)
    assert isinstance(p, OpenAICompatibleProvider)
    assert p.provider_id == "deepseek"
    assert p.model == PROVIDER_REGISTRY["deepseek"].default_model
    # the injected transport is actually used
    assert p.generate(LLMRequest(prompt="q")).text == "ok"


def test_build_anthropic_returns_native_provider():
    p = build_provider("anthropic", api_key="sk-ant-fake")
    assert isinstance(p, AnthropicNativeProvider)
    assert p.provider_id == "anthropic"
    assert p.model == "claude-sonnet-4-6"


def test_model_override():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    p = build_provider("openai", api_key="k", model="custom-model", http_client=client)
    assert p.model == "custom-model"


def test_unknown_provider_rejected():
    with pytest.raises(LLMConfigurationError):
        build_provider("not-a-provider", api_key="k")
