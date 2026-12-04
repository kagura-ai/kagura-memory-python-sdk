"""memory-cloud v0.192.0-v0.193.0 (SDK #357, #360, #361).

**#357, step 2.** memory-cloud v0.192.0 removed the recall LLM selector
(memory-cloud#3077): MCP ``update_search_config`` refuses
``llm_selector_enabled`` with ``invalid_argument``, REST ignores it, and the
search-config answers, ``/system/info`` and the plan answers no longer carry
the selector keys. The SDK no longer takes, sends or models it; a reply from
an older server that still carries the keys keeps parsing.

**#360.** memory-cloud v0.193.0 (memory-cloud#3095) adds the per-context
``user_fact_mark`` (``auto`` / ``off``) to the search config and the fourth
``user_fact_mark_state`` value ``context_off``. The SDK sends it only when set
(``update_search_config(user_fact_mark=)``, CLI ``--user-fact-mark``) and
reads it as ``SearchConfig.user_fact_mark`` (``None`` from an older server).
"""

from __future__ import annotations

import inspect
import json
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from kagura_memory import (
    ContextInfo,
    KaguraClient,
    KaguraError,
    KaguraQuotaError,
    SearchConfig,
    ServerFeatures,
)
from kagura_memory._http import gate_error
from kagura_memory.cli import main

CTX = "11111111-2222-3333-4444-555555555555"


def _wire_client(reply: dict[str, Any], sent: list[dict[str, Any]]) -> KaguraClient:
    """A client whose transport answers every tools/call with ``reply`` as the server sends it."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        text = json.dumps(reply, ensure_ascii=False, separators=(",", ":"))
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "text", "text": text}]},
            },
        )

    client = KaguraClient(api_key="test", mcp_url="https://test.com/mcp")
    client._session_id = "pre-set-session"
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


async def _run(reply: dict[str, Any], call: Any) -> tuple[Any, dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    client = _wire_client(reply, sent)
    try:
        result = await call(client)
    finally:
        await client.close()
    assert len(sent) == 1
    return result, sent[0]["params"]["arguments"]


# memory-cloud v0.193.0's MCP update_search_config ``config``
# (mcp_server/tools/search_config.py).
_V0193_CONFIG = {
    "semantic_weight": 0.6,
    "bm25_weight": 0.4,
    "fetch_factor": 3,
    "use_rerank": False,
    "reranker_provider": "voyage",
    "reranker_model": "rerank-2",
    "reinforce_enabled": True,
    "reinforce_max_boost": 0.15,
    "reinforce_require_host_arbitration": False,
    "routing_mode": "off",
    "fusion": "auto",
    "fusion_effective": "weighted",
    "content_chunks_enabled": False,
    "content_chunks_effective": False,
    "user_facts_lane": False,
    "user_fact_mark": "auto",
    "user_fact_mark_state": "on",
}
_V0193_REPLY = {
    "status": "success",
    "message": "Search configuration updated.",
    "context_id": CTX,
    "config": _V0193_CONFIG,
}
# What v0.191.0 still reported (REST carried all six; MCP the first two).
_SELECTOR_KEYS = {
    "llm_selector_enabled": True,
    "llm_selector_effective": False,
    "llm_selector_limit": None,
    "llm_selector_in_use": 0,
    "llm_selector_disabled_reason": "permission",
    "llm_selector_can_change": False,
}


# ===========================================================================
# #357 step 2: llm_selector_enabled is gone (memory-cloud v0.192.0, #3077)
# ===========================================================================


def test_update_search_config_has_no_selector_argument() -> None:
    assert (
        "llm_selector_enabled"
        not in inspect.signature(KaguraClient.update_search_config).parameters
    )


@pytest.mark.asyncio
async def test_update_search_config_refuses_the_selector_argument_before_a_request() -> None:
    """A caller that still passes it gets a TypeError and nothing is sent."""
    sent: list[dict[str, Any]] = []
    client = _wire_client(_V0193_REPLY, sent)
    try:
        with pytest.raises(TypeError, match="llm_selector_enabled"):
            await client.update_search_config(CTX, llm_selector_enabled=False)  # type: ignore[call-arg]
    finally:
        await client.close()
    assert sent == []


@pytest.mark.asyncio
async def test_update_search_config_never_sends_the_selector_key() -> None:
    _, arguments = await _run(
        _V0193_REPLY,
        lambda c: c.update_search_config(
            CTX, use_rerank=True, content_chunks_enabled=False, fusion="rrf", user_facts_lane=True
        ),
    )
    assert not any(key.startswith("llm_selector") for key in arguments)


def test_search_config_has_no_selector_fields() -> None:
    assert not [name for name in SearchConfig.model_fields if name.startswith("llm_selector")]
    assert "llm_selector_require_plan" not in ServerFeatures.model_fields


@pytest.mark.parametrize(
    "keys",
    [dict(list(_SELECTOR_KEYS.items())[:2]), _SELECTOR_KEYS],
    ids=["mcp-v0191", "rest-v0191"],
)
def test_search_config_from_an_older_server_still_parses(keys: dict[str, Any]) -> None:
    """The selector keys of a v0.191.0 reply are ignored like any unknown key."""
    config = SearchConfig.model_validate({**_V0193_CONFIG, **keys})
    assert config.fusion == "auto"
    assert config.user_facts_lane is False
    assert not any(name.startswith("llm_selector") for name in config.model_dump())


@pytest.mark.asyncio
async def test_get_context_info_from_an_older_server_still_parses() -> None:
    reply = {
        "status": "success",
        "context": {
            "id": CTX,
            "name": "dev",
            "search_config": {"semantic_weight": 0.6, "bm25_weight": 0.4, **_SELECTOR_KEYS},
        },
    }
    info, _ = await _run(reply, lambda c: c.get_context_info(CTX))
    assert isinstance(info, ContextInfo)
    assert info.context.search_config.semantic_weight == 0.6


@pytest.mark.parametrize("value", [False, True])
def test_server_features_keep_an_older_selector_flag_as_extra(value: bool) -> None:
    """``ServerFeatures`` keeps unknown flags in ``model_extra``; the flag is one now."""
    flags = ServerFeatures.model_validate({"reranking": True, "llm_selector_require_plan": value})
    assert flags.reranking is True
    assert (flags.model_extra or {})["llm_selector_require_plan"] is value


def test_selector_quota_type_is_no_longer_a_tier_quota() -> None:
    """``llm_selector_contexts`` left the server's vocabulary in v0.192.0.

    A refusal that still names it with a ``gate`` is a quota; without one it
    is no longer typed by the quota type alone.
    """
    gated = gate_error("QUOTA-001", "cap", {"gate": "quota", "quota_type": "llm_selector_contexts"})
    assert isinstance(gated, KaguraQuotaError)
    bare = gate_error("QUOTA-001", "cap", {"quota_type": "llm_selector_contexts"})
    assert type(bare) is KaguraError


def test_cli_search_config_has_no_selector_option() -> None:
    help_result = CliRunner().invoke(main, ["context", "search-config", "--help"])
    assert help_result.exit_code == 0, help_result.output
    assert "llm-selector" not in help_result.output
    result = CliRunner().invoke(main, ["context", "search-config", CTX, "--llm-selector"])
    assert result.exit_code == 2
    assert "No such option" in result.output


# ===========================================================================
# #360: user_fact_mark and the context_off state (memory-cloud v0.193.0, #3095)
# ===========================================================================


@pytest.mark.asyncio
async def test_update_search_config_omits_user_fact_mark_by_default() -> None:
    _, arguments = await _run(_V0193_REPLY, lambda c: c.update_search_config(CTX, use_rerank=True))
    assert arguments == {"context_id": CTX, "use_rerank": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["auto", "off"])
async def test_update_search_config_sends_user_fact_mark(value: str) -> None:
    reply = {**_V0193_REPLY, "config": {**_V0193_CONFIG, "user_fact_mark": value}}
    result, arguments = await _run(
        reply, lambda c: c.update_search_config(CTX, user_fact_mark=value)
    )
    assert arguments == {"context_id": CTX, "user_fact_mark": value}
    assert SearchConfig.model_validate(result["config"]).user_fact_mark == value


@pytest.mark.asyncio
async def test_lane_on_with_the_mark_off_is_one_call() -> None:
    """Turning the lane on with the mark off in one call judges nothing in between."""
    reply = {
        **_V0193_REPLY,
        "config": {
            **_V0193_CONFIG,
            "user_facts_lane": True,
            "user_fact_mark": "off",
            "user_fact_mark_state": "context_off",
        },
    }
    result, arguments = await _run(
        reply, lambda c: c.update_search_config(CTX, user_facts_lane=True, user_fact_mark="off")
    )
    assert arguments == {"context_id": CTX, "user_facts_lane": True, "user_fact_mark": "off"}
    config = SearchConfig.model_validate(result["config"])
    assert (config.user_facts_lane, config.user_fact_mark, config.user_fact_mark_state) == (
        True,
        "off",
        "context_off",
    )


@pytest.mark.parametrize("state", ["off", "on", "plan", "context_off", "a-newer-state"])
def test_search_config_reads_every_user_fact_mark_state(state: str) -> None:
    config = SearchConfig.model_validate({**_V0193_CONFIG, "user_fact_mark_state": state})
    assert config.user_fact_mark_state == state


def test_search_config_without_user_fact_mark_reads_none() -> None:
    """A server before v0.193.0 sends no ``user_fact_mark``."""
    older = {k: v for k, v in _V0193_CONFIG.items() if k != "user_fact_mark"}
    assert SearchConfig.model_validate(older).user_fact_mark is None


@pytest.mark.asyncio
async def test_get_context_info_reads_user_fact_mark() -> None:
    reply = {
        "status": "success",
        "context": {
            "id": CTX,
            "name": "dev",
            "search_config": {
                **_V0193_CONFIG,
                "user_facts_lane": True,
                "user_fact_mark": "off",
                "user_fact_mark_state": "context_off",
            },
        },
    }
    info, arguments = await _run(reply, lambda c: c.get_context_info(CTX))
    assert arguments == {"context_id": CTX, "include_details": True}
    assert info.context.search_config.user_fact_mark == "off"
    assert info.context.search_config.user_fact_mark_state == "context_off"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("envelope", "code"),
    [
        (
            {
                "error": "permission_denied",
                "message": "Only the context owner or a workspace owner/admin can change it.",
                "required_role": "owner",
                "help": "Ask the context owner or a workspace owner/admin to change it.",
            },
            "permission_denied",
        ),
        (
            {
                "error": "invalid_argument",
                "message": "update_search_config does not take user_fact_mark.",
                "unknown_arguments": ["user_fact_mark"],
            },
            "invalid_argument",
        ),
        (
            {
                "error": "conflict",
                "message": "Turn store_turns off first.",
                "reason": "store_turns_on",
            },
            "conflict",
        ),
    ],
    ids=["editor", "older-server", "stores-turns"],
)
async def test_update_search_config_user_fact_mark_refusals(
    envelope: dict[str, Any], code: str
) -> None:
    sent: list[dict[str, Any]] = []
    client = _wire_client({"status": "error", **envelope}, sent)
    try:
        with pytest.raises(KaguraError) as excinfo:
            await client.update_search_config(CTX, user_fact_mark="off")
    finally:
        await client.close()
    assert excinfo.value.code == code
    if code == "permission_denied":
        assert excinfo.value.details["required_role"] == "owner"
    if code == "conflict":
        assert excinfo.value.details["reason"] == "store_turns_on"


def _cli_client(monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any]) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    client = _wire_client(reply, sent)
    monkeypatch.setattr("kagura_memory.cli.KaguraClient", lambda **_kwargs: client)
    monkeypatch.setattr(
        "kagura_memory.cli.load_config",
        lambda: {"api_key": "key", "mcp_url": "https://test.com/mcp"},
    )
    return sent


@pytest.mark.parametrize("value", ["auto", "off"])
def test_cli_search_config_user_fact_mark(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    reply = {**_V0193_REPLY, "config": {**_V0193_CONFIG, "user_fact_mark": value}}
    sent = _cli_client(monkeypatch, reply)
    result = CliRunner().invoke(main, ["context", "search-config", CTX, "--user-fact-mark", value])
    assert result.exit_code == 0, result.output
    assert sent[0]["params"]["arguments"] == {"context_id": CTX, "user_fact_mark": value}
    assert json.loads(result.stdout)["config"]["user_fact_mark"] == value


def test_cli_search_config_without_user_fact_mark_sends_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _cli_client(monkeypatch, _V0193_REPLY)
    result = CliRunner().invoke(main, ["context", "search-config", CTX, "--user-facts-lane"])
    assert result.exit_code == 0, result.output
    assert sent[0]["params"]["arguments"] == {"context_id": CTX, "user_facts_lane": True}


def test_cli_search_config_refuses_an_unknown_user_fact_mark() -> None:
    result = CliRunner().invoke(main, ["context", "search-config", CTX, "--user-fact-mark", "on"])
    assert result.exit_code == 2
    assert "--user-fact-mark" in result.output
