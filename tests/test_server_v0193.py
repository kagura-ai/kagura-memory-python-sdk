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

**#361.** memory-cloud v0.193.0 (memory-cloud#3091) stores conversation turns
for a context whose ``store_turns`` setting is on: ``update_context(store_turns=,
store_turns_ack=)`` (the notice is a ``status: "notice"`` reply on MCP and a
``409`` with ``reason`` ``store_turns_notice_required`` on REST), the
``context.store_turns`` block, ``include_turns`` on the lists, the turn pool's
quota types, ``store_turns_paused`` and the ``store_turns_off`` lint, and the
REST setting route wrapped by ``MemoryClient``.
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
    KaguraConnectionError,
    KaguraError,
    KaguraFeatureNotAvailableError,
    KaguraNotFoundError,
    KaguraQuotaError,
    KaguraStoreTurnsNoticeError,
    MemoryClient,
    SearchConfig,
    ServerFeatures,
    StoreTurns,
    StoreTurnsBlock,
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


# ===========================================================================
# #361: stored conversation turns (memory-cloud v0.193.0, #3091)
# ===========================================================================

WS = "aaaaaaaa-0000-0000-0000-000000000001"
MEM = "aaaaaaaa-0000-0000-0000-000000000010"

# turn_store.store_turns_block: present only while the setting is on.
_BLOCK_SEND = {"enabled": True, "send": True, "type": "conversation", "retention_days": 30}
_BLOCK_PAUSED = {
    "enabled": True,
    "send": False,
    "reason": "plan",
    "type": "conversation",
    "retention_days": 14,
}
_NOTICE = "Turning this on stores every conversation turn ...\nEach stored turn is sent ..."
# mcp_server/tools/context.py, update_context(store_turns=true) without the ack.
_NOTICE_REPLY = {
    "status": "notice",
    "notice_version": "1",
    "notice": _NOTICE,
    "message": "Nothing changed. Show the notice to the user. When they agree, call "
    'update_context again with store_turns=true and store_turns_ack="1".',
}
# models/schemas.py StoreTurnsResponse.
_STORE_TURNS = {
    "enabled": False,
    "send": False,
    "reason": "off",
    "type": "conversation",
    "retention_days": 30,
    "turn_retention_days": None,
    "retention_default_days": 30,
    "tombstone_grace_days": 7,
    "changed_at": None,
    "changed_by": None,
    "turn_count": 0,
    "can_change": True,
    "disabled_reason": None,
    "notice": _NOTICE,
    "notice_version": "1",
    "also_changed": [],
}


def _context_info(**context: Any) -> dict[str, Any]:
    return {
        "status": "success",
        "context": {"id": CTX, "name": "journal", "search_config": _V0193_CONFIG, **context},
        "stats": {"total_memories": 12, "working_memories": 2, "persistent_memories": 10},
    }


# --- update_context(store_turns=, store_turns_ack=) ------------------------


@pytest.mark.asyncio
async def test_update_context_sends_no_store_turns_by_default() -> None:
    _, arguments = await _run(
        {"status": "success", "updated_fields": ["summary"]},
        lambda c: c.update_context(CTX, summary="Journal"),
    )
    assert arguments == {"context_id": CTX, "summary": "Journal"}


@pytest.mark.asyncio
async def test_update_context_returns_the_notice() -> None:
    """``status: "notice"`` is a reply, not an error: nothing changed, show it."""
    result, arguments = await _run(_NOTICE_REPLY, lambda c: c.update_context(CTX, store_turns=True))
    assert arguments == {"context_id": CTX, "store_turns": True}
    assert result["status"] == "notice"
    assert (result["notice"], result["notice_version"]) == (_NOTICE, "1")


@pytest.mark.asyncio
async def test_update_context_sends_the_ack_with_store_turns_on() -> None:
    reply = {
        "status": "success",
        "message": "Context 'journal' updated successfully.",
        "updated_fields": ["store_turns"],
        "store_turns": _BLOCK_SEND,
        "also_changed": ["user_facts_lane"],
        "context_id": CTX,
    }
    result, arguments = await _run(
        reply, lambda c: c.update_context(CTX, store_turns=True, store_turns_ack="1")
    )
    assert arguments == {"context_id": CTX, "store_turns": True, "store_turns_ack": "1"}
    assert result["also_changed"] == ["user_facts_lane"]


@pytest.mark.asyncio
async def test_update_context_turns_store_turns_off() -> None:
    _, arguments = await _run(
        {"status": "success", "updated_fields": ["store_turns"]},
        lambda c: c.update_context(CTX, store_turns=False),
    )
    assert arguments == {"context_id": CTX, "store_turns": False}


@pytest.mark.asyncio
@pytest.mark.parametrize("store_turns", [None, False])
async def test_update_context_refuses_an_ack_without_store_turns_on(
    store_turns: bool | None,
) -> None:
    sent: list[dict[str, Any]] = []
    client = _wire_client(_NOTICE_REPLY, sent)
    try:
        with pytest.raises(ValueError, match="store_turns_ack"):
            await client.update_context(CTX, store_turns=store_turns, store_turns_ack="1")
    finally:
        await client.close()
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        "store_turns_private_only",
        "store_turns_share_key",
        "store_turns_mark_off",
        "store_turns_changed",
        "store_turns_on",
        "stored_turns_remain",
    ],
)
async def test_update_context_store_turns_conflicts(reason: str) -> None:
    sent: list[dict[str, Any]] = []
    client = _wire_client(
        {
            "status": "error",
            "error": "conflict",
            "message": "Refused.",
            "reason": reason,
            "help": "Read the target's current state before deciding whether to call again.",
        },
        sent,
    )
    try:
        with pytest.raises(KaguraError) as excinfo:
            await client.update_context(CTX, store_turns=True, store_turns_ack="1")
    finally:
        await client.close()
    assert type(excinfo.value) is KaguraError
    assert (excinfo.value.code, excinfo.value.details["reason"]) == ("conflict", reason)


@pytest.mark.asyncio
async def test_update_context_store_turns_on_a_deployment_without_it() -> None:
    sent: list[dict[str, Any]] = []
    client = _wire_client(
        {
            "status": "error",
            "error": "feature_not_available",
            "message": "This deployment does not store conversation turns.",
            "feature": "store_turns",
            "gate": "deployment",
        },
        sent,
    )
    try:
        with pytest.raises(KaguraFeatureNotAvailableError) as excinfo:
            await client.update_context(CTX, store_turns=True, store_turns_ack="1")
    finally:
        await client.close()
    assert (excinfo.value.gate, excinfo.value.feature) == ("deployment", "store_turns")
    assert excinfo.value.store_turns_paused is None


# --- the context.store_turns block -----------------------------------------


@pytest.mark.asyncio
async def test_get_context_info_reads_the_store_turns_block() -> None:
    reply = _context_info(store_turns=_BLOCK_SEND)
    reply["stats"]["turn_memories"] = 4
    info, _ = await _run(reply, lambda c: c.get_context_info(CTX))
    block = info.context.store_turns
    assert isinstance(block, StoreTurnsBlock)
    assert (block.enabled, block.send, block.reason) == (True, True, None)
    assert (block.type, block.retention_days) == ("conversation", 30)
    assert info.stats is not None and info.stats.turn_memories == 4


@pytest.mark.asyncio
async def test_get_context_info_reads_a_paused_block() -> None:
    info, _ = await _run(
        _context_info(store_turns=_BLOCK_PAUSED), lambda c: c.get_context_info(CTX)
    )
    block = info.context.store_turns
    assert block is not None and (block.send, block.reason) == (False, "plan")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context",
    [{}, {"store_turns": None}, {"store_turns": {"enabled": True}}, {"store_turns": "on"}],
    ids=["absent-or-older-server", "null", "unreadable", "not-an-object"],
)
async def test_a_missing_or_unreadable_block_means_do_not_send(context: dict[str, Any]) -> None:
    info, _ = await _run(_context_info(**context), lambda c: c.get_context_info(CTX))
    assert info.context.store_turns is None
    assert info.stats is not None and info.stats.turn_memories is None


@pytest.mark.asyncio
async def test_bootstrap_reads_the_block_and_sends_include_turns_only_when_set() -> None:
    reply = {
        "status": "success",
        "degraded": False,
        "context": {"id": CTX, "name": "journal", "store_turns": _BLOCK_SEND},
        "components": {"changes": {"status": "ok", "changes": [], "has_more": False}},
    }
    result, arguments = await _run(reply, lambda c: c.bootstrap(CTX))
    assert arguments == {"context_id": CTX}
    assert result.context is not None and result.context.store_turns is not None
    assert result.context.store_turns.send is True
    _, arguments = await _run(reply, lambda c: c.bootstrap(CTX, include_turns=True))
    assert arguments == {"context_id": CTX, "include_turns": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, True, False])
async def test_changes_since_include_turns(value: bool | None) -> None:
    reply = {"status": "success", "changes": [], "has_more": False}
    _, arguments = await _run(
        reply, lambda c: c.changes_since(CTX, "2026-12-01", include_turns=value)
    )
    expected = {"context_id": CTX, "since": "2026-12-01"}
    if value is not None:
        expected["include_turns"] = value
    assert arguments == expected


_LIST_REPLY = {"status": "success", "memories": [], "total": 0, "has_more": False}


@pytest.mark.asyncio
async def test_list_matching_include_turns_goes_in_filters() -> None:
    filters = {"type": "note"}
    _, arguments = await _run(
        _LIST_REPLY, lambda c: c.list_matching(CTX, filters=filters, include_turns=True)
    )
    assert arguments == {"context_id": CTX, "filters": {"type": "note", "include_turns": True}}
    assert filters == {"type": "note"}  # the caller's dict is not changed
    _, arguments = await _run(_LIST_REPLY, lambda c: c.list_matching(CTX, include_turns=True))
    assert arguments == {"context_id": CTX, "filters": {"include_turns": True}}
    _, arguments = await _run(_LIST_REPLY, lambda c: c.list_matching(CTX))
    assert arguments == {"context_id": CTX}


@pytest.mark.asyncio
async def test_list_matching_refuses_a_disagreeing_include_turns() -> None:
    sent: list[dict[str, Any]] = []
    client = _wire_client(_LIST_REPLY, sent)
    try:
        with pytest.raises(ValueError, match="include_turns"):
            await client.list_matching(CTX, filters={"include_turns": False}, include_turns=True)
    finally:
        await client.close()
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "query"), [(None, None), (True, "true"), (False, "false")])
async def test_list_memories_include_turns(value: bool | None, query: str | None) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"memories": [], "total": 0, "has_more": False})

    client = KaguraClient(api_key="test", mcp_url="https://test.com/mcp")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        await client.list_memories(context_id=CTX, include_turns=value)
    finally:
        await client.close()
    assert requests[0].url.params.get("include_turns") == query


# --- writes: lint, paused, the turn pool ------------------------------------


@pytest.mark.asyncio
async def test_remember_passes_the_store_turns_off_lint_through() -> None:
    reply = {
        "status": "success",
        "memory_id": MEM,
        "scope": "working",
        "lint": [
            {"code": "store_turns_off", "hint": "Stored as an ordinary memory."},
            {"code": "no_tags", "hint": "Add tags."},
        ],
    }
    result, arguments = await _run(
        reply,
        lambda c: c.remember(CTX, summary="Release date", content="...", type="conversation"),
    )
    assert arguments["type"] == "conversation"
    assert result["lint"][0]["code"] == "store_turns_off"


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", ["deployment", "plan"])
async def test_remember_to_a_paused_context_is_a_feature_error(paused: str) -> None:
    envelope: dict[str, Any] = {
        "status": "error",
        "error": "feature_not_available",
        "message": "This context stores conversation turns, but ... Nothing was stored.",
        "store_turns_paused": paused,
        "gate": paused,
    }
    if paused == "plan":
        envelope |= {"feature": "user_fact_mark", "required_plan": "pro", "current_plan": "free"}
    else:
        envelope["feature"] = "store_turns"
    sent: list[dict[str, Any]] = []
    client = _wire_client(envelope, sent)
    try:
        with pytest.raises(KaguraFeatureNotAvailableError) as excinfo:
            await client.remember(CTX, summary="s", content="c", type="conversation")
    finally:
        await client.close()
    assert excinfo.value.store_turns_paused == paused
    assert excinfo.value.gate == paused


@pytest.mark.parametrize("quota_type", ["turn_memories", "turns_per_day"])
@pytest.mark.parametrize("gated", [True, False], ids=["gate", "no-gate"])
def test_turn_pool_refusals_are_quota_errors(quota_type: str, gated: bool) -> None:
    fields: dict[str, Any] = {"quota_type": quota_type, "limit": 100, "current": 100}
    if gated:
        fields["gate"] = "quota"
    if quota_type == "turns_per_day":
        fields["resets_at"] = "2026-12-05T00:00:00+00:00"
    err = gate_error("quota_exceeded", "Turn storage is full.", fields)
    assert isinstance(err, KaguraQuotaError)
    assert err.quota_type == quota_type
    if quota_type == "turns_per_day":
        assert err.resets_at is not None


@pytest.mark.asyncio
async def test_remember_batch_turn_row_keeps_its_quota_type() -> None:
    reply = {
        "status": "success",
        "results": [
            {
                "index": 0,
                "status": "error",
                "error": "quota_exceeded",
                "message": "Turn storage is full.",
                "quota_type": "turn_memories",
            }
        ],
        "count": 1,
        "succeeded": 0,
        "failed": 1,
    }
    result, _ = await _run(
        {**reply, "status": "partial"},
        lambda c: c.remember_batch(CTX, [{"summary": "s", "content": "c", "type": "conversation"}]),
    )
    row = result.results[0]
    assert (row.error, (row.model_extra or {})["quota_type"]) == ("quota_exceeded", "turn_memories")


# --- get_usage, rollback_session --------------------------------------------

_USAGE = {
    "status": "success",
    "plan": "pro",
    "memories": {"used": 10, "limit": 1000, "percentage": 1.0},
    "contexts": {"used": 2, "limit": 10},
    "members": {"used": 1, "limit": 5},
    "mcp_calls_per_day": {"limit": 10000},
    "capacity_lock": None,
}


@pytest.mark.asyncio
async def test_get_usage_reads_the_turn_pool() -> None:
    reply = {**_USAGE, "turn_memories": {"used": 25, "limit": 1000, "percentage": 2.5}}
    usage, _ = await _run(reply, lambda c: c.get_usage())
    assert usage.turn_memories is not None
    assert (usage.turn_memories.used, usage.turn_memories.limit) == (25, 1000)
    older, _ = await _run(_USAGE, lambda c: c.get_usage())
    assert older.turn_memories is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["turn_not_private", "turn_pool_full"])
async def test_rollback_session_skip_causes_pass_through(cause: str) -> None:
    reply = {
        "status": "dry_run",
        "dry_run": True,
        "session_id": "mcp-0123456789abcdef",
        "plan": {"skip": 1},
        "items": [{"memory_id": MEM, "kind": "forgotten", "action": "skip", "cause": cause}],
    }
    result, _ = await _run(
        reply, lambda c: c.rollback_session(CTX, session_id="mcp-0123456789abcdef")
    )
    assert result.items[0].cause == cause


# --- MemoryClient.get_store_turns / set_store_turns (REST) -----------------


def _memory_client(status: int, body: Any, requests: list[httpx.Request]) -> MemoryClient:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=body)

    client = MemoryClient(api_key="kagura_test", base_url="https://test.com")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


@pytest.mark.asyncio
async def test_get_store_turns() -> None:
    requests: list[httpx.Request] = []
    client = _memory_client(200, {**_STORE_TURNS, "a_newer_key": 1}, requests)
    try:
        state = await client.get_store_turns(CTX.upper())
    finally:
        await client.close()
    assert requests[0].method == "GET"
    assert requests[0].url.path == f"/api/v1/contexts/{CTX}/store-turns"
    assert isinstance(state, StoreTurns)
    assert (state.enabled, state.send, state.reason) == (False, False, "off")
    assert (state.notice, state.notice_version, state.can_change) == (_NOTICE, "1", True)
    assert (state.tombstone_grace_days, state.turn_retention_days) == (7, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "body"),
    [
        ({"enabled": True, "ack": "1"}, {"enabled": True, "ack": "1"}),
        ({"enabled": True}, {"enabled": True}),
        ({"enabled": False}, {"enabled": False}),
        ({"turn_retention_days": 90}, {"turn_retention_days": 90}),
        ({"reset_turn_retention": True}, {"turn_retention_days": None}),
        (
            {"enabled": False, "turn_retention_days": 1},
            {"enabled": False, "turn_retention_days": 1},
        ),
    ],
    ids=["on-with-ack", "on-without-ack", "off", "retention", "reset", "off-and-retention"],
)
async def test_set_store_turns_sends_only_what_is_set(
    kwargs: dict[str, Any], body: dict[str, Any]
) -> None:
    requests: list[httpx.Request] = []
    answer = {**_STORE_TURNS, "enabled": True, "send": True, "reason": None}
    answer["also_changed"] = ["user_facts_lane"]
    client = _memory_client(200, answer, requests)
    try:
        state = await client.set_store_turns(CTX, **kwargs)
    finally:
        await client.close()
    assert requests[0].method == "PUT"
    assert requests[0].url.path == f"/api/v1/contexts/{CTX}/store-turns"
    assert json.loads(requests[0].content) == body
    assert state.also_changed == ["user_facts_lane"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"ack": "1"},
        {"enabled": False, "ack": "1"},
        {"enabled": True, "ack": "x" * 17},
        {"turn_retention_days": 0},
        {"turn_retention_days": 366},
        {"turn_retention_days": True},
        {"turn_retention_days": 30, "reset_turn_retention": True},
    ],
    ids=[
        "nothing",
        "ack-alone",
        "ack-with-off",
        "ack-too-long",
        "retention-0",
        "retention-366",
        "retention-bool",
        "both-retention-args",
    ],
)
async def test_set_store_turns_refuses_locally(kwargs: dict[str, Any]) -> None:
    requests: list[httpx.Request] = []
    client = _memory_client(200, _STORE_TURNS, requests)
    try:
        with pytest.raises(ValueError):
            await client.set_store_turns(CTX, **kwargs)
        with pytest.raises(ValueError):
            await client.get_store_turns("not-a-uuid")
    finally:
        await client.close()
    assert requests == []


@pytest.mark.asyncio
async def test_set_store_turns_notice_is_a_typed_error() -> None:
    """REST 409 ``store_turns_notice_required`` carries the notice and its version."""
    requests: list[httpx.Request] = []
    body = {
        "error": "RES-002",
        "message": "Show the notice to the user and send its version as ack.",
        "details": {
            "reason": "store_turns_notice_required",
            "notice_version": "1",
            "notice": _NOTICE,
        },
    }
    client = _memory_client(409, body, requests)
    try:
        with pytest.raises(KaguraStoreTurnsNoticeError) as excinfo:
            await client.set_store_turns(CTX, enabled=True)
    finally:
        await client.close()
    err = excinfo.value
    assert (err.notice, err.notice_version) == (_NOTICE, "1")
    assert err.code == "RES-002"
    assert err.details["reason"] == "store_turns_notice_required"
    assert not isinstance(err, KaguraConnectionError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        "store_turns_private_only",
        "store_turns_share_key",
        "store_turns_mark_off",
        "store_turns_changed",
    ],
)
async def test_set_store_turns_other_conflicts_stay_generic(reason: str) -> None:
    requests: list[httpx.Request] = []
    body = {"error": "RES-002", "message": "Refused.", "details": {"reason": reason}}
    client = _memory_client(409, body, requests)
    try:
        with pytest.raises(KaguraConnectionError) as excinfo:
            await client.set_store_turns(CTX, enabled=True, ack="1")
    finally:
        await client.close()
    assert not isinstance(excinfo.value, KaguraStoreTurnsNoticeError)
    assert (excinfo.value.code, excinfo.value.details["reason"]) == ("RES-002", reason)


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["deployment", "plan"])
async def test_set_store_turns_feature_refusal(gate: str) -> None:
    requests: list[httpx.Request] = []
    body = {
        "error": "FEAT-001",
        "message": "Not available.",
        "details": {
            "feature": "store_turns" if gate == "deployment" else "user_fact_mark",
            "gate": gate,
        },
    }
    client = _memory_client(403, body, requests)
    try:
        with pytest.raises(KaguraFeatureNotAvailableError) as excinfo:
            await client.set_store_turns(CTX, enabled=True, ack="1")
    finally:
        await client.close()
    assert excinfo.value.gate == gate


@pytest.mark.asyncio
async def test_set_store_turns_owner_refusal() -> None:
    requests: list[httpx.Request] = []
    body = {"error": "AUTH-101", "message": "Only the context owner ...", "details": {}}
    client = _memory_client(403, body, requests)
    try:
        with pytest.raises(KaguraConnectionError) as excinfo:
            await client.set_store_turns(CTX, enabled=False)
    finally:
        await client.close()
    assert excinfo.value.code == "AUTH-101"


@pytest.mark.asyncio
async def test_get_store_turns_on_an_older_server_is_not_found() -> None:
    requests: list[httpx.Request] = []
    client = _memory_client(404, {"detail": "Not Found"}, requests)
    try:
        with pytest.raises(KaguraNotFoundError):
            await client.get_store_turns(CTX)
    finally:
        await client.close()


def test_store_turns_reply_without_optional_keys_parses() -> None:
    state = StoreTurns.model_validate({"enabled": True, "send": False, "reason": "deployment"})
    assert (state.type, state.turn_count, state.also_changed) == ("conversation", 0, [])
    assert state.notice is None


def test_store_turns_off_lint_is_documented() -> None:
    doc = inspect.getdoc(KaguraClient.remember) or ""
    assert "store_turns_off" in doc
