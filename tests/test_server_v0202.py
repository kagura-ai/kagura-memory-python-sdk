"""memory-cloud v0.202.0 (SDK #370, memory-cloud#3155).

**A minimal recall reply.** MCP ``recall`` takes ``verbosity="minimal"`` next
to ``compact`` and ``full``. Its rows keep ``memory_id``, ``summary``
(``summary_cut``), the content keys on the top ``full`` rows, ``type``, the
observed and event dates, ``date`` / ``date_source`` under ``order="date"``
and the annotations; they leave out ``score``, ``importance``, ``created_at``
and ``updated_at``. The reply keeps ``confidence`` as ``{level}`` only and
leaves out the ``context_*`` fields, ``related_tags`` and ``hint``;
``user_facts`` rows come without content.

**recall's own max_chars floor.** ``max_chars`` on ``recall`` takes
2,000-100,000 (the other budgeted tools keep 10,000-100,000; ``bootstrap``'s
index format has its own 2,000 floor), and ``verbosity="full"``
under 10,000 is a ``validation_error``. An omitted ``verbosity`` follows the
deployment default, so only an explicit ``full`` is refused client-side.

The replies below are shaped like memory-cloud v0.202.0's
``mcp_server/tools/memory.py::_recall_envelope`` and
``utils/recall_projection.py::_minimal_recall_item``.
"""

from __future__ import annotations

import json
from typing import Any, get_args
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from click.testing import CliRunner

from kagura_memory import KaguraClient, KaguraError, RecallHybridWeights, RecallVerbosity
from kagura_memory.agents_client import AgentsClient
from kagura_memory.cli import main

CTX = "11111111-2222-3333-4444-555555555555"
MEM_A = "aaaaaaaa-0000-0000-0000-000000000001"
MEM_B = "aaaaaaaa-0000-0000-0000-000000000002"
MEM_F = "aaaaaaaa-0000-0000-0000-00000000000f"

# verbosity="minimal", max_chars=2000, full=1, order="date", weights and a
# user facts lane: every key a minimal reply can carry, none it leaves out.
MINIMAL_REPLY: dict[str, Any] = {
    "confidence": {"level": "moderate"},
    "status": "success",
    "results": [
        {
            "memory_id": MEM_A,
            "date": "2026-11-30",
            "date_source": "observed",
            "summary": "Deploy target moved to ap-northeast-1 after the latency review…",
            "summary_cut": True,
            "content": "c" * 600,
            "content_truncated": True,
            "content_next_offset": 600,
            "type": "decision",
            "observed_at": "2026-11-30",
            "superseded_by": MEM_B,
        },
        {
            "memory_id": MEM_B,
            "date": "2026-12-01",
            "date_source": "event",
            "summary": "Cut-over on 2026-12-01",
            "type": "event",
            "event_start": "2026-12-01",
            "folded": {"count": 1, "memory_ids": [MEM_F]},
        },
    ],
    "count": 2,
    "order": "date",
    "hybrid_weights": {"semantic_weight": 0.4, "bm25_weight": 0.6, "fusion": "weighted"},
    "user_facts": [
        {"memory_id": MEM_F, "summary": "The user is on call on Mondays", "type": "fact"}
    ],
    "full_applied": 1,
    "truncated": True,
}

_OMITTED_ROW_KEYS = {"score", "importance", "created_at", "updated_at"}
_OMITTED_REPLY_KEYS = {
    "context_id",
    "context_name",
    "context_display_name",
    "context_is_private",
    "context_is_locked",
    "related_tags",
    "hint",
}


def _client() -> KaguraClient:
    client = KaguraClient(api_key="test", mcp_url="https://test.com/mcp")
    client._session_id = "pre-set-session"
    return client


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

    client = _client()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


async def _sent_args(**kwargs: Any) -> dict[str, Any]:
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            mock.return_value = {"results": []}
            await client.recall(context_id=CTX, query="deploy", **kwargs)
            return mock.call_args[0][1]
    finally:
        await client.close()


async def _refused_before_any_request(**kwargs: Any) -> str:
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            with pytest.raises(ValueError) as info:
                await client.recall(context_id=CTX, query="deploy", **kwargs)
            mock.assert_not_awaited()
    finally:
        await client.close()
    return str(info.value)


# ---------------------------------------------------------------------------
# recall(verbosity="minimal")
# ---------------------------------------------------------------------------


def test_recall_verbosity_literal_has_minimal():
    assert get_args(RecallVerbosity) == ("compact", "minimal", "full")


@pytest.mark.asyncio
async def test_recall_defaults_unchanged():
    """No shape argument: the request is the one sent before #3155."""
    assert await _sent_args() == {"query": "deploy", "k": 5, "context_id": CTX}


@pytest.mark.asyncio
async def test_recall_minimal_at_2000_reaches_the_server_and_its_reply_parses():
    sent: list[dict[str, Any]] = []
    client = _wire_client(MINIMAL_REPLY, sent)
    try:
        result = await client.recall(
            context_id=CTX,
            query="deploy",
            verbosity="minimal",
            max_chars=2_000,
            full=1,
            order="date",
            semantic_weight=0.4,
            bm25_weight=0.6,
        )
    finally:
        await client.close()

    arguments = sent[0]["params"]["arguments"]
    assert arguments["verbosity"] == "minimal"
    assert arguments["max_chars"] == 2_000
    assert result == MINIMAL_REPLY
    for row in result["results"]:
        assert not _OMITTED_ROW_KEYS & set(row)
    assert not _OMITTED_REPLY_KEYS & set(result)
    assert result["confidence"] == {"level": "moderate"}
    hybrid = RecallHybridWeights.from_recall(result)
    assert hybrid is not None and hybrid.bm25_weight == 0.6


@pytest.mark.asyncio
@pytest.mark.parametrize("verbosity", ["minimal", "compact", None])
@pytest.mark.parametrize("max_chars", [2_000, 5_000, 9_999, 10_000, 100_000])
async def test_recall_max_chars_floor_is_2000(verbosity, max_chars):
    """recall's own floor; an omitted verbosity is left to the deployment default."""
    kwargs: dict[str, Any] = {"max_chars": max_chars}
    if verbosity is not None:
        kwargs["verbosity"] = verbosity
    args = await _sent_args(**kwargs)
    assert args["max_chars"] == max_chars
    assert args.get("verbosity") == verbosity


@pytest.mark.asyncio
@pytest.mark.parametrize("max_chars", [0, 1_999, 100_001, True, 2_000.0, "2000"])
async def test_recall_refuses_max_chars_outside_2000_100000(max_chars):
    message = await _refused_before_any_request(max_chars=max_chars)
    assert "max_chars must be an integer between 2000 and 100000" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("max_chars", [2_000, 9_999])
async def test_recall_refuses_explicit_full_under_10000(max_chars):
    message = await _refused_before_any_request(verbosity="full", max_chars=max_chars)
    assert 'verbosity="full" needs max_chars of at least 10000' in message
    assert "minimal" in message and "compact" in message


@pytest.mark.asyncio
async def test_recall_full_at_10000_is_sent():
    args = await _sent_args(verbosity="full", max_chars=10_000)
    assert args["verbosity"] == "full" and args["max_chars"] == 10_000


@pytest.mark.asyncio
async def test_recall_refuses_an_unknown_verbosity_naming_all_three():
    message = await _refused_before_any_request(verbosity="tiny")
    assert message == "verbosity must be 'compact', 'minimal' or 'full', got 'tiny'"


# ---------------------------------------------------------------------------
# Every other max_chars keeps the 10,000 floor
# ---------------------------------------------------------------------------


def _other_budget_calls() -> list[tuple[str, Any]]:
    return [
        ("load_pinned", lambda c, m: c.load_pinned(CTX, max_chars=m)),
        ("load_guardrails", lambda c, m: c.load_guardrails(CTX, max_chars=m)),
        ("get_state", lambda c, m: c.get_state(CTX, max_chars=m)),
        ("changes_since", lambda c, m: c.changes_since(CTX, "2026-12-01", max_chars=m)),
        ("list_matching", lambda c, m: c.list_matching(CTX, max_chars=m)),
        ("list_revisions", lambda c, m: c.list_revisions(CTX, MEM_A, max_chars=m)),
        ("get_agent_bootstrap", lambda c, m: c.get_agent_bootstrap("agent", max_chars=m)),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call", [call for _, call in _other_budget_calls()], ids=[n for n, _ in _other_budget_calls()]
)
@pytest.mark.parametrize("max_chars", [2_000, 9_999])
async def test_every_other_call_keeps_the_10000_floor(call, max_chars):
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            with pytest.raises(ValueError, match="between 10000 and 100000"):
                await call(client, max_chars)
            mock.assert_not_awaited()
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("max_chars", [2_000, 9_999])
async def test_rest_agent_bootstrap_keeps_the_10000_floor(max_chars):
    async with AgentsClient(api_key="kagura_test") as client:
        with pytest.raises(ValueError, match="between 10000 and 100000"):
            await client.bootstrap("agent", max_chars=max_chars)


@pytest.mark.asyncio
async def test_bootstrap_keeps_its_own_2000_floor_and_full_format_rule():
    """bootstrap had its own floor before #3155; unchanged."""
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            with pytest.raises(ValueError, match="between 2000 and 100000"):
                await client.bootstrap(CTX, max_chars=1_999)
            with pytest.raises(ValueError, match='format="full" needs max_chars'):
                await client.bootstrap(CTX, max_chars=2_000, format="full")
            mock.assert_not_awaited()
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# kagura recall
# ---------------------------------------------------------------------------


def _recall_cli(side_effect: Any, *args: str):
    with (
        patch("kagura_memory.cli.load_config") as mock_config,
        patch("kagura_memory.cli.KaguraClient") as mock_client_cls,
    ):
        mock_config.return_value = {
            "api_key": "key",
            "mcp_url": "https://test.com/mcp",
            "context_id": "ctx",
        }
        mock_client = AsyncMock()
        mock_client.recall.side_effect = side_effect
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_cls.return_value = mock_client
        result = CliRunner().invoke(main, ["recall", "test query", *args])
    return result, mock_client


def _server_error(code: str, unknown: list[str] | None = None) -> KaguraError:
    err = KaguraError(f"recall failed ({code}): refused")
    err.code = code
    if unknown is not None:
        err.details = {"unknown_arguments": unknown}
    return err


def test_cli_recall_minimal_at_2000_prints_the_minimal_reply():
    result, mock_client = _recall_cli(
        [MINIMAL_REPLY], "--verbosity", "minimal", "--max-chars", "2000"
    )
    assert result.exit_code == 0, result.output
    kwargs = mock_client.recall.call_args.kwargs
    assert kwargs["verbosity"] == "minimal" and kwargs["max_chars"] == 2_000
    assert json.loads(result.stdout) == MINIMAL_REPLY
    # The user facts footer reads a content-less minimal row.
    assert "user facts (1, not in results):" in result.stderr
    assert f"The user is on call on Mondays ({MEM_F})" in result.stderr


def test_cli_recall_small_budget_without_verbosity_is_sent():
    """The deployment default decides; the server refuses it where that is full."""
    result, mock_client = _recall_cli([{"results": []}], "--max-chars", "5000")
    assert result.exit_code == 0, result.output
    kwargs = mock_client.recall.call_args.kwargs
    assert kwargs["max_chars"] == 5_000 and kwargs["verbosity"] is None


@pytest.mark.parametrize(
    ("flags", "match"),
    [
        (("--max-chars", "1999"), "--max-chars"),
        (("--verbosity", "full", "--max-chars", "9999"), "needs --max-chars of at least 10000"),
    ],
)
def test_cli_recall_small_budget_usage_errors(flags, match):
    result, mock_client = _recall_cli([{"results": []}], *flags)
    assert result.exit_code == 2, result.output
    assert match in result.output
    mock_client.recall.assert_not_called()


@pytest.mark.parametrize(
    ("flags", "note"),
    [
        (("--verbosity", "minimal"), "note: --verbosity minimal needs memory-cloud 0.202.0+."),
        (
            ("--max-chars", "5000"),
            "note: --max-chars under 10000 needs memory-cloud 0.202.0+",
        ),
    ],
)
def test_cli_recall_names_the_floor_when_an_older_server_refuses(flags, note):
    """0.108.0-0.201.x refuse minimal and a budget under 10,000 with validation_error."""
    result, mock_client = _recall_cli([_server_error("validation_error")], *flags)
    assert result.exit_code == 1
    assert mock_client.recall.await_count == 1  # never retried
    assert note in result.stderr


def test_cli_recall_no_floor_note_for_another_error_or_flags():
    result, _ = _recall_cli([_server_error("permission_denied")], "--verbosity", "minimal")
    assert "0.202.0" not in result.stderr
    result, _ = _recall_cli([_server_error("validation_error")], "--max-chars", "10000")
    assert "0.202.0" not in result.stderr


def test_cli_recall_retry_note_names_the_minimal_floor():
    """0.82.0-0.107.x lists verbosity as unknown: the retry note gives minimal's floor."""
    reply = {"results": []}
    result, mock_client = _recall_cli(
        [_server_error("invalid_argument", ["verbosity"]), reply], "--verbosity", "minimal"
    )
    assert result.exit_code == 0, result.output
    assert mock_client.recall.await_args_list[1].kwargs["verbosity"] is None
    assert "--verbosity needs memory-cloud 0.202.0+" in result.stderr
