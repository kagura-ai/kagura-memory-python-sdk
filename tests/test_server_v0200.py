"""memory-cloud v0.200.0 (SDK #367).

**Per-request hybrid weights (memory-cloud#3149).** ``recall`` takes
``semantic_weight`` / ``bm25_weight`` for that one search: both or neither,
each 0-1, summing to 1 within 1e-6, ``search_mode`` omitted or ``hybrid``. The
search then runs the ``weighted`` fusion with them and the reply carries
``hybrid_weights: {semantic_weight, bm25_weight, fusion}`` after ``count``
(after ``order`` when present), only when the request carried weights. The SDK
checks the pair locally, sends it only when set and reads the block with
``RecallHybridWeights.from_recall`` (``None`` when absent).

**Deployment flags (memory-cloud#3147).** ``/api/v1/system/info`` adds
``features.user_fact_mark``, ``store_turns`` and ``content_chunks``, default
off; ``get_usage``'s ``turn_memories`` follows ``store_turns`` and the plan.
"""

from __future__ import annotations

import json
import math
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from click.testing import CliRunner

from kagura_memory import KaguraClient, KaguraError, RecallHybridWeights, ServerFeatures
from kagura_memory.cli import main
from kagura_memory.models import ServerInfo, UsageInfo, _validate_hybrid_weights

CTX = "11111111-2222-3333-4444-555555555555"

# Shaped like memory-cloud #3149's _recall_envelope: hybrid_weights after count.
WEIGHTED_REPLY: dict[str, Any] = {
    "confidence": {"level": "high", "top_score": 0.7, "result_count": 1},
    "status": "success",
    "results": [{"memory_id": "m1", "summary": "ABC-1234 waterproof jacket", "score": 0.7}],
    "count": 1,
    "hybrid_weights": {"semantic_weight": 0.4, "bm25_weight": 0.6, "fusion": "weighted"},
    "context_id": CTX,
}


def _client() -> KaguraClient:
    client = KaguraClient(api_key="test", mcp_url="https://test.com/mcp")
    client._session_id = "pre-set-session"
    return client


def _wire_client(reply: dict[str, Any], sent: list[dict[str, Any]]) -> KaguraClient:
    """A client whose transport answers every tools/call with ``reply``."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "text", "text": json.dumps(reply)}]},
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
            await client.recall(context_id=CTX, query="ABC-1234", **kwargs)
            return mock.call_args[0][1]
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# recall(semantic_weight=, bm25_weight=)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recall_without_weights_sends_neither():
    """No weights: the request is the one sent before #3149."""
    assert await _sent_args() == {"query": "ABC-1234", "k": 5, "context_id": CTX}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("semantic", "bm25", "mode"),
    [
        (0.4, 0.6, None),
        (0.4, 0.6, "hybrid"),
        (1.0, 0.0, None),
        (0, 1, None),  # ints are numbers
        (0.1, 0.9000004, None),  # within 1e-6
    ],
)
async def test_recall_sends_a_valid_pair(semantic, bm25, mode):
    args = await _sent_args(semantic_weight=semantic, bm25_weight=bm25, search_mode=mode)
    assert args["semantic_weight"] == semantic
    assert args["bm25_weight"] == bm25
    if mode is None:
        assert "search_mode" not in args


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"semantic_weight": 0.4}, "go together"),
        ({"bm25_weight": 0.6}, "go together"),
        ({"semantic_weight": 1.2, "bm25_weight": -0.2}, "semantic_weight must be a number"),
        ({"semantic_weight": 0.5, "bm25_weight": 1.5}, "bm25_weight must be a number"),
        ({"semantic_weight": True, "bm25_weight": 0.0}, "semantic_weight must be a number"),
        ({"semantic_weight": "0.4", "bm25_weight": 0.6}, "semantic_weight must be a number"),
        ({"semantic_weight": math.nan, "bm25_weight": 0.6}, "semantic_weight must be a number"),
        ({"semantic_weight": 0.4, "bm25_weight": math.inf}, "bm25_weight must be a number"),
        ({"semantic_weight": 0.4, "bm25_weight": 0.5}, "must sum to 1"),
        ({"semantic_weight": 0.5, "bm25_weight": 0.500002}, "must sum to 1"),
        (
            {"semantic_weight": 0.4, "bm25_weight": 0.6, "search_mode": "keyword"},
            "need search_mode 'hybrid'",
        ),
        (
            {"semantic_weight": 0.4, "bm25_weight": 0.6, "search_mode": "semantic"},
            "need search_mode 'hybrid'",
        ),
    ],
)
async def test_recall_refuses_a_bad_pair_before_any_request(kwargs, match):
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            with pytest.raises(ValueError, match=match):
                await client.recall(context_id=CTX, query="q", **kwargs)
            mock.assert_not_called()
    finally:
        await client.close()


def test_validator_treats_an_empty_search_mode_as_hybrid():
    """recall leaves ``search_mode=""`` off the wire, so it counts as hybrid."""
    _validate_hybrid_weights(0.4, 0.6, "")
    _validate_hybrid_weights(None, None, "keyword")  # no pair, nothing to check


@pytest.mark.asyncio
async def test_recall_reply_hybrid_weights_reaches_the_caller_and_parses():
    sent: list[dict[str, Any]] = []
    client = _wire_client(WEIGHTED_REPLY, sent)
    try:
        reply = await client.recall(
            context_id=CTX, query="ABC-1234 waterproof", semantic_weight=0.4, bm25_weight=0.6
        )
    finally:
        await client.close()

    args = sent[0]["params"]["arguments"]
    assert args["semantic_weight"] == 0.4 and args["bm25_weight"] == 0.6
    assert reply["hybrid_weights"] == WEIGHTED_REPLY["hybrid_weights"]
    weights = RecallHybridWeights.from_recall(reply)
    assert weights == RecallHybridWeights(semantic_weight=0.4, bm25_weight=0.6, fusion="weighted")


@pytest.mark.parametrize(
    "reply",
    [
        {"results": [], "count": 0},  # no weights sent, or a server before v0.200.0
        {"results": [], "hybrid_weights": None},
        {"results": [], "hybrid_weights": {"semantic_weight": "high"}},  # unreadable
        {"results": [], "hybrid_weights": [0.4, 0.6]},
        None,
        "not a reply",
    ],
)
def test_from_recall_is_none_without_a_readable_block(reply):
    assert RecallHybridWeights.from_recall(reply) is None


def test_from_recall_keeps_a_newer_fusion_and_extra_keys():
    block = {"semantic_weight": 0.7, "bm25_weight": 0.3, "fusion": "future", "note": "x"}
    weights = RecallHybridWeights.from_recall({"hybrid_weights": block})
    assert weights is not None
    assert weights.fusion == "future"
    assert weights.model_extra == {"note": "x"}


def test_from_recall_reads_the_block_next_to_degraded():
    """#3149: a degraded (keyword-only) search still reports the request's weights."""
    reply = {**WEIGHTED_REPLY, "degraded": True, "degraded_reason": "embedding unavailable"}
    weights = RecallHybridWeights.from_recall(reply)
    assert weights is not None and weights.semantic_weight == 0.4


# ---------------------------------------------------------------------------
# kagura recall --semantic-weight / --bm25-weight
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


def _refusal(unknown: list[str] | None) -> KaguraError:
    err = KaguraError("recall failed (invalid_argument): refused")
    err.code = "invalid_argument"
    if unknown is not None:
        err.details = {"unknown_arguments": unknown}
    return err


def test_cli_recall_omits_the_weights_by_default():
    result, mock_client = _recall_cli([{"results": []}])
    assert result.exit_code == 0, result.output
    kwargs = mock_client.recall.call_args.kwargs
    assert "semantic_weight" not in kwargs and "bm25_weight" not in kwargs


def test_cli_recall_sends_the_weights_and_prints_the_reply():
    result, mock_client = _recall_cli(
        [WEIGHTED_REPLY], "--semantic-weight", "0.4", "--bm25-weight", "0.6"
    )
    assert result.exit_code == 0, result.output
    kwargs = mock_client.recall.call_args.kwargs
    assert kwargs["semantic_weight"] == 0.4 and kwargs["bm25_weight"] == 0.6
    assert json.loads(result.stdout)["hybrid_weights"]["fusion"] == "weighted"


@pytest.mark.parametrize(
    ("flags", "match"),
    [
        (("--semantic-weight", "0.4"), "go together"),
        (("--bm25-weight", "0.6"), "go together"),
        (("--semantic-weight", "0.4", "--bm25-weight", "0.5"), "must sum to 1"),
        (("--semantic-weight", "1.5", "--bm25-weight", "0"), "--semantic-weight"),
    ],
)
def test_cli_recall_bad_weights_are_usage_errors(flags, match):
    result, mock_client = _recall_cli([{"results": []}], *flags)
    assert result.exit_code == 2, result.output
    assert match in result.output
    mock_client.recall.assert_not_called()


def test_cli_recall_names_the_floor_when_an_older_server_lists_the_weights():
    """0.82.0-0.199.x lists them as unknown; no retry (like --order), a note on stderr."""
    result, mock_client = _recall_cli(
        [_refusal(["semantic_weight", "bm25_weight"])],
        "--semantic-weight",
        "0.4",
        "--bm25-weight",
        "0.6",
    )
    assert result.exit_code == 1
    assert mock_client.recall.await_count == 1
    assert "note: --semantic-weight/--bm25-weight need memory-cloud 0.200.0+." in result.stderr


def test_cli_recall_no_weights_note_for_another_refusal():
    result, _ = _recall_cli(
        [_refusal(["order"])], "--semantic-weight", "0.4", "--bm25-weight", "0.6"
    )
    assert result.exit_code == 1
    assert "0.200.0" not in result.stderr


def test_cli_recall_no_weights_note_for_another_error_code():
    """Only ``invalid_argument`` counts, even when the weights are listed."""
    err = _refusal(["semantic_weight", "bm25_weight"])
    err.code = "permission_denied"
    result, _ = _recall_cli([err], "--semantic-weight", "0.4", "--bm25-weight", "0.6")
    assert result.exit_code == 1
    assert "0.200.0" not in result.stderr


def test_cli_recall_weights_note_after_a_second_refusal():
    """A refusal listing nothing drops the shape flags; the retry still sends the weights."""
    result, mock_client = _recall_cli(
        [_refusal(None), _refusal(None)],
        "--full",
        "0",
        "--semantic-weight",
        "0.4",
        "--bm25-weight",
        "0.6",
    )
    assert result.exit_code == 1
    first, second = mock_client.recall.await_args_list
    assert first.kwargs["full"] == 0 and second.kwargs["full"] is None
    assert second.kwargs["semantic_weight"] == 0.4
    assert "need memory-cloud 0.200.0+" in result.stderr
    assert "--order needs" not in result.stderr


# ---------------------------------------------------------------------------
# /api/v1/system/info features and get_usage
# ---------------------------------------------------------------------------


def test_server_features_v0200_flags_default_off():
    """An older server omits them: ``False`` stands for "not reported"."""
    features = ServerInfo.model_validate({"name": "kmc", "version": "0.199.1"}).features
    assert (features.user_fact_mark, features.store_turns, features.content_chunks) == (
        False,
        False,
        False,
    )


def test_server_features_v0200_flags_parse():
    info = ServerInfo.model_validate(
        {
            "name": "kmc",
            "version": "0.200.0",
            "features": {
                "content_chunks": True,
                "content_chunks_require_plan": False,
                "user_fact_mark_require_plan": True,
                "user_fact_mark": True,
                "store_turns": True,
            },
        }
    )
    assert isinstance(info.features, ServerFeatures)
    assert info.features.user_fact_mark is True
    assert info.features.store_turns is True
    assert info.features.content_chunks is True
    assert info.features.user_fact_mark_require_plan is True
    # Typed now, so not in model_extra.
    assert not (info.features.model_extra or {}).keys() & {
        "user_fact_mark",
        "store_turns",
        "content_chunks",
    }


@pytest.mark.asyncio
async def test_get_server_info_reads_the_v0200_flags():
    client = _client()
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "name": "kmc",
        "version": "0.200.0",
        "features": {"user_fact_mark": False, "store_turns": False, "content_chunks": True},
    }
    try:
        with patch.object(client._client, "get", new_callable=AsyncMock, return_value=response):
            info = await client.get_server_info()
    finally:
        await client.close()
    assert info.features.content_chunks is True
    assert info.features.store_turns is False


def test_usage_turn_memories_absent_and_present():
    base = {
        "plan": "free",
        "memories": {"used": 1, "limit": 100},
        "contexts": {"used": 1, "limit": 3},
        "members": {"used": 1, "limit": 1},
        "mcp_calls_per_day": {"limit": 1000},
    }
    assert UsageInfo.model_validate(base).turn_memories is None
    with_turns = UsageInfo.model_validate(
        {**base, "turn_memories": {"used": 4, "limit": 100, "percentage": 4.0}}
    )
    assert with_turns.turn_memories is not None and with_turns.turn_memories.used == 4


def test_get_usage_docstring_names_the_plan_rule():
    doc = KaguraClient.get_usage.__doc__ or ""
    assert "for the workspace's plan" in doc
    assert "user-fact" in doc and "retention job" in doc
    assert "holds some" in doc
