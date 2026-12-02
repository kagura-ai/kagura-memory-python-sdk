"""memory-cloud v0.185.0-v0.191.0 (SDK #356, #357, #358).

**0.185.0-0.189.0 (#356).** ``RollbackSummary`` reads the three supersede-link
counters of a run that applied links (0.188.0, memory-cloud#3020) and
``IndexerStatusResponse`` the resource's ``pending_events`` (0.186.0,
memory-cloud#3038), ``SleepReport`` its ``budget_limited_phases`` (0.186.0,
memory-cloud#3019); the workspace memory limit is a ``memories`` quota
(0.187.0, memory-cloud#3022). From 0.189.0 (memory-cloud#3068) a context
editor who changes ``user_facts_lane`` while the deployment runs the
user-fact mark is refused with ``permission_denied`` and ``required_role``.

**0.191.0 (#357, step 1).** The recall LLM selector no longer runs:
``llm_selector_enabled`` is stored with no effect and a later server release
removes it. Nothing sends it by default; an explicit value is still sent and
warns as deprecated (the CLI prints one stderr note instead); replies with and
without the selector keys parse.

**0.190.0 (#358).** ``SearchConfig.user_fact_mark_state`` (``off`` / ``on`` /
``plan``, plain ``str``, ``None`` when absent or undetermined) and
``ServerFeatures.user_fact_mark_require_plan``.
"""

from __future__ import annotations

import inspect
import json
import warnings
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from click.testing import CliRunner

from kagura_memory import (
    IndexerStatusResponse,
    KaguraClient,
    KaguraError,
    KaguraQuotaError,
    ResourceClient,
    RollbackSummary,
    SearchConfig,
    ServerFeatures,
    SleepReport,
    SleepReportDetail,
)
from kagura_memory._http import gate_error
from kagura_memory.cli import main
from tests.conftest import (
    indexer_status_dict,
    sleep_report_detail_dict,
    sleep_report_summary_dict,
)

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


# ===========================================================================
# #356: RollbackSummary supersede-link counters (memory-cloud v0.188.0, #3020)
# ===========================================================================

_ROLLBACK_SUMMARY = {
    "edges_deleted": 0,
    "merges_reversed": 0,
    "merges_unreversible": 0,
    "importance_restored": 0,
    "promotions_reversed": 0,
    "importance_kept": 0,
    "promotions_kept": 0,
    "archives_restored": 0,
    "chunks_requeued": 0,
    "points_requeued": 0,
    "errors": [],
}


def test_rollback_summary_reads_the_supersede_link_counters() -> None:
    summary = RollbackSummary.model_validate(
        {
            **_ROLLBACK_SUMMARY,
            "supersede_links_reversed": 3,
            "supersede_links_kept": 1,
            "supersede_candidates_restored": 2,
        }
    )
    assert summary.supersede_links_reversed == 3
    assert summary.supersede_links_kept == 1
    assert summary.supersede_candidates_restored == 2


def test_rollback_summary_without_the_counters_reads_zero() -> None:
    """The server sends them only for a run with ``apply_supersede`` actions."""
    summary = RollbackSummary.model_validate(_ROLLBACK_SUMMARY)
    assert summary.supersede_links_reversed == 0
    assert summary.supersede_links_kept == 0
    assert summary.supersede_candidates_restored == 0


# ===========================================================================
# #356: IndexerStatusResponse.pending_events (memory-cloud v0.186.0, #3038)
# ===========================================================================


@pytest.mark.parametrize(
    ("extra", "expected"),
    [({"pending_events": 7}, 7), ({"pending_events": 0}, 0), ({}, None)],
    ids=["backlog", "caught-up", "older-server"],
)
def test_indexer_status_reads_pending_events(extra: dict, expected: int | None) -> None:
    status = IndexerStatusResponse.model_validate({**indexer_status_dict(), **extra})
    assert status.pending_events == expected


def test_indexer_status_pending_events_without_state() -> None:
    """The indexer never ran: ``state`` is null and every event is pending."""
    body = {"resource_id": "products", "state": None, "recent_events": [], "pending_events": 12}
    status = IndexerStatusResponse.model_validate(body)
    assert status.state is None
    assert status.pending_events == 12


def test_cli_indexer_status_shows_pending_events(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {**indexer_status_dict(), "pending_events": 5}
    client = ResourceClient(api_key="key", base_url="https://test.com")
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=body))
    )
    monkeypatch.setattr("kagura_memory.cli._get_resource_client", lambda: client)

    result = CliRunner().invoke(main, ["resource", "indexer-status", "-r", "products"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["pending_events"] == 5


# ===========================================================================
# #356: the memory limit is a quota refusal (memory-cloud v0.187.0, #3022)
# ===========================================================================


def test_memory_limit_refusal_is_a_quota_error_with_its_gate() -> None:
    fields = {
        "gate": "quota",
        "quota_type": "memories",
        "current": 1000,
        "limit": 1000,
        "current_plan": "free",
        "required_plan": "starter",
        "remedies": ["cleanup", "upgrade"],
        "never_delivered_count": 4,
    }
    err = gate_error("QUOTA-001", "Memory quota exceeded. Current: 1000, Limit: 1000", fields)
    assert isinstance(err, KaguraQuotaError)
    assert err.quota_type == "memories"
    assert (err.current, err.limit) == (1000, 1000)
    assert err.details["never_delivered_count"] == 4


def test_memory_limit_refusal_without_a_gate_is_still_a_quota_error() -> None:
    """``memories`` is in the tier-quota set, so the code and type alone type it."""
    err = gate_error("QUOTA-001", "Memory quota exceeded", {"quota_type": "memories"})
    assert isinstance(err, KaguraQuotaError)
    assert err.quota_type == "memories"


# ===========================================================================
# #356: SleepReport.budget_limited_phases (memory-cloud v0.186.0, #3019)
# ===========================================================================


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            {"budget_limited_phases": {"dedup": "cut", "edge_discovery": "skipped"}},
            {"dedup": "cut", "edge_discovery": "skipped"},
        ),
        ({"budget_limited_phases": {}}, {}),
        ({}, None),
    ],
    ids=["limited", "none-limited", "older-server"],
)
def test_sleep_report_reads_budget_limited_phases(extra: dict, expected: Any) -> None:
    report = SleepReport.model_validate({**sleep_report_summary_dict(), **extra})
    assert report.budget_limited_phases == expected


@pytest.mark.asyncio
async def test_get_sleep_report_reads_budget_limited_phases() -> None:
    reply = {
        "status": "success",
        "report": sleep_report_detail_dict(budget_limited_phases={"consolidation": "cut"}),
        "actions": [],
        "action_count": 0,
    }
    report, _ = await _run(reply, lambda c: c.get_sleep_report(CTX, "rid-1"))
    assert isinstance(report, SleepReportDetail)
    assert report.budget_limited_phases == {"consolidation": "cut"}


# ===========================================================================
# #356: user_facts_lane takes the owner while the user-fact mark runs (v0.189.0)
# ===========================================================================


@pytest.mark.asyncio
async def test_editor_changing_user_facts_lane_is_refused_with_the_required_role() -> None:
    """memory-cloud v0.189.0 (#3068): the MCP refusal names the owner role."""
    refusal = {
        "status": "error",
        "error": "permission_denied",
        "message": (
            "Only the context owner or a workspace owner/admin can change user_facts_lane "
            "while the deployment's user-fact mark is on"
        ),
        "required_role": "owner",
        "help": (
            "Ask the context owner or a workspace owner/admin to change user_facts_lane. "
            "Other search settings need only editor access."
        ),
    }
    sent: list[dict[str, Any]] = []
    client = _wire_client(refusal, sent)
    try:
        with pytest.raises(KaguraError) as excinfo:
            await client.update_search_config(CTX, user_facts_lane=False)
    finally:
        await client.close()
    assert sent[0]["params"]["arguments"] == {"context_id": CTX, "user_facts_lane": False}
    assert excinfo.value.code == "permission_denied"
    assert excinfo.value.details["required_role"] == "owner"


# ===========================================================================
# #357: llm_selector_enabled is deprecated (memory-cloud v0.191.0, #3077)
# ===========================================================================

# memory-cloud v0.191.0's MCP update_search_config ``config``: the stored flag is
# still reported, ``llm_selector_effective`` is always false.
_V0191_CONFIG = {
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
    "llm_selector_enabled": True,
    "llm_selector_effective": False,
    "user_facts_lane": False,
}
_V0191_REPLY = {
    "status": "success",
    "message": "Search configuration updated.",
    "context_id": CTX,
    "config": _V0191_CONFIG,
}


@pytest.mark.asyncio
async def test_update_search_config_sends_no_selector_flag_by_default() -> None:
    """Nothing the SDK sends by default carries the field, and nothing warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _, arguments = await _run(
            _V0191_REPLY, lambda c: c.update_search_config(CTX, use_rerank=True, fusion="rrf")
        )
    assert arguments == {"context_id": CTX, "use_rerank": True, "fusion": "rrf"}
    assert "llm_selector_enabled" not in arguments


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, False], ids=["on", "off"])
async def test_update_search_config_warns_and_still_sends_the_selector_flag(value: bool) -> None:
    """Step 1 of #357: an explicit value warns as deprecated and is still sent."""
    with pytest.warns(DeprecationWarning, match="v0.191.0") as record:
        result, arguments = await _run(
            _V0191_REPLY, lambda c: c.update_search_config(CTX, llm_selector_enabled=value)
        )
    assert arguments == {"context_id": CTX, "llm_selector_enabled": value}
    assert result["config"]["llm_selector_effective"] is False
    # stacklevel=2 points at the caller, not at the SDK.
    assert record[0].filename == __file__


def test_update_search_config_keeps_the_selector_argument_for_now() -> None:
    param = inspect.signature(KaguraClient.update_search_config).parameters["llm_selector_enabled"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None


def test_search_config_reads_the_v0191_selector_fields() -> None:
    """REST v0.191.0: limit null, in_use 0, reason permission or null, effective false."""
    config = SearchConfig.model_validate(
        {
            **_V0191_CONFIG,
            "llm_selector_limit": None,
            "llm_selector_in_use": 0,
            "llm_selector_disabled_reason": "permission",
            "llm_selector_can_change": False,
        }
    )
    assert config.llm_selector_enabled is True
    assert config.llm_selector_effective is False
    assert config.llm_selector_limit is None
    assert config.llm_selector_in_use == 0
    assert config.llm_selector_disabled_reason == "permission"


def test_search_config_without_the_selector_fields() -> None:
    """A later server drops the fields: the model reads None, nothing fails."""
    sent = {k: v for k, v in _V0191_CONFIG.items() if not k.startswith("llm_selector")}
    config = SearchConfig.model_validate(sent)
    assert config.llm_selector_enabled is None
    assert config.llm_selector_effective is None
    assert config.fusion == "auto"


@pytest.mark.parametrize(
    ("features", "expected"),
    [({"llm_selector_require_plan": False}, False), ({}, False)],
    ids=["v0191-always-false", "removed"],
)
def test_server_features_selector_flag(features: dict, expected: bool) -> None:
    flags = ServerFeatures.model_validate({"reranking": True, **features})
    assert flags.llm_selector_require_plan is expected
    assert "llm_selector_require_plan" not in (flags.model_extra or {})


@pytest.mark.asyncio
async def test_recall_without_selector_keys_passes_through() -> None:
    """v0.191.0 never sends ``selector`` or ``spans``; the reply is returned as sent."""
    reply = {
        "status": "success",
        "results": [{"memory_id": "m1", "summary": "s", "type": "note", "score": 0.5}],
        "count": 1,
        "context_id": CTX,
    }
    result, _ = await _run(reply, lambda c: c.recall(context_id=CTX, query="q"))
    assert "selector" not in result
    assert "spans" not in result["results"][0]


def _mock_cli_client(mock_client_cls: Any, mock_config: Any) -> AsyncMock:
    mock_config.return_value = {"api_key": "key", "mcp_url": "https://test.com/mcp"}
    mock_client = AsyncMock()
    mock_client.update_search_config.return_value = _V0191_REPLY
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_cls.return_value = mock_client
    return mock_client


@pytest.mark.parametrize(
    ("flag", "expected"), [("--llm-selector", True), ("--no-llm-selector", False)]
)
@patch("kagura_memory.cli.load_config")
@patch("kagura_memory.cli.KaguraClient")
def test_cli_selector_flag_prints_one_note_and_is_still_sent(
    mock_client_cls: Any, mock_config: Any, flag: str, expected: bool
) -> None:
    mock_client = _mock_cli_client(mock_client_cls, mock_config)
    result = CliRunner().invoke(main, ["context", "search-config", CTX, flag])
    assert result.exit_code == 0, result.output
    assert mock_client.update_search_config.await_args.kwargs["llm_selector_enabled"] is expected
    assert result.stderr.count("--llm-selector/--no-llm-selector is deprecated") == 1
    assert "0.191.0" in result.stderr
    assert json.loads(result.stdout)["config"]["llm_selector_effective"] is False


@patch("kagura_memory.cli.load_config")
@patch("kagura_memory.cli.KaguraClient")
def test_cli_without_the_selector_flag_sends_none_and_prints_no_note(
    mock_client_cls: Any, mock_config: Any
) -> None:
    mock_client = _mock_cli_client(mock_client_cls, mock_config)
    result = CliRunner().invoke(main, ["context", "search-config", CTX, "--fusion", "rrf"])
    assert result.exit_code == 0, result.output
    assert mock_client.update_search_config.await_args.kwargs["llm_selector_enabled"] is None
    assert "deprecated" not in result.stderr


def test_cli_selector_flag_warns_once_without_the_client_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real client's DeprecationWarning is replaced by the CLI's stderr note."""
    sent: list[dict[str, Any]] = []
    client = _wire_client(_V0191_REPLY, sent)
    monkeypatch.setattr("kagura_memory.cli.KaguraClient", lambda **_kwargs: client)
    monkeypatch.setattr(
        "kagura_memory.cli.load_config",
        lambda: {"api_key": "key", "mcp_url": "https://test.com/mcp"},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        result = CliRunner().invoke(main, ["context", "search-config", CTX, "--llm-selector"])
    assert result.exit_code == 0, result.output
    assert sent[0]["params"]["arguments"] == {"context_id": CTX, "llm_selector_enabled": True}
    assert result.stderr.count("deprecated") == 1


def test_cli_search_config_help_marks_the_selector_deprecated() -> None:
    result = CliRunner().invoke(main, ["context", "search-config", "--help"])
    assert result.exit_code == 0, result.output
    help_text = " ".join(result.output.split())
    assert "--llm-selector / --no-llm-selector Deprecated" in help_text
    assert "CTX_UUID --no-llm-selector" not in help_text


# ===========================================================================
# #358: SearchConfig.user_fact_mark_state, features.user_fact_mark_require_plan
# (memory-cloud v0.190.0, #3076)
# ===========================================================================


@pytest.mark.parametrize("state", ["off", "on", "plan", "paused"])
def test_search_config_reads_user_fact_mark_state(state: str) -> None:
    """The three v0.190.0 values, and a newer one passing as a plain ``str``."""
    config = SearchConfig.model_validate({**_V0191_CONFIG, "user_fact_mark_state": state})
    assert config.user_fact_mark_state == state


@pytest.mark.parametrize(
    "sent",
    [{}, {"user_fact_mark_state": None}],
    ids=["older-server-or-undetermined-mcp", "undetermined-rest"],
)
def test_search_config_without_user_fact_mark_state(sent: dict) -> None:
    config = SearchConfig.model_validate({**_V0191_CONFIG, **sent})
    assert config.user_fact_mark_state is None


def test_search_config_user_fact_mark_state_does_not_follow_the_lane() -> None:
    config = SearchConfig.model_validate(
        {**_V0191_CONFIG, "user_facts_lane": False, "user_fact_mark_state": "on"}
    )
    assert config.user_facts_lane is False
    assert config.user_fact_mark_state == "on"


@pytest.mark.asyncio
async def test_update_search_config_returns_user_fact_mark_state() -> None:
    reply = {**_V0191_REPLY, "config": {**_V0191_CONFIG, "user_fact_mark_state": "plan"}}
    result, arguments = await _run(
        reply, lambda c: c.update_search_config(CTX, user_facts_lane=True)
    )
    # Computed by the server: nothing new is sent.
    assert arguments == {"context_id": CTX, "user_facts_lane": True}
    assert result["config"]["user_fact_mark_state"] == "plan"
    assert SearchConfig.model_validate(result["config"]).user_fact_mark_state == "plan"


@pytest.mark.asyncio
async def test_get_context_info_reads_user_fact_mark_state() -> None:
    reply = {
        "status": "success",
        "context": {
            "id": CTX,
            "name": "dev",
            "search_config": {
                "semantic_weight": 0.6,
                "bm25_weight": 0.4,
                "fetch_factor": 3,
                "use_rerank": False,
                "llm_selector_enabled": False,
                "llm_selector_effective": False,
                "user_facts_lane": True,
                "user_fact_mark_state": "on",
            },
        },
    }
    info, _ = await _run(reply, lambda c: c.get_context_info(CTX))
    assert info.context.search_config.user_fact_mark_state == "on"


@pytest.mark.parametrize(
    ("features", "expected"),
    [({"user_fact_mark_require_plan": True}, True), ({}, False)],
    ids=["on", "older-server"],
)
def test_server_features_user_fact_mark_require_plan(features: dict, expected: bool) -> None:
    flags = ServerFeatures.model_validate(features)
    assert flags.user_fact_mark_require_plan is expected
    assert "user_fact_mark_require_plan" not in (flags.model_extra or {})
