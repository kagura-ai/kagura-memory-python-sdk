"""memory-cloud v0.185.0-v0.191.0 (SDK #356, #357, #358).

**0.185.0-0.189.0 (#356).** ``RollbackSummary`` reads the three supersede-link
counters of a run that applied links (0.188.0, memory-cloud#3020) and
``IndexerStatusResponse`` the resource's ``pending_events`` (0.186.0,
memory-cloud#3038), ``SleepReport`` its ``budget_limited_phases`` (0.186.0,
memory-cloud#3019); the workspace memory limit is a ``memories`` quota
(0.187.0, memory-cloud#3022). From 0.189.0 (memory-cloud#3068) a context
editor who changes ``user_facts_lane`` while the deployment runs the
user-fact mark is refused with ``permission_denied`` and ``required_role``.
"""

from __future__ import annotations

import json
from typing import Any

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
