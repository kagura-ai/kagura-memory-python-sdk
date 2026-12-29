"""CLI for Kagura Memory SDK."""

import asyncio
import json
import math
import os
import sys
import unicodedata
import uuid
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, get_args

import click
from pydantic import BaseModel

from ._auth import (
    _DEFAULT_MCP_URL,
    _SOURCE_LABEL,
    _config_credential,
    _config_label,
    _OAuthAuth,
    _resolve_config_auth,
    _resolve_typed_secret_auth,
    _StaticAuth,
    _typed_value_account_note,
    _unused_config_url_notice,
)
from ._guardrail_export import write_guardrail_block
from ._http import (
    mcp_url_with_query,
    normalize_add_tools,
    normalize_guardrails,
    normalize_notices,
    normalize_tool_profile,
    normalize_uuid,
    path_segment,
    validate_lat_lon,
)
from ._version import meets_minimum
from .auth.cli import auth as _auth_group
from .claude_code import MCP_SERVER_NAME
from .client import (
    _LIST_CONTEXTS_DETAILS_MAX_LIMIT,
    _LIST_CONTEXTS_MAX_LIMIT,
    KaguraClient,
    _details_page_over_cap,
)
from .config import load_config
from .doctor import run_doctor
from .exceptions import (
    KaguraCapacityLockedError,
    KaguraError,
    KaguraFeatureNotAvailableError,
    KaguraFileBlockedError,
    KaguraFileScanPendingError,
    KaguraPartialRollbackError,
    KaguraQuotaError,
    KaguraServiceUnavailableError,
    KaguraVersionConflictError,
    _exc_message,
)
from .files_client import FilesClient
from .logger import VerboseLogger
from .memory_client import MemoryClient
from .models import (
    _BOOTSTRAP_MIN_CHARS,
    _MAX_CHARS_MAX,
    _MAX_CHARS_MIN,
    _RECALL_FULL_MAX,
    _RECALL_MIN_CHARS,
    BootstrapFormat,
    BootstrapResponse,
    DedupeMode,
    FileObject,
    GuardrailDigest,
    ListOrderBy,
    MeasurementAggregate,
    MeasurementPeriod,
    MeasurementUnitMode,
    RecallOrder,
    RecallVerbosity,
    ResourceEventRequest,
    RollbackSummary,
    SearchConfig,
    SleepReportDetail,
    UserFactMark,
    _validate_hybrid_weights,
)
from .resource_client import ResourceClient
from .setup_claude import run_setup_claude
from .setup_harness import HarnessName, run_setup_harness
from .workspace_client import WorkspaceClient

_PROGRESS_CHOICES = ["rich", "json", "none"]


class _FloatRange(click.FloatRange):
    """``click.FloatRange`` that refuses NaN (#285).

    Every comparison with NaN is false, so click's range check lets ``nan``
    through, and it was sent as the value.
    """

    def convert(self, value: Any, param: click.Parameter | None, ctx: click.Context | None) -> Any:
        rv = super().convert(value, param, ctx)
        if math.isnan(rv):
            self.fail(f"{rv} is not in the range {self._describe_range()}.", param, ctx)
        return rv


def _resolve_progress_logger(verbose: int, progress: str | None) -> VerboseLogger | None:
    """Resolve ``-v`` / ``--progress`` CLI flags to a ``VerboseLogger`` (or None).

    Issue #108 precedence rule (canonical):

    1. ``--progress`` explicit wins; format is exactly its value.
    2. ``--progress`` omitted → ``rich`` if ``-v`` count ≥ 1, else ``none``.
    3. ``-v`` level controls Rich verbosity (1=actions, 2=details, 3=debug).
       For ``--progress=json``, ``-v`` is ignored — JSON path always emits all
       ``kind`` values (downstream consumers filter).
    4. ``--progress=none`` is always silent regardless of ``-v`` count.

    Returns ``None`` for the silent path so entry points can keep
    ``logger: VerboseLogger | None = None`` and normalize internally.
    """
    if progress is not None:
        progress = progress.lower()
    if progress == "none":
        return None
    if progress == "json":
        # level is irrelevant for JSON; pick the max so explicit -v isn't lost
        # if the caller later switches output_format at the logger level.
        return VerboseLogger(level=max(1, verbose), output_format="json")
    if progress == "rich":
        return VerboseLogger(level=max(1, verbose), output_format="rich")
    # progress was omitted — fall back to -v presence.
    if verbose >= 1:
        return VerboseLogger(level=verbose, output_format="rich")
    return None


# =============================================================================
# Helper Functions
# =============================================================================


def _parse_tags(tags: str | None) -> list[str] | None:
    """Parse comma-separated tags string into a list, or None if empty."""
    if not tags:
        return None
    parsed = [t.strip() for t in tags.split(",") if t.strip()]
    return parsed or None


def _blank_to_none(value: str | None) -> str | None:
    """``None`` for an unset or blank option value, as :func:`_parse_tags` treats one."""
    return value if value is not None and value.strip() else None


def _source_ref_option(ctx, param, value: str | None) -> str | None:
    """Refuse a blank ``--source-ref`` as a usage error.

    Dropping it, as from an unset shell variable, would list every source.
    """
    if value is not None and not value.strip():
        raise click.BadParameter("must not be empty; leave the option out to list every source")
    return value


def _measure_tags_option(ctx, param, value: str | None) -> str | None:
    """Refuse a ``--tags`` of the measurement lists that names no tag, as a usage error.

    Dropping it, as from an unset shell variable, would list every observation.
    """
    if value is not None and _parse_tags(value) is None:
        raise click.BadParameter(
            "must name at least one tag; leave the option out to list every observation"
        )
    return value


def _observations_option(ctx, param, value: str | None) -> str | None:
    """Refuse a blank ``--observations`` as a usage error.

    Dropping it would store the memory without its observations.
    """
    if value is not None and not value.strip():
        raise click.BadParameter(
            "must not be empty; leave the option out to store a memory without observations"
        )
    return value


def _idempotency_key_option(ctx, param, value: str | None) -> str | None:
    """Refuse a blank ``--idempotency-key`` as a usage error.

    Dropping it would send a write that is not safe to repeat.
    """
    if value is not None and not value.strip():
        raise click.BadParameter("must not be empty; leave the option out to write without a key")
    return value


_DETAILS_EXAMPLE = '\'{"location": {"lat": 35.68, "lon": 139.76}}\''


def _parse_json_object(
    value: str | None, flag: str = "--details", example: str = _DETAILS_EXAMPLE
) -> dict[str, Any] | None:
    """Parse a JSON object option (``--details`` by default) into a dict, or None if blank.

    One parser for every JSON-object flag: ``--details``, ``--details-patch``
    and ``kagura list --filters``. Blank (or whitespace-only) means unset,
    matching :func:`_parse_tags` — a shell expansion of an empty variable
    should not be a usage error.

    Args:
        value: The option's string, or ``None``.
        flag: The flag named in the error message.
        example: A valid value shown after ``flag`` in the error message.

    Raises:
        click.UsageError: If the string is not valid JSON, or is valid JSON but
            not an object (the MCP arguments these flags fill are typed
            ``object``).
    """
    if value is None or not value.strip():
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as e:
        raise click.UsageError(f"Invalid JSON for {flag}: {_exc_message(e)}") from e
    if not isinstance(parsed, dict):
        raise click.UsageError(
            f"{flag} must be a JSON object, got {type(parsed).__name__}. Example: {flag} {example}"
        )
    return parsed


_OBSERVATIONS_EXAMPLE = '\'[{"metric": "weight_kg", "value": 71.5, "unit": "kg"}]\''


def _parse_observations(value: str | None) -> list[dict[str, Any]] | None:
    """Parse ``--observations``, a JSON array of objects, or None if unset.

    A blank value is refused before this, by :func:`_observations_option`.

    Raises:
        click.UsageError: If the string is not valid JSON, or not an array of
            objects.
    """
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as e:
        raise click.UsageError(f"Invalid JSON for --observations: {_exc_message(e)}") from e
    if not isinstance(parsed, list) or not all(isinstance(entry, dict) for entry in parsed):
        raise click.UsageError(
            "--observations must be a JSON array of objects. "
            f"Example: --observations {_OBSERVATIONS_EXAMPLE}"
        )
    return parsed


def _parse_location(location: str | None) -> dict[str, Any] | None:
    """Parse ``lat,lon[,label]`` into a ``details.location`` payload, or None.

    Blank (or whitespace-only) means unset, matching :func:`_parse_tags` and
    :func:`_parse_json_object`, rather than failing with a confusing arity error.

    Raises:
        click.UsageError: On wrong arity, non-numeric coordinates, or
            coordinates outside their valid range.
    """
    if location is None or not location.strip():
        return None
    parts = [p.strip() for p in location.split(",")]
    if len(parts) not in (2, 3):
        raise click.UsageError(f"--location must be 'lat,lon' or 'lat,lon,label', got {location!r}")
    try:
        lat, lon = float(parts[0]), float(parts[1])
    except ValueError as e:
        raise click.UsageError(
            f"--location lat/lon must be numbers, got {parts[0]!r},{parts[1]!r}"
        ) from e
    # Same range rule as KaguraClient.recall_nearby — one definition, two surfaces.
    try:
        validate_lat_lon(lat, lon)
    except ValueError as e:
        raise click.UsageError(f"--location {_exc_message(e)}") from e

    payload: dict[str, Any] = {"lat": lat, "lon": lon}
    if len(parts) == 3 and parts[2]:
        payload["label"] = parts[2]
    return payload


def _build_details(details: str | None, location: str | None) -> dict[str, Any] | None:
    """Combine --details and --location into a single details payload.

    ``--location`` is a shorthand that writes ``details.location``. Supplying
    both a ``location`` key in --details and --location is rejected rather than
    silently resolved, so neither value is quietly dropped.
    """
    parsed = _parse_json_object(details)
    loc = _parse_location(location)
    if loc is None:
        return parsed
    if parsed and "location" in parsed:
        raise click.UsageError(
            "--location conflicts with the 'location' key in --details. Use one or the other."
        )
    return {**(parsed or {}), "location": loc}


async def _current_details_for_merge(
    client: KaguraClient, context_id: str, memory_id: str, flag: str = "--merge-details"
) -> dict[str, Any]:
    """Read the memory's current ``details`` for ``update-memory``'s merge fallback.

    Only on a server without ``details_patch`` (before memory-cloud 0.140.0);
    a newer one merges ``--merge-details`` / ``--details-patch`` in one call.

    ``null`` or absent details are ``{}``. Anything short of the whole object is
    refused, because merging onto a partial read would silently drop the keys
    that were not returned: memory-cloud 0.78.0+ bounds a reference reply, so a
    large ``details`` is left out with ``details_omitted``/``details_total_chars``
    markers in place of the key (a paging caller gets ``details_json`` slices
    instead). Any of those markers refuses the merge — a truthy
    ``details_omitted``, a ``details_json`` page, or a ``details_total_chars``
    size without the ``details`` key itself — since a marker without the object
    can only mean a bounded read. ``flag`` names the option the messages are about.

    Raises:
        click.ClickException: If the reply carries no memory object, its
            details were omitted or paged, or they are not a JSON object.
    """
    result = await client.reference(context_id=context_id, memory_id=memory_id)
    memory = result.get("memory") if isinstance(result, dict) else None
    if not isinstance(memory, dict):
        raise click.ClickException(f"{flag}: the reference reply carried no memory object")
    if (
        memory.get("details_omitted")
        or "details_json" in memory
        or ("details" not in memory and "details_total_chars" in memory)
    ):
        total = memory.get("details_total_chars")
        size = (
            f" ({total} characters)"
            if isinstance(total, int) and not isinstance(total, bool)
            else ""
        )
        raise click.ClickException(
            f"{flag}: the memory's current details could not be read in full{size}; "
            "the server bounds a reference reply and this CLI cannot page it yet. Send the "
            f"complete object with --details and without {flag} (the MCP reference "
            "tool returns the whole object with max_chars up to 100000 or details_offset "
            "paging)."
        )
    current = memory.get("details")
    # An absent key with no marker is null details only because reference()
    # sends no ``fields`` selection: the server then returns ``details`` whole
    # or with the markers above (memory-cloud 0.78.0+, #1685). A future
    # ``fields=`` on reference() must keep "details" in it, or this would
    # merge onto {}.
    if current is None:
        return {}
    if not isinstance(current, dict):
        raise click.ClickException(f"{flag}: the memory's current details are not a JSON object")
    return current


def _require_context_id(context_id: str | None, config: dict[str, Any]) -> str:
    """Return the context from the command line, else ``.kagura.json``.

    The hint names neither ``--context-id`` nor a positional argument:
    commands take the context either way.
    """
    ctx_id = context_id or config.get("context_id") or ""
    if not ctx_id:
        raise click.ClickException(
            "context_id required. Pass the context ID or set context_id in .kagura.json"
        )
    return ctx_id


def _cli_error_message(e: BaseException, message: str | None = None) -> str:
    """The ``Error:`` text for a failed command — the message plus gate details (#256).

    A quota refusal adds when it resets, and a quota or feature gate the
    plan that lifts it (``display (key)`` when the server sent both), so the
    operator does not have to dig them out of the prose. The capacity lock
    adds its cleanup page (unless the server's ``help`` already names it), a
    503 how long to wait, a refused ``expected_version`` the memory's current
    version (#302), and any server error its ``help`` and ``correlation_id``
    (#299). ``message`` replaces the first line when a
    command words the failure itself.
    """
    lines = [_exc_message(e) if message is None else message]
    if isinstance(e, KaguraQuotaError) and e.resets_at is not None:
        lines.append(f"  Resets at: {e.resets_at.isoformat()}")
    if isinstance(e, (KaguraQuotaError, KaguraFeatureNotAvailableError)):
        key, display = e.required_plan, e.required_plan_display
        plan = f"{display} ({key})" if display and key and display != key else display or key
        if plan:
            lines.append(f"  Required plan: {plan}")
    if (
        isinstance(e, KaguraCapacityLockedError)
        and e.cleanup_url
        and e.cleanup_url not in (e.help or "")
    ):
        lines.append(f"  Clean up or re-subscribe: {e.cleanup_url}")
    if isinstance(e, KaguraServiceUnavailableError) and e.retry_after is not None:
        lines.append(f"  Retry after: {e.retry_after:g} s")
    if isinstance(e, KaguraVersionConflictError) and e.current_version is not None:
        lines.append(f"  Current version: {e.current_version}")
    if isinstance(e, KaguraFileScanPendingError):
        wait = f"wait {e.retry_after} s" if e.retry_after is not None else "wait a moment"
        lines.append(
            f"  The malware scan of file {e.file_id or '(unknown)'} has not finished: "
            f"{wait} and run the command again."
        )
    if isinstance(e, KaguraFileBlockedError):
        lines.append(
            f"  File {e.file_id or '(unknown)'} was blocked by the malware scan "
            f"(scan_status: {e.scan_status or 'unknown'}); it cannot be downloaded."
        )
    if isinstance(e, KaguraError):
        if e.help:
            lines.append(f"  Help: {e.help}")
        if e.correlation_id:
            lines.append(f"  Correlation ID: {e.correlation_id}")
    return "\n".join(lines)


def _notices_option(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    """``--notices off``; None when absent.

    memory-cloud reads only ``off`` (trimmed, any case) and ignores any other
    value, so anything else is refused here instead.
    """
    if value is None:
        return None
    try:
        return normalize_notices(value)
    except ValueError as e:
        raise click.BadParameter(str(e)) from None


def _echo_unused_config_url(
    config: dict[str, Any],
    resolved: _StaticAuth | _OAuthAuth | None = None,
    *,
    config_key_first: bool = False,
) -> None:
    """Say on stderr, in one line, that ``.kagura.json``'s mcp_url was not used.

    Only when the loaded file names an ``mcp_url`` that differs from the URL
    the command's credential goes to (see
    :func:`~kagura_memory._auth._unused_config_url_notice`); stdout stays
    parseable. ``resolved`` is the command's credential; without it (the MCP
    commands, which build ``KaguraClient`` from :func:`_config_credential`)
    it is resolved again here the same way, only when the file names a URL.
    """
    if getattr(config, "path", None) is None or not config.get("mcp_url"):
        return
    if resolved is None:
        try:
            resolved = _resolve_config_auth(config, config_key_first=config_key_first)
        except Exception:  # noqa: BLE001 - the command reports its own credential error
            return
    notice = _unused_config_url_notice(config, resolved, config_key_first=config_key_first)
    if notice:
        click.echo(notice, err=True)


def _config_client(config: dict[str, Any]) -> KaguraClient:
    """``KaguraClient`` for an MCP command, from the loaded ``config``.

    A usable ``.kagura.json`` api_key is passed explicitly and so outranks
    ``KAGURA_API_KEY`` and the OAuth profile, together with that same file's
    mcp_url (else the default). Without one nothing is passed, and
    ``KaguraClient`` pairs ``KAGURA_API_KEY`` with ``KAGURA_MCP_URL`` (else the
    default) and a profile's token with the profile's stored URL: the file's
    mcp_url is never forwarded with a credential from elsewhere.
    """
    api_key, mcp_url = _config_credential(config)
    client = KaguraClient(api_key=api_key, mcp_url=mcp_url)
    _echo_unused_config_url(config, config_key_first=True)
    return client


def _run_client_command(
    operation: Callable[[KaguraClient, str], Awaitable[dict[str, Any]]],
    context_id: str | None,
    *,
    needs_context: bool = True,
    footer: Callable[[dict[str, Any]], str | None] | None = None,
    render: Callable[[dict[str, Any]], str] | None = None,
    notices: str | None = None,
) -> None:
    """
    Execute a client operation with standard boilerplate.

    Handles: config loading, context resolution, client lifecycle,
    async execution, JSON output, and error handling. The client comes from
    :func:`_config_client`: a ``.kagura.json`` api_key (with that file's
    mcp_url) outranks everything else; without one, ``KaguraClient`` runs the
    credential resolution chain (env → OAuth profile), so commands work
    seamlessly after a ``kagura auth login`` even if .kagura.json is absent.

    ``footer`` builds an optional line from the result, printed on stderr
    after the JSON so stdout stays parseable. ``render`` replaces the JSON
    on stdout with its text (a table). ``notices`` (``"off"``) puts
    ``?notices=off`` on the MCP URL of this one call, whichever credential
    source resolved it (#349); nothing is stored.
    """
    try:
        config = load_config()

        ctx_id = _require_context_id(context_id, config) if needs_context else ""

        client = _config_client(config)
        if notices is not None:
            client.mcp_url = mcp_url_with_query(client.mcp_url, notices=notices)

        async def _run() -> dict[str, Any]:
            async with client:
                return await operation(client, ctx_id)

        result = asyncio.run(_run())
        if render is not None:
            click.echo(render(result))
        else:
            click.echo(json.dumps(result, indent=2, ensure_ascii=False))
        note = footer(result) if footer is not None else None
        if note:
            click.echo(note, err=True)

    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(_cli_error_message(e)) from e


# Reply fields the CLI prints only when the server sent them: they belong to
# optional or experimental server features, so an unset one is not printed as
# null / 0 (memory-cloud#3245).
_PRINTED_WHEN_SENT: dict[type[BaseModel], tuple[str, ...]] = {
    BootstrapResponse: ("questions",),
    SearchConfig: ("user_facts_lane_rows", "user_facts_lane_chars", "sleep_jobs"),
    SleepReportDetail: ("withheld",),
    RollbackSummary: (
        "lane_picks_reversed",
        "lane_picks_kept",
        "lane_evictions_kept",
        "lane_questions_withdrawn",
        "lane_questions_kept",
        "lane_answers_kept",
        "bundles_reverted",
        "bundles_kept",
    ),
}


def _without_unsent(reply: BaseModel, dumped: dict[str, Any]) -> dict[str, Any]:
    """``dumped`` (``reply.model_dump``) less the ``_PRINTED_WHEN_SENT`` fields not sent.

    A field that reads ``None`` because the SDK cannot read what the server
    sent is left out too; an unreadable ``RollbackSummary`` counter reads, and
    prints, 0. Nested models are covered; lists are not (none holds one).
    """
    for name in _PRINTED_WHEN_SENT.get(type(reply), ()):
        if name not in reply.model_fields_set or getattr(reply, name) is None:
            dumped.pop(name, None)
    for name in type(reply).model_fields:
        value = getattr(reply, name)
        if isinstance(value, BaseModel) and isinstance(dumped.get(name), dict):
            _without_unsent(value, dumped[name])
    return dumped


def _force_utf8_io() -> None:
    """Pin stdout/stderr to UTF-8 so non-ASCII output cannot crash the CLI.

    On Japanese/Chinese Windows the console codec defaults to cp932/cp950/gbk,
    where status glyphs (e.g. the check mark printed by ``kagura auth refresh``)
    raised ``UnicodeEncodeError`` and aborted the command (issue #197). UTF-8
    represents every character; ``errors="replace"`` is a belt-and-braces
    backstop for any stream that still cannot be reconfigured to UTF-8.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, LookupError, OSError):
            # Stream is detached or refuses reconfiguration; leave it as-is.
            pass


@click.group()
@click.version_option(package_name="kagura-memory", prog_name="kagura")
def main():
    """Kagura Memory Cloud CLI - AI-driven memory management."""
    _force_utf8_io()


# Register the `kagura auth` sub-group (OAuth2 device-flow). Defined in
# auth/cli.py so the auth surface stays in its own module; this line is
# the wiring point.
main.add_command(_auth_group, name="auth")


def _register_secret_command(
    main_group: click.Group, *, import_secret: Callable[[], click.Command] | None = None
) -> None:
    """Register the `kagura secret` sub-group (zero-knowledge secret store, #216).

    Its crypto deps (pyrage/keyring) ship in the optional ``[secret]`` extra, so
    the import can fail on a base install — fall back to a stub that points the
    operator at the extra instead of breaking the whole CLI. Any *other* import
    failure (e.g. a real bug in ``secrets.cli``) is re-raised so it isn't masked.

    ``import_secret`` is an injection seam for tests; production uses the real
    package import.
    """

    def _default_import() -> click.Command:
        from .secrets.cli import secret as secret_group

        return secret_group

    importer = import_secret or _default_import
    try:
        secret_group: click.Command | None = importer()
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] not in {"pyrage", "keyring"}:
            raise
        secret_group = None

    if secret_group is not None:
        main_group.add_command(secret_group, name="secret")
        return

    @main_group.command(name="secret", context_settings={"ignore_unknown_options": True})
    @click.argument("_args", nargs=-1, type=click.UNPROCESSED)
    def _secret_stub(_args: tuple[str, ...]) -> None:
        """Zero-knowledge secret store (requires the [secret] extra)."""
        raise click.ClickException(
            "the `kagura secret` commands require optional crypto dependencies. "
            "Install them with:  pip install 'kagura-memory[secret]'"
        )


_register_secret_command(main)


@main.group()
def config():
    """Manage configuration."""
    pass


@config.command(name="show")
def config_show():
    """Show current configuration."""
    try:
        cfg = load_config()
        # Mask API key
        if "api_key" in cfg and cfg["api_key"]:
            cfg["api_key"] = cfg["api_key"][:8] + "..." + cfg["api_key"][-4:]
        click.echo(json.dumps(cfg, indent=2, ensure_ascii=False))
    except Exception as e:
        click.echo(f"Error loading config: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option("--profile", default=None, help="OAuth profile to inspect")
@click.option("--json", "json_output", is_flag=True, help="Emit machine-readable JSON")
def doctor(profile, json_output):
    """Diagnose common setup, auth, MCP, and connectivity issues."""
    report = run_doctor(profile=profile)
    if json_output:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        for check in report.checks:
            click.echo(f"{check.status.upper()} {check.message}")
    raise SystemExit(report.exit_code)


# =============================================================================
# Direct MCP Tool Commands
# =============================================================================


@main.command()
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option("--summary", "-s", required=True, help="Memory summary (for search)")
@click.option("--content", required=True, help="Memory content (full text)")
@click.option("--type", "-t", "memory_type", default="note", help="Memory type")
@click.option("--importance", "-i", type=float, default=0.5, help="Importance 0.0-1.0")
@click.option("--tags", help="Comma-separated tags (e.g., 'python,fastapi')")
@click.option(
    "--source-uri",
    help="Origin URI (e.g., file:///path/to/note.md, vault://my-vault/note)",
)
@click.option(
    "--source-type",
    type=click.Choice(["file", "url", "vault", "api", "manual"], case_sensitive=False),
    default=None,
    help="Origin classification. Opt-in: omitted means no provenance is stamped.",
)
@click.option(
    "--linked-memory-ids",
    help="Comma-separated memory UUIDs to link via declared_link edges",
)
@click.option(
    "--linked-source-uris",
    help="Comma-separated source URIs to resolve to memories and link",
)
@click.option(
    "--details",
    help="Structured details as an inline JSON object. Coordinates live under "
    "the 'location' key and must be JSON numbers, not strings: "
    '\'{"location": {"lat": 35.68, "lon": 139.76}}\'',
)
@click.option(
    "--location",
    help="Shorthand for details.location: 'lat,lon' or 'lat,lon,label'",
)
@click.option(
    "--observed-at",
    help="When the fact held, not the write time: YYYY-MM-DD or an ISO 8601 datetime "
    "(naive = UTC). Stored as details.observed_at (server v0.127.0+).",
)
@click.option(
    "--dedupe",
    type=click.Choice(get_args(DedupeMode)),
    help="suggest (server default); check: write nothing when a near-duplicate exists "
    "and print it (status duplicate_candidate, exit 0: a result, not an error); off: "
    "never suggest a supersede for this memory, permanently (server v0.93.0+).",
)
@click.option(
    "--tags-normalize",
    is_flag=True,
    default=False,
    help="Store each tag under the context's established spelling; lint reports each "
    "mapping as tag_normalized (server v0.93.0+).",
)
@click.option(
    "--observations",
    callback=_observations_option,
    help="Numeric observations stored with this memory, all or nothing, as a JSON array "
    f"of 1-50 objects (metric, value, unit, measured_at): {_OBSERVATIONS_EXAMPLE}. "
    "Needs --idempotency-key (server v0.225.0+).",
)
@click.option(
    "--idempotency-key",
    callback=_idempotency_key_option,
    help="Your own key for a write with --observations: repeating the same command with "
    "it prints the first call's ids (replayed: true) and stores nothing; with other "
    "arguments it is refused (idempotency_key_reused). 1-128 of A-Z a-z 0-9 . _ : -.",
)
def remember(
    context_id: str | None,
    summary: str,
    content: str,
    memory_type: str,
    importance: float,
    tags: str | None,
    source_uri: str | None,
    # click.Choice(case_sensitive=False) returns the choice as listed.
    source_type: Literal["file", "url", "vault", "api", "manual"] | None,
    linked_memory_ids: str | None,
    linked_source_uris: str | None,
    details: str | None,
    location: str | None,
    observed_at: str | None,
    dedupe: DedupeMode | None,
    tags_normalize: bool,
    observations: str | None,
    idempotency_key: str | None,
) -> None:
    """
    Store a memory directly (without AI analysis).

    Coordinates in --details must be JSON numbers, not strings: the server
    rejects string-typed lat/lon with a 422 by design. Updating a memory
    replaces details wholesale; `kagura update-memory --merge-details` revises
    location while keeping the other keys (or re-send them yourself).

    \b
    Examples:
      kagura remember -s "FastAPI DI pattern" --content "Use Depends()..."
      kagura remember -c dev -s "OAuth2 setup" --content "..." --tags "auth,oauth"
      kagura remember -s "Spec" --content "$(cat spec.md)" \\
        --source-uri file:///spec.md --source-type file
      kagura remember -s "Coffee with Sato" --content "..." \\
        --location "35.68,139.76,Tokyo HQ"
      kagura remember -s "Release 2.0 shipped" --content "..." --observed-at 2026-11-01
      kagura remember -s "Deploy key rotated" --content "..." --dedupe check
      kagura remember -s "Morning weigh-in after the trip" --content "..." \\
        --observations '[{"metric": "weight_kg", "value": 71.5, "unit": "kg"}]' \\
        --idempotency-key weigh-in-2026-12-27
    """
    details_payload = _build_details(details, location)
    observation_list = _parse_observations(observations)

    async def op(client: KaguraClient, ctx: str) -> dict[str, Any]:
        return await client.remember(
            context_id=ctx,
            summary=summary,
            content=content,
            type=memory_type,
            importance=importance,
            tags=_parse_tags(tags),
            source_uri=source_uri,
            source_type=source_type,
            linked_memory_ids=_parse_tags(linked_memory_ids),
            linked_source_uris=_parse_tags(linked_source_uris),
            details=details_payload,
            observed_at=_blank_to_none(observed_at),
            dedupe=dedupe,
            tags_normalize=tags_normalize,
            observations=observation_list,
            idempotency_key=idempotency_key,
        )

    _run_client_command(op, context_id)


# The memory-cloud release that declares each recall shape argument (#298).
# From 0.82.0 the server refuses an argument it does not declare
# (invalid_argument) and lists it in the envelope's ``unknown_arguments``.
_RECALL_SHAPE_FLOORS = {"verbosity": "0.108.0", "full": "0.114.0", "max_chars": "0.82.0"}
# memory-cloud#3155: --verbosity minimal and recall's --max-chars under 10000.
# The argument is declared from the floors above, so an older server refuses
# the value (validation_error), never the name; never retried.
_RECALL_SMALL_FLOOR = "0.202.0"


def _unknown_arguments(err: BaseException) -> list[str] | None:
    """The argument names an ``invalid_argument`` refusal lists, else ``None`` (#1742).

    From memory-cloud 0.82.0 a tool refuses an argument it does not declare
    and names it in the envelope's ``unknown_arguments``, which the client
    keeps in ``KaguraError.details``. Read from there, never from the
    message. ``None`` when ``err`` carries no such list (another error, an
    older server, or a ``details`` that is not an object).
    """
    details = getattr(err, "details", None)
    listed = details.get("unknown_arguments") if isinstance(details, dict) else None
    if not isinstance(listed, list):
        return None
    return [name for name in listed if isinstance(name, str)]


def _refused_shape_args(err: KaguraError, shape: dict[str, Any]) -> list[str]:
    """The recall shape arguments to retry without after ``err``; ``[]``: no retry (#298).

    Only an ``invalid_argument`` refusal of a call that sent one of them
    counts, read from the code and never from the message. The server lists
    what it refused in ``unknown_arguments`` (``KaguraError.details``), so
    only those are dropped: 0.108.0-0.113.x keeps ``verbosity``. A refusal
    that lists none of them is not about them. Without a readable list
    (``details`` missing or without it), every one that was sent is dropped.
    """
    if getattr(err, "code", None) != "invalid_argument":
        return []
    sent = [name for name, value in shape.items() if value is not None]
    listed = _unknown_arguments(err)
    if listed is None:
        return sent
    return [name for name in sent if name in listed]


@main.command()
@click.argument("query")
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option("-k", type=int, default=5, help="Number of results (default: 5)")
@click.option(
    "--rerank/--no-rerank",
    default=None,
    help="Request/skip reranking for this call (default: follow the context's search config)",
)
@click.option(
    "--trusted-only",
    is_flag=True,
    help=(
        "Exclude external / connector-ingested memories (filters.trust_tier=trusted; "
        "server v0.24.0+). Use it for reads fed back to an agent, like the SessionStart hook."
    ),
)
@click.option(
    "--verbosity",
    type=click.Choice(get_args(RecallVerbosity)),
    help=(
        "Result detail (server v0.108.0+). compact, the server default: 160-character "
        "summaries without tags; full: uncut summaries, tags, context_summary and scope; "
        "minimal (server v0.202.0+): compact without score, importance, timestamps and "
        "the context fields."
    ),
)
@click.option(
    "--full",
    type=click.IntRange(0, _RECALL_FULL_MAX),
    help=(
        "How many top results carry content, up to 1,500 characters each "
        "(server v0.114.0+; default: the server's, 3 unless set; 0: summaries only)."
    ),
)
@click.option(
    "--max-chars",
    type=click.IntRange(_RECALL_MIN_CHARS, _MAX_CHARS_MAX),
    help=(
        "Response budget in characters, 2000-100000 (server v0.82.0+; default 20000). "
        "Below 10000 needs server v0.202.0+ and --verbosity compact or minimal."
    ),
)
@click.option(
    "--order",
    type=click.Choice(get_args(RecallOrder)),
    help=(
        "relevance (the server default) or date: the same results oldest first, each "
        "with date and date_source, superseded rows included (server v0.182.0+)."
    ),
)
@click.option(
    "--semantic-weight",
    type=click.FloatRange(0.0, 1.0),
    help=(
        "Hybrid weight of the semantic leg for this call only, with --bm25-weight; "
        "the two sum to 1 (server v0.200.0+). The context's search config is unchanged."
    ),
)
@click.option(
    "--bm25-weight",
    type=click.FloatRange(0.0, 1.0),
    help="Hybrid weight of the keyword (BM25) leg for this call only; see --semantic-weight.",
)
def recall(
    query,
    context_id,
    k,
    rerank,
    trusted_only,
    verbosity,
    full,
    max_chars,
    order,
    semantic_weight,
    bm25_weight,
):
    """
    Search memories directly (without AI analysis).

    Without --rerank/--no-rerank the server follows the context's search
    config (memory-cloud v0.69.0+). --rerank applies only when the context
    enables reranking; --no-rerank always skips it.

    The reply is printed as JSON, with each hit's content (when the server
    sends it) right after its summary. --verbosity, --full and --max-chars
    are sent only when given. A server from v0.82.0 that predates one of
    them refuses it (invalid_argument); the command then retries once
    without the ones the server lists as refused (all three it sent when the
    reply does not list them) and says so on stderr. --order is sent only
    when given and never retried without: an older server's refusal is the
    error. When the context's user facts lane ran, the reply's user_facts
    (rows apart from the results) are also listed on stderr after the JSON.

    A row's origin says whose record it is when it is not your own manual
    write (connector, turns, agent, member, unknown or sleep; server
    v0.214.0+). It is absent on your own, and on every row from an older
    server.

    A row's measurement_count is the number of measurements stored with that
    memory (server v0.230.0+); it is absent when there are none.

    --verbosity minimal and a --max-chars below 10000 need memory-cloud
    0.202.0+; --verbosity full needs --max-chars of at least 10000. Without
    --verbosity a small budget is sent as given (a deployment whose default
    is full refuses it). An older server's refusal is never retried; stderr
    names the floor.

    --semantic-weight and --bm25-weight go together and sum to 1: this
    search alone fuses its semantic and keyword legs with these weights
    (memory-cloud 0.200.0+); the reply then carries hybrid_weights. Like
    --order they are sent only when given and never retried without.

    \b
    Examples:
      kagura recall "FastAPI dependency injection"
      kagura recall "OAuth2 implementation" -k 10
      kagura recall -c dev "error handling pattern"
      kagura recall "latency-sensitive lookup" --no-rerank
      kagura recall "project context" --trusted-only --verbosity full
      kagura recall "deploy runbook" --full 1 --max-chars 40000
      kagura recall "deploy runbook" --verbosity minimal --max-chars 2000
      kagura recall "release notes" --full 0
      kagura recall "where the team meets" --order date
      kagura recall "ABC-1234 waterproof" --semantic-weight 0.4 --bm25-weight 0.6
    """
    try:
        _validate_hybrid_weights(semantic_weight, bm25_weight, None)
    except ValueError as e:
        raise click.UsageError(f"--semantic-weight/--bm25-weight: {e}") from e
    if verbosity == "full" and max_chars is not None and max_chars < _MAX_CHARS_MIN:
        raise click.UsageError(
            f"--verbosity full needs --max-chars of at least {_MAX_CHARS_MIN}; "
            "pass --verbosity compact or minimal under it"
        )
    floors = dict(_RECALL_SHAPE_FLOORS)
    if verbosity == "minimal":
        floors["verbosity"] = _RECALL_SMALL_FLOOR
    filters = {"trust_tier": "trusted"} if trusted_only else None
    shape: dict[str, Any] = {"verbosity": verbosity, "full": full, "max_chars": max_chars}
    # #3004: only when given, so a default call is the request it was before.
    extra: dict[str, Any] = {"order": order} if order is not None else {}
    if semantic_weight is not None:
        # #3149: the same rule — only when given.
        extra["semantic_weight"] = semantic_weight
        extra["bm25_weight"] = bm25_weight

    async def op(client: KaguraClient, ctx: str) -> dict[str, Any]:
        async def call(shape_args: dict[str, Any]) -> dict[str, Any]:
            return await client.recall(
                context_id=ctx,
                query=query,
                k=k,
                use_rerank=rerank,
                filters=filters,
                **shape_args,
                **extra,
            )

        try:
            return await call(shape)
        except KaguraError as e:
            # #298: a server below 0.114.0 refuses the SessionStart hook's
            # --full, and below 0.108.0 its --verbosity too. One retry.
            dropped = _refused_shape_args(e, shape)
            if not dropped:
                if semantic_weight is not None and _refuses_hybrid_weights(e):
                    click.echo(_HYBRID_WEIGHTS_NOTE, err=True)
                _echo_small_recall_notes(e, verbosity, max_chars)
                raise
        flags = [f"--{name.replace('_', '-')}" for name in dropped]
        needs = ", ".join(
            f"{flag} needs memory-cloud {floors[name]}+"
            for flag, name in zip(flags, dropped, strict=True)
        )
        click.echo(
            f"note: the server refused the recall (invalid_argument); "
            f"retried without {', '.join(flags)} ({needs}).",
            err=True,
        )
        try:
            return await call({**shape, **dict.fromkeys(dropped)})
        except KaguraError as e:
            # The note named only shape flags; a second refusal with --order
            # or the weights still sent may be about them.
            if getattr(e, "code", None) == "invalid_argument":
                if order is not None:
                    click.echo("note: --order needs memory-cloud 0.182.0+.", err=True)
                if semantic_weight is not None:
                    click.echo(_HYBRID_WEIGHTS_NOTE, err=True)
            retried = {**shape, **dict.fromkeys(dropped)}
            _echo_small_recall_notes(e, retried["verbosity"], retried["max_chars"])
            raise

    _run_client_command(op, context_id, footer=_user_facts_footer)


_HYBRID_WEIGHTS_NOTE = "note: --semantic-weight/--bm25-weight need memory-cloud 0.200.0+."


def _echo_small_recall_notes(
    err: KaguraError, verbosity: str | None, max_chars: int | None
) -> None:
    """Name memory-cloud#3155's floor on stderr after a ``validation_error`` (0.202.0).

    A server from 0.108.0 before 0.202.0 refuses ``--verbosity minimal``, and
    one from 0.82.0 a ``--max-chars`` under 10000, with ``validation_error``
    (the argument is declared, its value is not accepted). Only that code
    counts, and only for the flags the refused call sent.
    """
    if getattr(err, "code", None) != "validation_error":
        return
    if verbosity == "minimal":
        click.echo(
            f"note: --verbosity minimal needs memory-cloud {_RECALL_SMALL_FLOOR}+.", err=True
        )
    if max_chars is not None and max_chars < _MAX_CHARS_MIN:
        click.echo(
            f"note: --max-chars under {_MAX_CHARS_MIN} needs memory-cloud "
            f"{_RECALL_SMALL_FLOOR}+, and --verbosity compact or minimal where the "
            "server's default verbosity is full.",
            err=True,
        )


def _refuses_hybrid_weights(err: KaguraError) -> bool:
    """Whether ``err`` is a server refusing the weights as unknown (#3149).

    A server from 0.82.0 before 0.200.0 answers ``invalid_argument`` and
    lists them in ``unknown_arguments``. A refusal without that list may be
    about anything, so it does not count.
    """
    if getattr(err, "code", None) != "invalid_argument":
        return False
    listed = _unknown_arguments(err)
    return listed is not None and not {"semantic_weight", "bm25_weight"}.isdisjoint(listed)


def _user_facts_footer(result: dict[str, Any]) -> str | None:
    """memory-cloud#3014: name the user facts lane's rows on stderr, after the JSON.

    Only when the reply has the key (the lane ran); the rows are never in
    ``results``. stdout keeps the reply as the server sent it.
    """
    if "user_facts" not in result:
        return None
    rows = result.get("user_facts") or []
    if not rows:
        return "user facts: none (the context's user facts lane found nothing to add)"
    # memory-cloud#3245 (v0.212.0+): rows past the second were dropped for the budget.
    cut = "; more left out to fit --max-chars" if result.get("user_facts_truncated") else ""
    lines = [f"user facts ({len(rows)}, not in results{cut}):"]
    for row in rows:
        summary = row.get("summary") or "(no summary)"
        memory_id = row.get("memory_id")
        lines.append(f"  - {summary} ({memory_id})" if memory_id else f"  - {summary}")
    return "\n".join(lines)


@main.command()
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option("--memory-id", "-m", required=True, help="Seed memory ID to explore from")
@click.option("--depth", "-d", type=int, default=2, help="Traversal depth 1-5")
@click.option("--min-weight", "-w", type=float, default=0.05, help="Min edge weight")
def explore(context_id, memory_id, depth, min_weight):
    """
    Explore related memories via Neural Memory graph.

    \b
    Examples:
      kagura explore -m "abc-123-def"
      kagura explore -c dev -m "abc-123" --depth 3
    """
    _run_client_command(
        lambda client, ctx: client.explore(
            context_id=ctx, memory_id=memory_id, depth=depth, min_weight=min_weight
        ),
        context_id,
    )


@main.command(name="ingest")
@click.argument("source")
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option(
    "--text-provider",
    type=click.Choice(["claude", "gemini", "ollama"], case_sensitive=False),
    default="claude",
    show_default=True,
    help="LLM provider for section/overview summarization.",
)
@click.option(
    "--vision-provider",
    type=click.Choice(["claude", "gemini", "ollama"], case_sensitive=False),
    default="gemini",
    show_default=True,
    help=(
        "Vision LLM provider for image OCR. Images are detected but not yet "
        "OCR'd (the orchestrator does not call describe_image), so this "
        "setting is currently a no-op. Pass --no-vision to skip vision-"
        "provider configuration entirely."
    ),
)
@click.option(
    "--no-vision",
    is_flag=True,
    default=False,
    help="Skip image content (no image bytes sent to any provider).",
)
@click.option(
    "--no-archive",
    is_flag=True,
    default=False,
    help=(
        "Skip uploading the original source bytes to the workspace's "
        "object store. By default the source is archived there and the "
        "resulting file_id is stamped on the overview memory's details "
        "so callers can resolve memory → original bytes later."
    ),
)
@click.option("--tags", help="Comma-separated tags")
@click.option(
    "--importance",
    "-i",
    type=_FloatRange(0.0, 1.0),
    default=0.7,
    show_default=True,
    help="Importance 0.0-1.0 for the overview memory; sections inherit lower.",
)
@click.option(
    "--max-bytes",
    type=int,
    default=100 * 1024 * 1024,
    show_default=True,
    help="Body cap (bytes) for URL/file fetch. Default 100 MB.",
)
@click.option(
    "--timeout-connect",
    type=float,
    default=10.0,
    show_default=True,
    help="HTTP connect timeout (seconds).",
)
@click.option(
    "--timeout-read",
    type=float,
    default=60.0,
    show_default=True,
    help="HTTP read timeout (seconds).",
)
@click.option(
    "--allow-http",
    is_flag=True,
    default=False,
    help="Allow http:// URLs (default: HTTPS only).",
)
@click.option(
    "--allow-system-paths",
    is_flag=True,
    default=False,
    help="Allow ingesting paths under /etc, /proc, /root, ~/.ssh, etc.",
)
@click.option(
    "--render/--no-render",
    "render",
    default=False,
    help=(
        "Render the URL in a headless browser before ingesting (for JS-heavy "
        "/ SPA pages). Requires the [ingest-browser] extra plus "
        "`playwright install chromium`. Ignored for local files."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Estimate token + page counts without calling any LLM provider.",
)
@click.option(
    "--json",
    "-J",
    "as_json",
    is_flag=True,
    default=False,
    help=(
        "Emit the full IngestResult as JSON (machine-readable). "
        "Default is a human-readable summary."
    ),
)
@click.option(
    "--verbose",
    "-v",
    count=True,
    help="Increase verbosity (repeatable: -v, -vv, -vvv).",
)
@click.option(
    "--progress",
    type=click.Choice(_PROGRESS_CHOICES, case_sensitive=False),
    default=None,
    help=(
        "Progress output format. Default: rich if -v given, none otherwise. "
        "Use json for AI agents / scripts."
    ),
)
def ingest_file(
    source,
    context_id,
    text_provider,
    vision_provider,
    no_vision,
    no_archive,
    tags,
    importance,
    max_bytes,
    timeout_connect,
    timeout_read,
    allow_http,
    allow_system_paths,
    render,
    dry_run,
    as_json,
    verbose,
    progress,
):
    """Ingest a URL or local file into Memory Cloud.

    Extracts structural sections from the source and creates one overview
    memory plus one memory per section, linked via declared_link edges. Heavy
    parsing dependencies are optional — install them with:

      pip install 'kagura-memory[ingest-pdf]'

    Text is extracted from documents (PDF/Office/HTML/EPUB), audio/video
    transcripts, and YouTube captions. Images embedded in a document are
    detected and counted but not yet OCR'd: a vision provider (Gemini 2.5
    Flash by default) is configured but the orchestrator does not call
    describe_image() yet. Pass --no-vision to skip vision-provider
    configuration entirely.

    \b
    Examples:
      kagura ingest https://example.com/report.pdf
      kagura ingest ./report.pdf --tags "Q1,report"
      kagura ingest report.pdf --no-vision
      kagura ingest report.pdf --dry-run
    """
    try:
        config = load_config()
        # api_key is only required when we're going to write memories or hit
        # the object store. --dry-run is purely local (fetch + extract +
        # token counter) and must work without authentication.
        # Only the config's own usable api_key counts, with that same file's
        # mcp_url (else the default): a blank key would let _resolve_auth fall
        # through to KAGURA_API_KEY or an OAuth profile while ingest still
        # names the file's URL. Without a file, load_config supplies
        # KAGURA_API_KEY with KAGURA_MCP_URL (else the default).
        cfg_key, cfg_url = _config_credential(config)
        if not dry_run and cfg_key is None:
            config_path = getattr(config, "path", None)
            if config_path is None:
                raise click.ClickException(
                    "No API key found. Set KAGURA_API_KEY or create .kagura.json"
                )
            raise click.ClickException(
                f"No API key found in {_config_label(config_path)}: kagura ingest sends that "
                "file's api_key to that file's mcp_url (else the default). Add the api_key "
                "there; KAGURA_API_KEY is used only where no .kagura.json is found."
            )
        ctx_id = context_id or config.get("context_id") or ""
        if not ctx_id and not dry_run:
            raise click.ClickException(
                "context_id required. Use --context-id or set in .kagura.json"
            )
        # Dry-run does not write to Memory Cloud, but still uses the providers'
        # local token counters; allow context_id to be empty in that case.
        ctx_id = ctx_id or "00000000-0000-0000-0000-000000000000"

        api_key = cfg_key or "kagura_dry-run-no-auth"
        mcp_url = cfg_url or _DEFAULT_MCP_URL
        # KaguraClient validates the URL is HTTPS (or localhost) — the
        # placeholder api_key above lets it construct cleanly when --dry-run
        # is used without a config file. No network calls will use it.
        client = KaguraClient(api_key=api_key, mcp_url=mcp_url)
        # Archive is disabled in dry-run (no network egress to LLM or file storage)
        # and when the caller passes --no-archive.
        archive = not (dry_run or no_archive)
        files_client = (
            FilesClient.from_mcp_url(api_key=api_key, mcp_url=mcp_url) if archive else None
        )

        # Deferred: keeps litellm/pymupdf/pillow off the import path of CLI
        # commands that don't ingest. Hoisting this to the top of the file
        # would re-introduce a startup penalty for every `kagura ...` call.
        from .ingest import FileIngestor

        async def _run() -> Any:
            async with client:
                try:
                    ingestor = FileIngestor(
                        client=client,
                        text_provider_name=text_provider,
                        vision_provider_name=None if no_vision else vision_provider,
                        files_client=files_client,
                    )
                    if dry_run:
                        return await ingestor.estimate_cost(
                            source,
                            max_bytes=max_bytes,
                            connect_timeout=timeout_connect,
                            read_timeout=timeout_read,
                            allow_http=allow_http,
                            allow_system_paths=allow_system_paths,
                            render=render,
                        )
                    return await ingestor.ingest(
                        source,
                        context_id=ctx_id,
                        tags=_parse_tags(tags),
                        importance=importance,
                        max_bytes=max_bytes,
                        connect_timeout=timeout_connect,
                        read_timeout=timeout_read,
                        allow_http=allow_http,
                        allow_system_paths=allow_system_paths,
                        render=render,
                        archive_original=archive,
                        logger=_resolve_progress_logger(verbose, progress),
                    )
                finally:
                    if files_client is not None:
                        await files_client.close()

        result = asyncio.run(_run())
        if as_json:
            click.echo(result.model_dump_json(indent=2))
        else:
            from rich.console import Console

            from .ingest._render import render_dry_run, render_result

            console = Console()
            if result.is_dry_run:
                render_dry_run(result, console)
            else:
                render_result(result, console)

        # Exit code contract:
        #   0 = overview created (partial section errors are still 0,
        #       matching the best-effort design — callers can inspect
        #       result.errors for finer-grained handling)
        #   0 = dry-run completed (no real success/failure)
        #   1 = overview NOT created (fatal)
        if dry_run or result.success:
            return
        sys.exit(1)

    except click.ClickException:
        raise
    except Exception as e:
        # ClickException's __str__ already prefixes "Error: " when printed,
        # so wrapping the message with another "Error: " would render as
        # "Error: Error: <msg>". Pass the raw exception message instead.
        raise click.ClickException(_cli_error_message(e)) from e


@main.command()
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option("--memory-id", "-m", required=True, help="Memory ID to get full details")
def reference(context_id, memory_id):
    """
    Get full details of a specific memory.

    \b
    Examples:
      kagura reference -m "abc-123-def"
      kagura reference -c dev -m "abc-123-def"
    """
    _run_client_command(
        lambda client, ctx: client.reference(context_id=ctx, memory_id=memory_id),
        context_id,
    )


@main.command(name="bootstrap")
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option(
    "--since",
    help="Start of the changes window: ISO 8601 (naive = UTC) or '<N>d' days back "
    "(default: the server's 7d)",
)
@click.option("--include", help="Comma-separated lanes: pinned,upcoming,changes (default: all)")
@click.option(
    "--format",
    "reply_format",
    type=click.Choice(get_args(BootstrapFormat)),
    help="index: one short row per memory (server v0.115.0+); full: the whole shape. "
    "Default: index below --max-chars 10000, else full",
)
@click.option(
    "--max-chars",
    type=click.IntRange(_BOOTSTRAP_MIN_CHARS, _MAX_CHARS_MAX),
    help="Response budget in characters, 2000-100000 (below 10000 needs server v0.115.0+; "
    "default 20000)",
)
@click.option(
    "--notices",
    metavar="off",
    callback=_notices_option,
    help="off: this call's reply carries no service notices (server v0.161.0+) and none of "
    "Sleep's questions (v0.213.0+), for a "
    "headless run (cron, CI) with a person's own credential, which would otherwise use up "
    "that person's notices: each is delivered once per person. Adds ?notices=off to the MCP "
    "URL of this call only, whatever the credential source; nothing is stored. 'off' is the "
    "only value; without it notices stay on.",
)
def bootstrap(context_id, since, include, reply_format, max_chars, notices):
    """
    Open a session on one context in one call (server v0.93.0+).

    Prints the context block, its tool guardrails, the pinned memories, the
    upcoming Time Memories and what changed since --since, each lane
    fail-soft (degraded: true when one failed). No search runs: use
    `kagura recall` for a topic. When the reply has questions (Sleep's
    questions about your own memories, experimental, server v0.213.0+), they
    are for the person to answer, in the web UI or an MCP client that lists
    the lane_questions tool.

    \b
    Examples:
      kagura bootstrap
      kagura bootstrap --since 7d --format index --max-chars 5000
      kagura bootstrap -c dev --include pinned,changes --since 2026-11-01
      kagura bootstrap --notices off   # headless: leave the person's notices unread
    """
    lanes: Any = _parse_tags(include)  # the client checks the lane names

    async def op(client: KaguraClient, ctx: str) -> dict[str, Any]:
        result = await client.bootstrap(
            ctx, since=since, include=lanes, max_chars=max_chars, format=reply_format
        )
        return _without_unsent(result, result.model_dump(mode="json", by_alias=True))

    _run_client_command(op, context_id, notices=notices)


@main.command(name="changes")
@click.argument("since")
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option(
    "--until",
    help="Window end, exclusive (ISO 8601, or '<N>d' days back: server v0.212.0+; default: now)",
)
@click.option(
    "--kinds",
    help="Comma-separated kinds: created,updated,superseded,forgotten,restored "
    "(restored: server v0.208.0+; with --session-id/--by-me: created,updated,forgotten,"
    "restored). Default: all",
)
@click.option("--cursor", help="next_cursor of the previous page")
@click.option("--limit", type=click.IntRange(1, 100), help="Changes per page (default 50)")
@click.option(
    "--session-id",
    help="Only that session's writes (a session_id a write returned; server v0.113.0+)",
)
@click.option(
    "--by-me",
    is_flag=True,
    default=False,
    help="Only your own writes, in any session (server v0.114.0+)",
)
@click.option(
    "--max-chars",
    type=click.IntRange(_MAX_CHARS_MIN, _MAX_CHARS_MAX),
    help="Response budget in characters, 10000-100000 (default 20000)",
)
def changes(since, context_id, until, kinds, cursor, limit, session_id, by_me, max_chars):
    """
    List what changed in a context since SINCE, oldest first (server v0.93.0+).

    SINCE is ISO 8601 (naive = UTC) or '<N>d', N days back (0d to 999d;
    server v0.212.0+). Events are created, updated,
    superseded (with superseded_by), forgotten and restored (`kagura restore`
    or a session rollback; server v0.208.0+); a forgotten memory's events
    carry no summary. Page on with --cursor while has_more is true.

    \b
    Examples:
      kagura changes 2026-11-01T00:00:00Z
      kagura changes 2026-11-01 --kinds created,forgotten --limit 20
      kagura changes 2026-11-04T09:00:00Z --by-me
      kagura changes 7d --until 1d
    """

    async def op(client: KaguraClient, ctx: str) -> dict[str, Any]:
        result = await client.changes_since(
            ctx,
            since,
            until=until,
            kinds=_parse_tags(kinds),
            cursor=cursor,
            limit=limit,
            session_id=session_id,
            by_me=True if by_me else None,
            max_chars=max_chars,
        )
        return result.model_dump(mode="json")

    _run_client_command(op, context_id)


@main.command(name="list")
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option(
    "--filters",
    help="Exact-match filters as a JSON object, e.g. "
    '\'{"type": "task", "details.status": "open"}\'',
)
@click.option(
    "--source-ref",
    callback=_source_ref_option,
    help="Only memories of this creation source: a memory's exact source_ref, or 'unknown' "
    "(server v0.225.0+). The same as source_ref in --filters; give it one way only.",
)
@click.option(
    "--order-by",
    type=click.Choice(get_args(ListOrderBy)),
    help="Sort key (default updated_at; observed_at needs server v0.127.0+, event_start v0.152.0+)",
)
@click.option("--direction", type=click.Choice(["asc", "desc"]), help="Default desc")
@click.option("--cursor", help="next_cursor of the previous page")
@click.option("--limit", type=click.IntRange(1, 100), help="Memories per page (default 50)")
@click.option("--details", "include_details", is_flag=True, help="Add each memory's details")
@click.option(
    "--max-chars",
    type=click.IntRange(_MAX_CHARS_MIN, _MAX_CHARS_MAX),
    help="Response budget in characters, 10000-100000 (default 20000)",
)
def list_command(
    context_id, filters, source_ref, order_by, direction, cursor, limit, include_details, max_chars
):
    """
    List every memory of a context that matches exact filters (server v0.93.0+).

    No ranking: a stable order and a total. Use `kagura recall` to search by
    meaning. Page on with --cursor while has_more is true.

    \b
    Examples:
      kagura list --filters '{"type": ["tech-debt"], "tags": ["status:open"]}'
      kagura list --filters '{"details.status": "open"}' --order-by created_at
      kagura list --order-by observed_at --direction asc --details
      kagura list --source-ref unknown --filters '{"type": "fact"}'   # server v0.225.0+
    """
    filter_dict = _parse_json_object(filters, "--filters", '\'{"type": "task"}\'')
    if source_ref is not None:
        if filter_dict and "source_ref" in filter_dict:
            raise click.UsageError("Give source_ref with --source-ref or in --filters, not both.")
        filter_dict = {**(filter_dict or {}), "source_ref": source_ref}

    async def op(client: KaguraClient, ctx: str) -> dict[str, Any]:
        result = await client.list_matching(
            ctx,
            filters=filter_dict,
            order_by=order_by,
            direction=direction,
            cursor=cursor,
            limit=limit,
            include_details=include_details,
            max_chars=max_chars,
        )
        return result.model_dump(mode="json")

    _run_client_command(op, context_id)


def _apply_details_patch(
    current: dict[str, Any], patch: dict[str, Any], observed_at: str | None
) -> dict[str, Any]:
    """What ``details_patch`` makes of ``current``: a shallow merge, ``None`` deleting a key.

    The server's rule (``MemoryService._merge_details_patch``, memory-cloud
    v0.140.0), for the read-then-write fallback on a server without it. A
    top-level ``observed_at`` lands in the merged details, as the server folds
    it into the patch, so a stored ``observed_at`` cannot contradict it.
    """
    merged = dict(current)
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    if observed_at is not None:
        merged["observed_at"] = observed_at
    return merged


# memory-cloud refuses an undeclared argument from 0.82.0 (#1742); an older
# server ignores it.
_REFUSES_UNKNOWN_ARGUMENTS_SINCE = (0, 82, 0)


def _details_patch_refused(err: KaguraError) -> bool:
    """Whether ``err`` is a server refusing ``details_patch``, and nothing else, as unknown.

    memory-cloud 0.82.0-0.139.x answers ``invalid_argument`` and lists the
    arguments it does not declare in ``unknown_arguments`` (#1742); read from
    the code and that list, never the message. Without the list, or with
    another argument in it (which the fallback would send again), the error
    stands, so a write is never retried on a guess.
    """
    if getattr(err, "code", None) != "invalid_argument":
        return False
    listed = _unknown_arguments(err)
    return listed is not None and set(listed) == {"details_patch"}


@main.command(name="update-memory")
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option("--memory-id", "-m", help="Memory UUID to update in-place")
@click.option("--external-id", help="External ID for upsert lookup")
@click.option("--summary", "-s", help="Updated summary")
@click.option("--content", help="Updated content")
@click.option("--type", "-t", "memory_type", help="Updated memory type")
@click.option("--importance", "-i", type=float, help="Updated importance 0.0-1.0")
@click.option("--tags", help="Comma-separated tags (replaces the whole list)")
@click.option(
    "--add-tag",
    "add_tags",
    multiple=True,
    help="Tag to add to the stored list, keeping the others (repeatable; not with --tags; "
    "server v0.140.0+)",
)
@click.option(
    "--remove-tag",
    "remove_tags",
    multiple=True,
    help="Tag to remove from the stored list; one that is not there is ignored "
    "(repeatable; not with --tags; server v0.140.0+)",
)
@click.option(
    "--dismiss-supersede-candidate",
    is_flag=True,
    default=False,
    help="Reject this memory's supersede_candidate suggestion (needs --memory-id; "
    "server v0.65.0+, older servers drop it silently)",
)
@click.option(
    "--accept-supersede-candidate",
    is_flag=True,
    default=False,
    help="Accept this memory's supersede_candidate: the candidate is shadowed by a "
    "supersedes edge. Needs --memory-id and no field edits in the same call "
    "(server v0.126.0+)",
)
@click.option(
    "--expected-version",
    type=click.IntRange(min=1),
    help="Apply the update only while the memory is at this version (the 'version' "
    "that reference prints); else nothing is written and the current version is "
    "printed (server v0.113.0+)",
)
@click.option(
    "--observed-at",
    help="When the fact held: YYYY-MM-DD or an ISO 8601 datetime (naive = UTC). "
    "Alone it changes only details.observed_at (server v0.127.0+)",
)
@click.option(
    "--details",
    help="Structured details as an inline JSON object. Coordinates live under "
    "the 'location' key and must be JSON numbers, not strings: "
    '\'{"location": {"lat": 35.68, "lon": 139.76}}\'. Without --merge-details '
    "this REPLACES the memory's details wholesale ('{}' clears them).",
)
@click.option(
    "--location",
    help="Shorthand for details.location: 'lat,lon' or 'lat,lon,label'. Without "
    "--merge-details this replaces the memory's details with just the location. "
    "The location object is always replaced whole, label included: re-send "
    "'lat,lon,label' to keep one.",
)
@click.option(
    "--merge-details",
    is_flag=True,
    default=False,
    help="Merge --details/--location into the memory's current details, top-level "
    "keys only, so unmentioned keys are kept; a null value deletes a key. One call "
    "(details_patch, server v0.140.0+). Needs --memory-id and one of "
    "--details/--location.",
)
@click.option(
    "--details-patch",
    help="JSON object merged into the stored details, top-level keys only; a null "
    'value deletes the key: \'{"status": "done", "assignee": null}\'. Needs '
    "--memory-id; not with --details/--location/--merge-details (server v0.140.0+)",
)
def update_memory(
    context_id: str | None,
    memory_id: str | None,
    external_id: str | None,
    summary: str | None,
    content: str | None,
    memory_type: str | None,
    importance: float | None,
    tags: str | None,
    add_tags: tuple[str, ...],
    remove_tags: tuple[str, ...],
    dismiss_supersede_candidate: bool,
    accept_supersede_candidate: bool,
    expected_version: int | None,
    observed_at: str | None,
    details: str | None,
    location: str | None,
    merge_details: bool,
    details_patch: str | None,
) -> None:
    """
    Update an existing memory or upsert by external ID.

    Use --memory-id for in-place update, or --external-id for upsert.

    --details REPLACES the memory's details wholesale — the server does not
    deep-merge — so a bare --location without --merge-details drops every
    other details key (including the resource_id an --external-id upsert
    stores there: without it the next upsert of that id creates a new memory
    instead of replacing this one), and '{}' clears them. --merge-details
    sends --details/--location as a details_patch: the server merges their
    top-level keys over the current details in one call, keeps the keys they
    do not mention, and deletes a key given as null ('"location": null'
    too). --details-patch sends a patch you write yourself. On a server
    before memory-cloud 0.140.0 either falls back to reading the memory
    first with reference() and writing the merged object: two calls, not one
    atomic update (--expected-version still guards the write on 0.113.0+),
    and the read counts in the memory's access stats. A server before 0.82.0
    ignores the patch instead of refusing it; the command confirms that
    version first, writes the merged details in a second call, and exits 1
    naming any other new flag that server ignored (--add-tag, --remove-tag,
    --expected-version, --observed-at). Coordinates must be JSON numbers, not
    strings: the server rejects string-typed lat/lon with a 422 by design.

    --add-tag/--remove-tag edit the stored tags without resending them, and
    --expected-version makes the update fail, writing nothing, when another
    edit landed since you read the memory.

    With --memory-id the memory is edited in the context it is in, and the
    reply's context_* fields name that context (server v0.211.0+), which
    can differ from --context-id.

    \b
    Examples:
      kagura update-memory -m MEM_UUID -s "updated summary"
      kagura update-memory --external-id ext-key -s "summary" --content "..." -t note
      kagura update-memory -m MEM_UUID --dismiss-supersede-candidate
      kagura update-memory -m MEM_UUID --accept-supersede-candidate
      kagura update-memory -m MEM_UUID --add-tag status:done --remove-tag status:open \\
        --details-patch '{"status": "done"}' --expected-version 3
      kagura update-memory -m MEM_UUID \\
        --details '{"location": {"lat": 35.68, "lon": 139.76}, "client": "acme"}'
      kagura update-memory -m MEM_UUID --merge-details \\
        --location "35.68,139.76,Tokyo HQ"
    """
    if not memory_id and not external_id:
        raise click.ClickException("Either --memory-id or --external-id is required")
    if memory_id and external_id:
        raise click.ClickException("Provide only one of --memory-id or --external-id")
    add_tag_list = [tag.strip() for tag in add_tags if tag.strip()] or None
    remove_tag_list = [tag.strip() for tag in remove_tags if tag.strip()] or None
    patch = _parse_json_object(details_patch, "--details-patch")
    if external_id:
        in_place_only = [
            flag
            for flag, given in (
                ("--dismiss-supersede-candidate", dismiss_supersede_candidate),
                ("--accept-supersede-candidate", accept_supersede_candidate),
                ("--merge-details", merge_details),
                ("--details-patch", patch is not None),
                ("--add-tag", add_tag_list is not None),
                ("--remove-tag", remove_tag_list is not None),
                ("--expected-version", expected_version is not None),
            )
            if given
        ]
        if in_place_only:
            verb = "requires" if len(in_place_only) == 1 else "require"
            raise click.ClickException(
                f"{', '.join(in_place_only)} {verb} --memory-id (not --external-id)"
            )

    tag_list = _parse_tags(tags)
    if tag_list is not None and (add_tag_list or remove_tag_list):
        raise click.ClickException(
            "--tags replaces the whole list; --add-tag/--remove-tag edit it. Use one or the other."
        )
    details_payload = _build_details(details, location)
    if patch is not None and (details_payload is not None or merge_details):
        raise click.ClickException(
            "--details-patch cannot be combined with --details/--location/--merge-details"
        )
    flag = "--details-patch"
    if merge_details:
        if details_payload is None:
            raise click.ClickException("--merge-details needs --details or --location")
        patch, details_payload, flag = details_payload, None, "--merge-details"

    edit: dict[str, Any] = {
        "memory_id": memory_id,
        "external_id": external_id,
        "summary": summary,
        "content": content,
        "type": memory_type,
        "importance": importance,
        "tags": tag_list,
        "add_tags": add_tag_list,
        "remove_tags": remove_tag_list,
        "dismiss_supersede_candidate": dismiss_supersede_candidate,
        "accept_supersede_candidate": accept_supersede_candidate,
        "expected_version": expected_version,
        "observed_at": _blank_to_none(observed_at),
    }

    async def op(client: KaguraClient, ctx: str) -> dict[str, Any]:
        if patch is None:
            return await client.update_memory(context_id=ctx, details=details_payload, **edit)
        # A patch without --memory-id was refused above.
        assert memory_id is not None
        target: str = memory_id
        one_call_patch: dict[str, Any] = patch

        async def _merge_via_reference(note: str, **write: Any) -> dict[str, Any]:
            """Read the details, merge the patch as the server would, write the whole object."""
            click.echo(
                "note: --details-patch/--merge-details in one call needs memory-cloud "
                f"0.140.0+; this server {note}",
                err=True,
            )
            current = await _current_details_for_merge(client, ctx, target, flag)
            merged = _apply_details_patch(current, one_call_patch, edit["observed_at"])
            return await client.update_memory(context_id=ctx, details=merged, **write)

        try:
            result = await client.update_memory(
                context_id=ctx, details_patch=one_call_patch, **edit
            )
        except KaguraError as e:
            if not _details_patch_refused(e):
                raise
            # 0.82.0-0.139.x refused the call: nothing was written.
            return await _merge_via_reference(
                "refused it, merging via reference() instead.", **edit
            )
        if "version" in result:
            return result
        # Only a server before 0.82.0 (which ignores an argument it does not
        # declare) succeeds without a version (0.113.0+): the other edits were
        # applied and the details were not. Confirm the version before
        # writing again: a reply without one from any other server is not
        # understood, and merging onto it could undo what it did.
        try:
            info = await client.get_server_info()
        except KaguraError as e:
            older, probe = None, f"its version could not be read ({_exc_message(e)})"
        else:
            older = meets_minimum(info.version, _REFUSES_UNKNOWN_ARGUMENTS_SINCE)
            older, probe = older is False, f"reports version {info.version}"
        if not older:
            raise click.ClickException(
                f"the server answered update_memory without 'version' and {probe}, "
                f"so whether it applied {flag} cannot be confirmed. Nothing more was "
                "written, but the call's other changes may have been: read the "
                "memory with `kagura reference` before trying again."
            )
        merged_reply = await _merge_via_reference(
            "ignored it (before 0.82.0), merging via reference() in a second call.",
            memory_id=target,
        )
        # The same server ignored the other arguments it does not know too.
        dropped = [
            name
            for name, given in (
                ("--add-tag", edit["add_tags"] is not None),
                ("--remove-tag", edit["remove_tags"] is not None),
                ("--expected-version", edit["expected_version"] is not None),
                ("--accept-supersede-candidate", edit["accept_supersede_candidate"]),
                ("--observed-at", edit["observed_at"] is not None),
            )
            if given
        ]
        if dropped:
            click.echo(json.dumps(merged_reply, indent=2, ensure_ascii=False))
            observed = (
                " (--observed-at went into details.observed_at only, which this "
                "server does not read)"
                if edit["observed_at"] is not None
                else ""
            )
            raise click.ClickException(
                f"the server (before memory-cloud 0.82.0) ignored {', '.join(dropped)}"
                f"{observed}. Both writes happened (the first call applied the other "
                "changes, the second the merged details); those flags need a newer "
                "server, so check the memory with `kagura reference` before editing it "
                "again."
            )
        return merged_reply

    _run_client_command(op, context_id)


@main.command()
@click.option("--context-id", "-c", help="Context ID (or set in .kagura.json)")
@click.option("--memory-id", "-m", help="Memory ID to delete (specific deletion)")
@click.option("--query", "-q", help="Query to find memories to delete (bulk deletion)")
@click.option("-k", type=int, help="Max memories to delete in query mode (default 10)")
@click.option(
    "--ids",
    "memory_ids",
    help="Comma-separated memory IDs to delete in one call, 1-50 (server v0.117.0+); "
    "prints one result row per id",
)
def forget(context_id, memory_id, query, k, memory_ids):
    """
    Delete memories (soft delete).

    Deleted memories stay recoverable until the deployment's cleanup window
    passes (CLEANUP_DELETED_MEMORIES_RETENTION_DAYS, 30 days by default):
    `kagura restore MEMORY_ID` brings one back (server v0.208.0+).

    Use --memory-id for specific deletion, --ids for several specific
    memories in one call, or --query for bulk deletion. The server refuses
    --query while recall is degraded (keyword-only). --ids reports each id
    as deleted, skipped (not found or not yours) or error; resend the ids
    whose error is not_attempted.

    --context-id does not filter --memory-id / --ids: the memory is deleted
    in whichever context it is, and the reply names that context. When it
    is not the call's context, the reply adds context_mismatch naming the
    call's (server v0.211.0+; with --ids, on such deleted rows only).

    \b
    Examples:
      kagura forget -m "abc-123-def"
      kagura forget --ids "abc-123-def,fed-321-cba"
      kagura forget -q "outdated test data" -k 5
      kagura forget -c dev -m "memory-uuid"
    """
    if memory_ids is not None:
        ids = _parse_tags(memory_ids)
        if not ids:
            raise click.ClickException("--ids needs at least one memory ID")
        if memory_id or query:
            raise click.ClickException("Use only one of --memory-id, --ids or --query")
        if k is not None:
            raise click.ClickException("-k applies to --query only, not to --ids")

        async def forget_ids(client: KaguraClient, ctx: str) -> dict[str, Any]:
            try:
                result = await client.forget(context_id=ctx, memory_ids=ids)
            except KaguraError as e:
                # batch_failed: every id failed, and the rows say which to resend.
                _echo_forget_rows(e.details.get("results"))
                raise
            return result.model_dump(mode="json")

        _run_client_command(forget_ids, context_id, footer=_forget_mismatch_note)
        return
    if not memory_id and not query:
        raise click.ClickException("Either --memory-id or --query is required (or --ids)")

    _run_client_command(
        lambda client, ctx: client.forget(
            context_id=ctx, memory_id=memory_id, query=query, k=10 if k is None else k
        ),
        context_id,
        footer=_forget_mismatch_note,
    )


def _shown_context(value: Any) -> str | None:
    """A context id for a note on stderr: only one that reads as a UUID."""
    if not isinstance(value, str):
        return None
    try:
        return str(uuid.UUID(value))
    except ValueError:
        return None


def _forget_mismatch_note(result: dict[str, Any]) -> str | None:
    """The stderr line for a by-id ``forget`` that deleted a memory from
    another context than the call's (server v0.211.0+, ``context_mismatch``),
    or None. The TypeScript CLI prints the same line. A by-id forget is not
    limited to the call's context, which --context-id or .kagura.json filled
    in; the JSON on stdout carries the details.
    """
    limit = "a forget by id is not limited to that context"
    rows = result.get("results")
    if not isinstance(rows, list):
        mismatch = result.get("context_mismatch")
        if not isinstance(mismatch, dict):
            return None
        source = _shown_context(result.get("context_id"))
        call = _shown_context(mismatch.get("call_context_id"))
        where = "another context" if source is None else f"context {source}"
        named = "" if call is None else f" ({call})"
        return (
            f"Note: the memory was deleted from {where}, "
            f"not from the context this call named{named}: {limit}."
        )
    mismatched = [
        row
        for row in rows
        if isinstance(row, dict)
        and row.get("status") == "deleted"
        and isinstance(row.get("context_mismatch"), dict)
    ]
    if not mismatched:
        return None
    call = _shown_context(mismatched[0]["context_mismatch"].get("call_context_id"))
    named = "" if call is None else f" ({call})"
    one = len(mismatched) == 1
    count = "1 deleted memory was" if one else f"{len(mismatched)} deleted memories were"
    rows_word = "its row" if one else "their rows"
    return (
        f"Note: {count} in another context than the one this call named{named}: "
        f"{limit}; context_mismatch is on {rows_word}."
    )


@main.command()
@click.argument("memory_id")
@click.option(
    "--context-id",
    "-c",
    help="Restore only if the memory is in this context (a filter; no default context is "
    "applied, so without it the memory is restored where it lives)",
)
def restore(memory_id, context_id):
    """
    Bring back one memory that `kagura forget` deleted (server v0.208.0+).

    This works until the deployment's cleanup purge removes the deleted
    memory (30 days by default); a restored memory is not purged. The
    memory counts against the plan's memory limit again and is searchable
    once re-embedded; its graph edges do not come back. Prints the reply:
    "restored": false means it was not deleted and nothing changed. A memory
    removed another way (Sleep, a session rollback, a cleanup, a connector)
    is refused with a reason (not_restorable).

    No default context is applied: forget deletes by id in whichever context
    the memory is, so the memory is restored there, and the reply names that
    context. --context-id only narrows the lookup.

    \b
    Examples:
      kagura restore <memory-uuid>
      kagura restore <memory-uuid> -c <context-uuid>
    """

    async def op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        result = await client.restore_memory(memory_id, context_id=context_id)
        return result.model_dump(mode="json")

    _run_client_command(op, None, needs_context=False)


def _echo_forget_rows(rows: Any) -> None:
    """Print one ``<memory_id> <status> [<error>]`` line per row on stderr.

    For a ``forget --ids`` that raised with the per-id rows in its details
    (``batch_failed``), so the ids whose error is ``not_attempted`` can be
    resent. Anything that is not a list of rows prints nothing.
    """
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        line = f"{row.get('memory_id')} {row.get('status')}"
        if row.get("error"):
            line += f" {row['error']}"
        click.echo(line, err=True)


@main.group()
def context():
    """Manage contexts (list, create, update)."""
    pass


def _page_footer(result: dict[str, Any], rerun: str) -> str | None:
    """The stderr line after a cut ``list_contexts`` page (memory-cloud 0.82.0+, #1743).

    ``rerun`` is what to run for the next page, up to its ``--cursor`` flag.
    ``None`` on the last page, and from a server before 0.82.0, which sends
    no ``has_more``. The line is a command to paste into a shell, so the
    cursor is shown only in the form the server takes back as ``cursor``
    (ASCII digits): nothing a shell expands inside double quotes (``$``, a
    backtick) and no control character reaches the terminal. Any other
    ``next_cursor`` is left to the JSON on stdout.
    """
    cursor = result.get("next_cursor")
    if result.get("has_more") is not True or not isinstance(cursor, str) or not cursor:
        return None
    if not (cursor.isascii() and cursor.isdigit()):
        return (
            f"has_more: true. For the next page, run {rerun} --cursor set to next_cursor "
            "from the JSON."
        )
    return (
        f'has_more: true; next_cursor: "{cursor}". For the next page, run {rerun} '
        f'--cursor "{cursor}".'
    )


def _next_page_footer(result: dict[str, Any]) -> str | None:
    """The ``kagura context list`` footer: the same command, with the next cursor."""
    return _page_footer(result, "the command again with the same options and")


def _workspace_id_option(
    _ctx: click.Context, _param: click.Parameter, value: str | None
) -> str | None:
    """``--workspace-id``: a workspace UUID, canonicalized.

    memory-cloud reads a blank ``workspace_id`` as unset (it would list the
    connection's workspace) and refuses any other non-UUID, so both are
    refused here instead.
    """
    if value is None:
        return None
    try:
        return normalize_uuid(value.strip(), label="--workspace-id")
    except ValueError:
        raise click.BadParameter(f"{value!r} is not a valid workspace UUID.") from None


def _contexts_footer(result: dict[str, Any]) -> str | None:
    """The ``kagura contexts`` footer: the shortcut takes no cursor, ``context list`` does."""
    return _page_footer(result, "kagura context list")


@context.command(name="list")
@click.option(
    "--name-contains",
    help="Only contexts whose name or display name contains this text "
    "(case-insensitive, max 100 chars)",
)
@click.option("--summary", is_flag=True, default=False, help="Add summaries (300-char preview)")
@click.option(
    "--details", is_flag=True, default=False, help="Add full summaries and embedding_model"
)
@click.option("--stats", is_flag=True, default=False, help="Add memory_count per context")
@click.option(
    "--limit",
    type=click.IntRange(1, _LIST_CONTEXTS_MAX_LIMIT),
    default=None,
    help=(
        "Contexts per page, 1-200 (server default 100; with --details and no "
        "--name-contains at most 20, the default there; memory-cloud 0.82.0+)."
    ),
)
@click.option(
    "--cursor",
    default=None,
    help=(
        "next_cursor of the previous page, with the same other options; a blank one "
        "is ignored (memory-cloud 0.82.0+)."
    ),
)
@click.option(
    "--workspace-id",
    default=None,
    callback=_workspace_id_option,
    help=(
        "List another workspace you are a member of (an id from 'kagura workspace list'); "
        "default: the connection's (memory-cloud 0.177.0+)."
    ),
)
def context_list(
    name_contains: str | None,
    summary: bool,
    details: bool,
    stats: bool,
    limit: int | None,
    cursor: str | None,
    workspace_id: str | None,
) -> None:
    """
    List available contexts.

    Rows are slim by default (id, name, is_private, is_locked, last_used_at);
    memory-cloud v0.73.0+ is needed for --name-contains/--summary/--details.

    From memory-cloud 0.82.0 the list comes a page at a time (100 contexts by
    default, and a page also stops at 20,000 characters). When a page was cut,
    has_more and next_cursor follow the JSON on stderr: pass next_cursor as
    --cursor, with the same other options, for the next page. Older servers
    return every context and ignore --limit and --cursor.

    \b
    Examples:
      kagura context list
      kagura context list --name-contains auth --summary
      kagura context list --stats
      kagura context list --limit 50 --cursor 50
      kagura context list --workspace-id WS_UUID
    """
    if cursor is not None and not cursor.strip():
        # Blank is unset, as for --name-contains: a script feeding back the
        # last page's next_cursor (jq -r '.next_cursor // empty') passes "".
        cursor = None
    if _details_page_over_cap(details, name_contains, limit):
        raise click.UsageError(
            "--details returns full summaries: pass --name-contains or "
            f"--limit {_LIST_CONTEXTS_DETAILS_MAX_LIMIT} or less (got {limit})."
        )
    _run_client_command(
        lambda client, _: client.list_contexts(
            name_contains=name_contains,
            include_summary=summary,
            include_details=details,
            include_stats=stats,
            cursor=cursor,
            limit=limit,
            workspace_id=workspace_id,
        ),
        context_id=None,
        needs_context=False,
        footer=_next_page_footer,
    )


@context.command(name="create")
@click.option("--name", "-n", required=True, help="Context name (lowercase, hyphens, underscores)")
@click.option("--display-name", help="Human-readable display name")
@click.option("--description", "-d", help="Context description")
@click.option("--summary", "-s", help="LLM-oriented summary (200-500 chars)")
@click.option("--usage-guide", help="LLM-oriented usage guidelines")
@click.option("--public", is_flag=True, default=False, help="Accessible to workspace members")
def context_create(name, display_name, description, summary, usage_guide, public):
    """
    Create a new context.

    \b
    Examples:
      kagura context create -n my-project
      kagura context create -n dev -d "Development notes" -s "Project dev context"
    """
    _run_client_command(
        lambda client, _: client.create_context(
            name=name,
            display_name=display_name,
            description=description,
            summary=summary,
            usage_guide=usage_guide,
            is_private=not public,
        ),
        context_id=None,
        needs_context=False,
    )


@context.command(name="delete")
@click.argument("context_id")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt")
def context_delete(context_id, yes):
    """
    Soft-delete a context and all its memories.

    \b
    Examples:
      kagura context delete CTX_UUID
      kagura context delete CTX_UUID -y
    """
    if not yes:
        click.confirm(f"Delete context {context_id}? This is a soft-delete.", abort=True)

    _run_client_command(
        lambda client, _: client.delete_context(context_id=context_id),
        context_id=None,
        needs_context=False,
    )


@context.command(name="update")
@click.argument("context_id")
@click.option("--display-name", help="Updated display name")
@click.option("--description", "-d", help="Updated description")
@click.option("--summary", "-s", help="Updated LLM-oriented summary")
@click.option("--usage-guide", help="Updated LLM-oriented usage guidelines")
@click.option("--lock/--unlock", default=None, help="Lock or unlock the context")
def context_update(context_id, display_name, description, summary, usage_guide, lock):
    """
    Update a context's settings.

    \b
    Examples:
      kagura context update CTX_UUID -s "Updated summary"
      kagura context update CTX_UUID --lock
      kagura context update CTX_UUID --unlock
    """
    if all(v is None for v in (display_name, description, summary, usage_guide, lock)):
        raise click.ClickException("At least one update option is required")

    _run_client_command(
        lambda client, _: client.update_context(
            context_id=context_id,
            display_name=display_name,
            description=description,
            summary=summary,
            usage_guide=usage_guide,
            is_locked=lock,
        ),
        context_id=None,
        needs_context=False,
    )


@context.command(name="search-config")
@click.argument("context_id")
@click.option("--semantic", type=_FloatRange(0.0, 1.0), help="Semantic weight (0.0-1.0)")
@click.option("--bm25", type=_FloatRange(0.0, 1.0), help="BM25 weight (0.0-1.0)")
@click.option("--fetch-factor", type=click.IntRange(1, 10), help="Fetch multiplier (1-10)")
@click.option("--rerank/--no-rerank", default=None, help="Enable/disable reranking")
@click.option(
    "--reranker",
    type=click.Choice(["voyage", "cohere", "self_hosted"]),
    help="Reranker provider (self_hosted: the deployment's keyless local reranker)",
)
@click.option("--reranker-model", help="Reranker model name")
@click.option(
    "--content-chunks/--no-content-chunks",
    default=None,
    help="Embed long content as chunk vectors; sends memory content, not only summaries, "
    "to the embedding and rerank providers. Context owner or workspace owner/admin only "
    "(server v0.110.0+)",
)
@click.option(
    "--fusion",
    type=click.Choice(["auto", "rrf", "weighted"]),
    help="How hybrid recall fuses its two legs: auto (default), rrf (conversation and "
    "work history) or weighted (documents; raise --semantic) (server v0.178.0+)",
)
@click.option(
    "--user-facts-lane/--no-user-facts-lane",
    default=None,
    help="Have recall also return a few memories about the user under user_facts, "
    "apart from the results: fact memories, and where the deployment runs the user-fact "
    "mark, memories of any type judged to be about the user (server v0.184.0+; while the "
    "deployment runs the mark, context owner or workspace owner/admin only, whatever the "
    "plan, v0.189.0+)",
)
@click.option(
    "--user-fact-mark",
    type=click.Choice(get_args(UserFactMark)),
    help="off: no memory of this context is sent to the judge model for the user-fact mark, "
    "and the user facts lane returns fact memories only; auto (default): the mark runs "
    "while the lane is on. Context owner or workspace owner/admin only (server v0.193.0+)",
)
def context_search_config(
    context_id: str,
    semantic: float | None,
    bm25: float | None,
    fetch_factor: int | None,
    rerank: bool | None,
    reranker: str | None,
    reranker_model: str | None,
    content_chunks: bool | None,
    fusion: str | None,
    user_facts_lane: bool | None,
    user_fact_mark: UserFactMark | None,
) -> None:
    """
    Update search configuration for a context.

    Weights must sum to 1.0. The weights and reranker settings need context
    editor access; --content-chunks needs the context owner or a workspace
    owner/admin, and where the deployment gates it by plan, the plan's
    feature and a free slot. --user-facts-lane needs context editor
    access, or the context owner or a workspace owner/admin while the
    deployment runs the server-side user-fact mark (memory-cloud 0.189.0+).
    --user-fact-mark needs the context owner or a workspace owner/admin
    (memory-cloud 0.193.0+); the printed config's user_fact_mark is the
    value the server stored.

    \b
    Examples:
      kagura context search-config CTX_UUID --semantic 0.5 --bm25 0.5
      kagura context search-config CTX_UUID --rerank --reranker voyage
      kagura context search-config CTX_UUID --rerank --reranker self_hosted
      kagura context search-config CTX_UUID --content-chunks
      kagura context search-config CTX_UUID --fusion rrf
      kagura context search-config CTX_UUID --user-facts-lane
      kagura context search-config CTX_UUID --user-facts-lane --user-fact-mark off
    """
    options = (
        semantic,
        bm25,
        fetch_factor,
        rerank,
        reranker,
        reranker_model,
        content_chunks,
        fusion,
        user_facts_lane,
        user_fact_mark,
    )
    if all(v is None for v in options):
        raise click.ClickException("At least one option is required")

    if semantic is not None and bm25 is not None and abs(semantic + bm25 - 1.0) > 0.01:
        raise click.ClickException(
            f"Weights must sum to 1.0 (got {semantic} + {bm25} = {semantic + bm25})"
        )

    async def op(client: KaguraClient, _: str) -> dict[str, Any]:
        return await client.update_search_config(
            context_id=context_id,
            semantic_weight=semantic,
            bm25_weight=bm25,
            fetch_factor=fetch_factor,
            use_rerank=rerank,
            reranker_provider=reranker,
            reranker_model=reranker_model,
            content_chunks_enabled=content_chunks,
            fusion=fusion,
            user_facts_lane=user_facts_lane,
            user_fact_mark=user_fact_mark,
        )

    _run_client_command(op, context_id=None, needs_context=False)


# Keep backward compat: kagura contexts → kagura context list
@main.command()
def contexts() -> None:
    """List available contexts (short form of 'context list', without its options).

    Prints one page: from memory-cloud 0.82.0 that is the 100 most recently
    used contexts. When more follow, a line on stderr names the
    'kagura context list --cursor' call for the next page.

    For --name-contains/--summary/--details/--stats/--limit/--cursor use
    'kagura context list'.
    """
    _run_client_command(
        lambda client, _: client.list_contexts(),
        context_id=None,
        needs_context=False,
        footer=_contexts_footer,
    )


# =============================================================================
# Edge Commands
# =============================================================================


@main.group()
def edge():
    """Manage neural memory edges (list, create, update, delete)."""
    pass


@edge.command(name="list")
@click.argument("context_id")
@click.argument("memory_id")
@click.option("--min-weight", type=float, default=0.0, help="Minimum edge weight (0.0-3.0)")
@click.option(
    "--type",
    "edge_types",
    help="Comma-separated edge types to filter (e.g. 'related_to,depends_on')",
)
@click.option(
    "--limit", type=int, help="Max edges per direction (effective max: 2x limit, dedup'd)"
)
def edge_list(context_id, memory_id, min_weight, edge_types, limit):
    """
    List edges connected to a memory.

    \b
    Examples:
      kagura edge list CTX_UUID MEM_UUID
      kagura edge list CTX_UUID MEM_UUID --min-weight 0.5 --type related_to
    """

    async def op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        edges = await client.list_edges(
            context_id=context_id,
            memory_id=memory_id,
            min_weight=min_weight,
            edge_types=_parse_tags(edge_types),
            limit=limit,
        )
        return {"edges": [e.model_dump(mode="json") for e in edges], "count": len(edges)}

    _run_client_command(op, context_id=None, needs_context=False)


@edge.command(name="create")
@click.argument("context_id")
@click.argument("source_id")
@click.argument("target_id")
@click.option("--type", "edge_type", default="related_to", help="Edge type (default: related_to)")
@click.option("--weight", type=float, default=0.5, help="Edge weight 0.0-3.0 (default: 0.5)")
@click.option(
    "--confidence", type=float, default=1.0, help="Edge confidence 0.0-1.0 (default: 1.0)"
)
def edge_create(context_id, source_id, target_id, edge_type, weight, confidence):
    """
    Create or upsert an edge from SOURCE_ID to TARGET_ID.

    If an edge already exists for the same pair, the server applies max-weight
    UPSERT semantics (existing weight is replaced only when the new weight is
    higher). Self-loops are rejected.

    \b
    Examples:
      kagura edge create CTX_UUID SRC_UUID TGT_UUID
      kagura edge create CTX_UUID SRC_UUID TGT_UUID --type depends_on --weight 0.8
    """

    async def op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        result = await client.create_edge(
            context_id=context_id,
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            weight=weight,
            confidence=confidence,
        )
        return result.model_dump(mode="json")

    _run_client_command(op, context_id=None, needs_context=False)


@edge.command(name="update")
@click.argument("context_id")
@click.argument("source_id")
@click.argument("target_id")
@click.option("--weight", type=float, help="New edge weight 0.0-3.0")
@click.option("--type", "edge_type", help="New edge type")
def edge_update(context_id, source_id, target_id, weight, edge_type):
    """
    Update an existing edge's weight and/or type.

    At least one of --weight or --type must be provided.

    \b
    Examples:
      kagura edge update CTX_UUID SRC_UUID TGT_UUID --weight 0.9
      kagura edge update CTX_UUID SRC_UUID TGT_UUID --type related_to --weight 0.7
    """
    if weight is None and edge_type is None:
        raise click.ClickException("At least one of --weight or --type must be provided")

    async def op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        result = await client.update_edge(
            context_id=context_id,
            source_id=source_id,
            target_id=target_id,
            weight=weight,
            edge_type=edge_type,
        )
        return result.model_dump(mode="json")

    _run_client_command(op, context_id=None, needs_context=False)


@edge.command(name="delete")
@click.argument("context_id")
@click.argument("source_id")
@click.argument("target_id")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt")
def edge_delete(context_id, source_id, target_id, yes):
    """
    Delete the edge between SOURCE_ID and TARGET_ID.

    \b
    Examples:
      kagura edge delete CTX_UUID SRC_UUID TGT_UUID
      kagura edge delete CTX_UUID SRC_UUID TGT_UUID -y
    """
    if not yes:
        click.confirm(f"Delete edge {source_id} -> {target_id}?", abort=True)

    async def op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        deleted = await client.delete_edge(
            context_id=context_id,
            source_id=source_id,
            target_id=target_id,
        )
        return {"deleted": deleted}

    _run_client_command(op, context_id=None, needs_context=False)


# =============================================================================
# Sleep Maintenance Commands (issue #85)
# =============================================================================


@main.group()
def sleep():
    """Inspect and roll back Sleep Maintenance runs."""
    pass


@sleep.command(name="history")
@click.argument("context_id")
@click.option(
    "--limit",
    default=10,
    type=click.IntRange(1, 50),
    help="Max runs to return (1-50, default: 10).",
)
@click.option(
    "--source",
    type=click.Choice(["sleep", "analysis", "all"]),
    default=None,
    help=(
        "Sleep runs (the server's default), Memory Analysis spend rows, or all "
        "(memory-cloud 0.138.0+)."
    ),
)
def sleep_history(context_id, limit, source):
    """List recent Sleep Maintenance runs for a context."""

    async def _op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        reports = await client.get_sleep_history(context_id=context_id, limit=limit, source=source)
        return {"reports": [r.model_dump(mode="json") for r in reports]}

    _run_client_command(_op, context_id=None, needs_context=False)


@sleep.command(name="report")
@click.argument("context_id")
@click.argument("report_id")
@click.option(
    "--actions-cursor",
    default=None,
    help="actions_next_cursor of the previous page (memory-cloud 0.82.0+).",
)
@click.option(
    "--actions-limit",
    type=click.IntRange(1, 200),
    default=None,
    help="Actions per page (1-200; the server's default is 50; memory-cloud 0.82.0+).",
)
def sleep_report(context_id, report_id, actions_cursor, actions_limit):
    """Get a detailed Sleep Maintenance report including audit log.

    CONTEXT_ID is kept for backwards compatibility and not sent: the server
    finds the run by REPORT_ID (memory-cloud 0.126.0+ checks read access on
    the run's own context). From memory-cloud 0.82.0 the audit log comes a
    page at a time: while actions_has_more is true, pass actions_next_cursor
    as --actions-cursor. withheld (memory-cloud 0.213.0+) says that lane
    actions were left out because the credential is not the person's own.
    """

    async def _op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        detail = await client.get_sleep_report(
            context_id=context_id,
            report_id=report_id,
            actions_cursor=actions_cursor,
            actions_limit=actions_limit,
        )
        return _without_unsent(detail, detail.model_dump(mode="json"))

    _run_client_command(_op, context_id=None, needs_context=False)


def _experimental_undo_note(detail: SleepReportDetail) -> str:
    """What a rollback of this run also undoes of the experimental Sleep jobs, or ``""``.

    Read from the fetched page of actions and, when the run has more, from
    the blobs in which the two phases report (memory-cloud#3245).
    """
    types = {action.action_type for action in detail.actions}
    more = detail.actions_has_more
    undone = []
    if types & {"lane_pick", "lane_ask"} or (
        more and "lane_select" in (detail.importance_result or {})
    ):
        undone.append("lane picks or questions")
    if "bundle_write" in types or (more and "topic_bundle" in (detail.consolidation_result or {})):
        undone.append("topic bundles")
    return f" It also undoes any {' and '.join(undone)} of the run." if undone else ""


@sleep.command(name="rollback")
@click.argument("context_id")
@click.argument("report_id")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
def sleep_rollback(context_id, report_id, yes):
    """Roll back a completed (or degraded) Sleep Maintenance run.

    Reverses edge creation, memory merges, importance updates, scope
    promotions, and archives, and what the experimental Sleep jobs did (lane
    picks, open questions, topic bundles; memory-cloud 0.213.0+; a run with
    lane actions needs your own credential). If some steps fail, the summary
    of what was reversed is still printed and the command exits non-zero.

    CONTEXT_ID is kept for backwards compatibility and not sent: the server
    finds the run by REPORT_ID (memory-cloud 0.126.0+ needs the editor or
    owner role on the run's own context).
    """
    # Bundled inline (not via ``_run_client_command``) so a "no" answer to
    # ``click.confirm(..., abort=True)`` propagates as ``click.Abort`` and
    # click prints "Aborted!" + exit 1 naturally — the helper's broad
    # ``except Exception`` would otherwise wrap it as "Error: ".
    client = _get_kagura_client()

    async def _run() -> dict[str, Any]:
        async with client:
            # The pre-fetch only feeds the confirm prompt — skip it on --yes.
            if not yes:
                detail = await client.get_sleep_report(context_id=context_id, report_id=report_id)
                click.confirm(
                    f"Roll back sleep run {report_id}? "
                    f"Started {detail.started_at}, {detail.action_count} action(s). "
                    "This reverses edge creation, merges, importance updates, "
                    f"promotions, and archives.{_experimental_undo_note(detail)}",
                    abort=True,
                )
            result = await client.rollback_sleep_run(context_id=context_id, report_id=report_id)
            return _without_unsent(result, result.model_dump(mode="json"))

    try:
        result = asyncio.run(_run())
        click.echo(json.dumps(result, indent=2, ensure_ascii=False))
    except (click.Abort, click.ClickException):
        raise
    except KaguraPartialRollbackError as e:
        # #256: the steps that succeeded stay reversed — show them, so the
        # operator can decide whether to retry, before failing the command.
        partial = {
            "report_id": e.report_id,
            "error": "partial_rollback",
            "rollback_summary": (
                _without_unsent(e.summary, e.summary.model_dump(mode="json")) if e.summary else None
            ),
        }
        click.echo(json.dumps(partial, indent=2, ensure_ascii=False))
        raise click.ClickException(_exc_message(e)) from e
    except Exception as e:
        raise click.ClickException(_cli_error_message(e)) from e


# =============================================================================
# Tool Guardrail Commands (issue #253, server v0.74.0+)
# =============================================================================


def _nonblank_path_option(ctx, param, value: Path | None) -> Path | None:
    """Refuse an empty or whitespace-only file name as a usage error (#285).

    ``click.Path`` turns ``''`` into ``Path('.')``, which only failed at the
    write (``Is a directory``); a blank name would create a file called ``' '``.
    """
    if value is not None and (value == Path() or not str(value).strip()):
        raise click.BadParameter("the path is blank; name a file")
    return value


def _add_tools_option(ctx, param, value: tuple[str, ...]) -> tuple[str, ...] | None:
    """``--add-tools NAME[,NAME...]`` (repeatable) as one normalized tuple; None when absent.

    A value that names no tool is a typo, so it is refused rather than
    dropped; so are more than 100 names (#300).
    """
    if not value:
        return None
    try:
        if any(not normalize_add_tools([item]) for item in value):
            raise click.BadParameter("must name at least one tool")
        return tuple(normalize_add_tools(value).split(","))
    except ValueError as e:
        raise click.BadParameter(str(e)) from None


@main.group()
def guardrails():
    """Inspect a context's tool guardrails (server v0.74.0+)."""
    pass


@guardrails.command(name="load")
@click.argument("context_id", required=False)
@click.option(
    "--cap",
    type=click.IntRange(1, 1000),
    help="Max tool-triggered memories (1-1000, server default 50)",
)
def guardrails_load(context_id, cap):
    """
    Load the full guardrail set (pinned + tool-triggered lanes) as JSON.

    CONTEXT_ID defaults to context_id in .kagura.json. Check
    pinned_truncated / tool_triggered_truncated before trusting the set as
    complete.

    \b
    Examples:
      kagura guardrails load
      kagura guardrails load CTX_UUID --cap 200
    """

    async def op(client: KaguraClient, ctx: str) -> dict[str, Any]:
        result = await client.load_guardrails(ctx, cap=cap)
        return result.model_dump(mode="json")

    _run_client_command(op, context_id)


@guardrails.command(name="digest")
@click.argument("context_id", required=False)
@click.option(
    "--target",
    type=click.Choice(["export", "instructions"]),
    default="export",
    show_default=True,
    help="export: the AGENTS.md block; instructions: the MCP server instructions preview",
)
@click.option(
    "--out",
    "out_path",
    type=click.Path(dir_okay=False, path_type=Path),
    callback=_nonblank_path_option,
    help="Write the export block into FILE (e.g. AGENTS.md) instead of printing it",
)
@click.option(
    "--profile",
    help=(
        "With --target instructions: the MCP URL's ?profile= value "
        "(full | core | google | microsoft)"
    ),
)
@click.option(
    "--tools",
    help="With --target instructions: the MCP URL's ?tools= allowlist",
)
@click.option(
    "--add-tools",
    multiple=True,
    metavar="NAME[,NAME...]",
    callback=_add_tools_option,
    help=(
        "With --target instructions: the MCP URL's ?add_tools= names (server v0.129.0+); "
        "comma-separated, may repeat"
    ),
)
def guardrails_digest(context_id, target, out_path, profile, tools, add_tools):
    """
    Render the tool guardrails for clients without tool hooks.

    Prints the digest (REST, API key or OAuth profile). With --out, splices
    the export block into FILE between its marker lines: an earlier block is
    replaced in place, an unchanged set rewrites nothing, and an empty set
    removes an earlier block. CONTEXT_ID defaults to context_id in
    .kagura.json.

    The block is workspace memory, not repository content: point --out at
    an untracked file, or keep a tracked one out of commits (git
    update-index --skip-worktree AGENTS.md) — in a public repository a
    committed block publishes the guardrail summaries.

    --target instructions previews a bare MCP URL (on memory-cloud 0.93.0+
    the core tool view). For a URL with ?profile=, ?tools= or ?add_tools=,
    repeat them with --profile / --tools / --add-tools: they decide which
    tool the truncation note names.

    \b
    Examples:
      kagura guardrails digest CTX_UUID
      kagura guardrails digest CTX_UUID --out AGENTS.md
      kagura guardrails digest CTX_UUID --target instructions --profile core
    """
    if out_path is not None and target != "export":
        raise click.UsageError("--out writes the export block; drop --target instructions")
    if (profile is not None or tools is not None or add_tools) and target != "instructions":
        raise click.UsageError(
            "--profile / --tools / --add-tools shape the instructions preview; "
            "add --target instructions"
        )
    try:
        config = load_config()
        ctx_id = _require_context_id(context_id, config)
        client = MemoryClient._from_resolved_auth(_resolve_cli_auth(config))

        async def _run() -> GuardrailDigest:
            async with client:
                return await client.get_guardrail_digest(
                    ctx_id, target=target, profile=profile, tools=tools, add_tools=add_tools
                )

        digest = asyncio.run(_run())
        if out_path is None:
            if not digest.text:
                click.echo(f"No tool guardrails in context {ctx_id}.", err=True)
            # The export block already ends in a newline; the instructions
            # preview does not, and should not glue itself to the prompt.
            click.echo(digest.text, nl=bool(digest.text) and not digest.text.endswith("\n"))
            return
        try:
            status = write_guardrail_block(out_path, digest.text)
        except ValueError as e:
            raise click.ClickException(f"{out_path}: {_exc_message(e)}; left unchanged") from e
    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(_cli_error_message(e)) from e
    click.echo(
        json.dumps(
            {
                "path": str(out_path),
                "status": status,
                "tool_triggered_version": digest.tool_triggered_version,
            },
            ensure_ascii=False,
        )
    )


# =============================================================================
# Measurement lane — HOW-MUCH axis (issue #254, server v0.54.0+)
# =============================================================================


@main.group()
def measure():
    """Record and read numeric measurement series (never recalled as memories)."""
    pass


# ignore_unknown_options lets a negative VALUE such as -3.5 parse as the
# positional instead of failing with "No such option: -3". The catch: click then
# passes EVERY unknown '-' token through as a positional. After the three
# positionals it is an extra argument, which click refuses, and in the VALUE
# slot the float type refuses anything but a number — but in the CONTEXT_ID or
# METRIC slot it would be accepted, so measure_record refuses those itself.
@measure.command(name="record", context_settings={"ignore_unknown_options": True})
@click.argument("context_id")
@click.argument("metric")
@click.argument("value", type=float)
@click.option("--unit", default=None, help="Display unit, e.g. 'kg' (max 32 chars).")
@click.option(
    "--at",
    "measured_at",
    default=None,
    help="ISO 8601 observation time (naive = UTC). Default: now.",
)
def measure_record(context_id, metric, value, unit, measured_at):
    """Append one numeric observation to METRIC's series in a context.

    Append-only: recording the same point twice stores two rows, and there is
    no delete. Measurements are never embedded, never returned by recall, and
    never merged or rewritten by Sleep consolidation; use `kagura remember` for
    prose such as "hit goal weight".

    \b
    Examples:
      kagura measure record <context-id> weight_kg 71.5 --unit kg
      kagura measure record <context-id> pnl_usd -120 --at 2026-09-01T00:00:00Z
    """
    # A mistyped option (`ctx --weight 71.5`, `-c dev 71.5`) reaches here as a
    # positional (see ignore_unknown_options above). Sending it would append a
    # junk series the append-only lane cannot delete, so refuse it as the option
    # it almost certainly is. No context id starts with '-', and the Python API
    # still accepts such a metric name for the rare caller who means one.
    for token in (context_id, metric):
        if token.startswith("-"):
            raise click.NoSuchOption(token, ctx=click.get_current_context())

    async def _op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        result = await client.record_measurement(
            context_id=context_id, metric=metric, value=value, measured_at=measured_at, unit=unit
        )
        return result.model_dump(mode="json")

    _run_client_command(_op, context_id=None, needs_context=False)


@measure.command(name="series")
@click.argument("context_id")
@click.argument("metric")
@click.option(
    "--period",
    type=click.Choice(get_args(MeasurementPeriod)),
    default=None,
    help="Bucket size (server default: day).",
)
@click.option(
    "--agg",
    type=click.Choice(get_args(MeasurementAggregate)),
    default=None,
    help="Per-bucket aggregate (server default: avg; 'last' = most recent value).",
)
@click.option(
    "--start",
    default=None,
    help="ISO 8601 window start, inclusive (naive = UTC). Default: end minus 30 days.",
)
@click.option(
    "--end",
    default=None,
    help="ISO 8601 window end, exclusive (naive = UTC). Default: now. Max window: 365 days.",
)
def measure_series(context_id, metric, period, agg, start, end):
    """Read METRIC's series in a context, bucketed and aggregated.

    Empty buckets are omitted, and buckets align to UTC boundaries.

    \b
    Examples:
      kagura measure series <context-id> weight_kg --period week
      kagura measure series <context-id> pnl_usd --agg sum --start 2026-01-01T00:00:00
    """

    async def _op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        result = await client.recall_series(
            context_id=context_id, metric=metric, period=period, agg=agg, start=start, end=end
        )
        return result.model_dump(mode="json")

    _run_client_command(_op, context_id=None, needs_context=False)


@measure.command(name="metrics")
@click.argument("context_id")
@click.option(
    "--tags",
    callback=_measure_tags_option,
    help="Comma-separated tags: only observations stored with a memory that has them",
)
@click.option(
    "--tags-match", type=click.Choice(["any", "all"]), help="With --tags (server default any)"
)
@click.option(
    "--source-ref",
    callback=_source_ref_option,
    help="Only observations stored with a memory of this creation source (its exact "
    "source_ref), or 'unknown'",
)
@click.option("--limit", type=click.IntRange(1, 100), help="Rows per page (default 50)")
@click.option("--cursor", help="next_cursor of the previous page (repeat the same filters)")
def measure_metrics(context_id, tags, tags_match, source_ref, limit, cursor):
    """List what a context has recorded (server v0.225.0+).

    One row per exact (metric, unit) pair, with its count and latest value;
    units are never merged or converted. Page on with --cursor and the same
    filters while has_more is true.

    \b
    Examples:
      kagura measure metrics <context-id>
      kagura measure metrics <context-id> --tags health,morning --tags-match all
      kagura measure metrics <context-id> --limit 20 --cursor <next_cursor>
    """

    async def _op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        result = await client.list_measurement_metrics(
            context_id,
            tags=_parse_tags(tags),
            tags_match=tags_match,
            source_ref=source_ref,
            limit=limit,
            # The server refuses an empty cursor: a blank one is the first page.
            cursor=_blank_to_none(cursor),
        )
        return result.model_dump(mode="json")

    _run_client_command(_op, context_id=None, needs_context=False)


@measure.command(name="list")
@click.argument("context_id")
@click.option("--metric", default=None, help="Exact series name. Default: every metric.")
@click.option("--unit", default=None, help="Exact unit as recorded (case-sensitive).")
@click.option(
    "--unit-mode",
    type=click.Choice(get_args(MeasurementUnitMode)),
    default=None,
    help="all, unitless (recorded without a unit) or exact (needs --unit). "
    "Default: exact with --unit, else all.",
)
@click.option("--start", default=None, help="ISO 8601 start, inclusive (naive = UTC).")
@click.option("--end", default=None, help="ISO 8601 end, exclusive (naive = UTC).")
@click.option(
    "--tags",
    callback=_measure_tags_option,
    help="Comma-separated tags: only observations stored with a memory that has them",
)
@click.option(
    "--tags-match", type=click.Choice(["any", "all"]), help="With --tags (server default any)"
)
@click.option(
    "--source-ref",
    callback=_source_ref_option,
    help="Only observations stored with a memory of this creation source (its exact "
    "source_ref), or 'unknown'",
)
@click.option("--limit", type=click.IntRange(1, 100), help="Rows per page (default 50)")
@click.option("--cursor", help="next_cursor of the previous page (repeat the same filters)")
def measure_list(
    context_id, metric, unit, unit_mode, start, end, tags, tags_match, source_ref, limit, cursor
):
    """List single observations, newest first (server v0.225.0+).

    Without filters the pages cover every retained observation: no default
    window and no 365-day limit, unlike `kagura measure series`. Page on with
    --cursor and the same filters while has_more is true.

    \b
    Examples:
      kagura measure list <context-id> --metric weight_kg --unit kg
      kagura measure list <context-id> --unit-mode unitless --start 2026-09-01T00:00:00Z
      kagura measure list <context-id> --source-ref unknown   # no recorded source
    """

    async def _op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        result = await client.list_measurements(
            context_id,
            metric=metric,
            unit=unit,
            unit_mode=unit_mode,
            start=start,
            end=end,
            tags=_parse_tags(tags),
            tags_match=tags_match,
            source_ref=source_ref,
            limit=limit,
            # The server refuses an empty cursor: a blank one is the first page.
            cursor=_blank_to_none(cursor),
        )
        return result.model_dump(mode="json")

    _run_client_command(_op, context_id=None, needs_context=False)


# =============================================================================
# Setup Commands
# =============================================================================


@main.group()
def setup():
    """Set up Kagura integrations for AI coding tools."""
    pass


def _guardrails_option(ctx, param, value: str | None) -> str | None:
    """Accept only ``off`` or a context UUID: the server silently ignores anything else."""
    if value is None:
        return None
    try:
        return normalize_guardrails(value)
    except ValueError as e:
        raise click.BadParameter(str(e)) from None


class _HarnessCommand(click.Command):
    """``kagura setup <harness>``: ``--agents-md=VALUE`` takes VALUE as written (#285).

    click reads an option whose value may be left out (``is_flag=False``,
    ``flag_value``) by pushing an ``=VALUE`` back onto the arguments, and then
    parses a VALUE that starts with ``-`` as the next option: ``--agents-md=-y``
    wrote the default file and silently set ``-y``. Such a VALUE is passed as
    ``./VALUE``, the same path.
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        end = args.index("--") if "--" in args else len(args)
        args = [
            a.replace("=-", "=./-", 1) if i < end and a.startswith("--agents-md=-") else a
            for i, a in enumerate(args)
        ]
        return super().parse_args(ctx, args)


def _agents_md_option(ctx, param, value: str | None) -> str | None:
    """``--agents-md``: None when absent, ``""`` for the harness's default file, else PATH.

    A PATH of only whitespace is refused, rather than creating a file named
    ``' '`` (#285).
    """
    if value and not value.strip():
        raise click.BadParameter(
            "the path is blank; name a file, or give --agents-md alone for the default one"
        )
    return value


def _tool_profile_option(ctx, param, value: str | None) -> str | None:
    """``--tool-profile NAME``, trimmed; None when absent.

    A blank name and one starting with ``-`` are refused: the stdio entry
    passes it to ``kagura-mcp`` as its own argv item.
    """
    if value is None:
        return None
    try:
        return normalize_tool_profile(value)
    except ValueError as e:
        raise click.BadParameter(str(e)) from None


def _default_context_option(ctx, param, value: str | None) -> str | None:
    """``--context``: a context UUID, canonicalized.

    memory-cloud refuses every call that relies on any other value
    (``invalid_context_id_format``), so it is refused here instead.
    """
    if value is None:
        return None
    try:
        return normalize_uuid(value.strip(), label="--context")
    except ValueError as e:
        raise click.BadParameter(str(e)) from None


# `--tool-profile` / `--add-tools` on `kagura setup claude|codex|hermes|openclaw` (#300).
_TOOL_PROFILE_HELP = (
    "Add ?profile=NAME to the upstream MCP URL (server v0.73.0+): the tools tools/list "
    "shows. Without it memory-cloud 0.93.0+ lists 'core' (22 tools on 0.231.0); 'full' "
    "lists every tool (77); 'google' and its alias 'microsoft' (v0.158.0+) list 'core' "
    "without describe_tools and guide; 'write' (v0.195.0+) lists only remember, "
    "remember_batch, update_memory and forget. Names are case-sensitive, and the server "
    "fails tools/list for one it does not know. A profile is a view, "
    "not an authorization boundary: tools/call reaches an unlisted tool too, except that "
    "the google views refuse describe_tools and guide (unknown_tool), and that a URL "
    "with strict=1 (server v0.229.0+) refuses every unlisted tool (permission_denied). "
    "A ?tools= allowlist already on the URL wins over it."
)
_ADD_TOOLS_HELP = (
    "Add ?add_tools= to the upstream MCP URL (server v0.129.0+): tools listed on top of "
    "the profile, e.g. explore, which recall's explore_hints need (or --tool-profile "
    "full). Comma-separated, may repeat. The server ignores an unknown name, and the list "
    "under a ?tools= allowlist."
)
# `--notices off` on `kagura setup claude|codex|hermes|openclaw` (#342).
_NOTICES_HELP = (
    "Add ?notices=off to the upstream MCP URL (server v0.161.0+): bootstrap replies carry "
    "no service notices and, from v0.213.0, none of Sleep's questions. A notice is "
    "delivered once per person, so only a headless "
    "connection, one no person reads, should turn them off. 'off' is the only value; "
    "without it notices stay on."
)


@setup.command(name="claude")
@click.option("--api-key", help="Kagura API key (skip prompt)")
@click.option(
    "--mcp-url",
    help=(
        "MCP URL for the API key (skip prompt). The project .kagura.json's mcp_url is "
        "the default only for that file's own api_key, never for --api-key."
    ),
)
@click.option("--context-id", help="Context ID or name (skip prompt)")
@click.option(
    "--profile",
    default=None,
    help=(
        "OAuth profile name (from `kagura auth login`). Writes the refresh-aware "
        "`kagura-mcp` stdio entry instead of a static API-key url. "
        "Mutually exclusive with --api-key."
    ),
)
@click.option("--project-dir", default=".", help="Project directory (default: current)")
@click.option("--non-interactive", "-y", is_flag=True, help="No prompts, use defaults/flags")
@click.option("--no-auto-context", is_flag=True, help="Disable auto-select by directory name")
@click.option(
    "--scope",
    type=click.Choice(["project", "user"]),
    default="project",
    show_default=True,
    help=(
        "Where the kagura-memory MCP entry goes. project: <project>/.mcp.json. "
        "user: every project on this machine, written with `claude mcp add-json "
        "--scope user` (needs the claude CLI); recommended with --profile when one "
        "profile serves every project. With an API key, the user-scope entry sends "
        "$KAGURA_MCP_API_KEY, which Claude Code reads when it connects: set it where "
        "Claude Code starts. A stronger scope's entry (local > project > "
        "user) hides a weaker one: setup warns, and with -y refuses to write an "
        "entry that would be hidden."
    ),
)
@click.option(
    "--guardrails",
    default=None,
    metavar="off|CONTEXT_ID",
    callback=_guardrails_option,
    help=(
        "Add ?guardrails= to the upstream MCP URL (server v0.74.0+; kagura-mcp "
        "--guardrails, or the url's query for an API key). A re-run without it drops an "
        "earlier value. 'off' stops the server's guardrail digest AND "
        "removes the guardrails block from get_context_info: use it only when hooks, "
        "such as the kagura-memory plugin's, deliver guardrails. A context UUID picks "
        "that context's digest."
    ),
)
@click.option(
    "--tool-profile",
    default=None,
    metavar="NAME",
    callback=_tool_profile_option,
    help=_TOOL_PROFILE_HELP + " An unknown name leaves Claude Code with no Kagura tools.",
)
@click.option(
    "--add-tools",
    multiple=True,
    metavar="NAME[,NAME...]",
    callback=_add_tools_option,
    help=_ADD_TOOLS_HELP + " A re-run without it drops an earlier list.",
)
@click.option(
    "--notices",
    default=None,
    metavar="off",
    callback=_notices_option,
    help=_NOTICES_HELP
    + " A re-run without it drops an earlier --notices off; a ?notices=off written in "
    "the MCP URL itself stays.",
)
@click.option(
    "--context",
    "default_context",
    default=None,
    metavar="CONTEXT_ID",
    callback=_default_context_option,
    help=(
        "Add ?context= to the upstream MCP URL (server v0.114.0+): the default context "
        "for context-scoped tools called without context_id, so a session can skip "
        "list_contexts. An explicit context_id wins, and the default is checked like one. "
        "Unlike --context-id (the project's hooks and commands), it is a UUID."
    ),
)
@click.option(
    "--session-hook/--no-session-hook",
    default=None,
    help=(
        "SessionStart hook that recalls trusted project memories (default: on). "
        "--no-session-hook removes one setup installed."
    ),
)
@click.option(
    "--sync-hook/--no-sync-hook",
    default=True,
    help=(
        "PostToolUse hook that syncs .claude/memory/ writes (default: on). "
        "--no-sync-hook removes one setup installed."
    ),
)
@click.option(
    "--commands/--no-commands",
    default=None,
    help=(
        "/kagura-recall and /kagura-remember (default: on). --no-commands removes the "
        "files setup wrote."
    ),
)
def setup_claude(
    api_key,
    mcp_url,
    context_id,
    profile,
    project_dir,
    non_interactive,
    no_auto_context,
    scope,
    guardrails,
    tool_profile,
    add_tools,
    notices,
    default_context,
    session_hook,
    sync_hook,
    commands,
):
    """
    Set up Kagura Memory integration for Claude Code.

    Configures .kagura.json, the kagura-memory MCP entry, hooks, and skills
    for the target project.

    \b
    Two auth modes:
      - default (API key): static token baked into the entry (CI / service accounts)
      - --profile NAME (OAuth): refresh-aware `kagura-mcp` stdio proxy, no silent 401s

    When the memory-cloud kagura-memory Claude Code plugin is installed, an
    interactive run offers to skip /kagura-recall and /kagura-remember, which
    duplicate its commands, asks whether to keep the SessionStart recall hook
    (the plugin has no automatic recall), and prints the plugin's settings.

    \b
    Examples:
      kagura setup claude
      kagura setup claude --profile default        # OAuth via kagura-mcp (recommended)
      kagura setup claude --profile default --scope user   # one entry for every project
      kagura setup claude --profile default --guardrails off --tool-profile core
      kagura setup claude --profile default --add-tools explore --context CTX_UUID
      kagura setup claude --api-key kagura_xxx --mcp-url http://localhost:8080/mcp/w/{workspace_id}
      kagura setup claude -y --api-key kagura_xxx --context-id my-project
      kagura setup claude --no-commands      # plugin users: its /kagura-memory:* instead
      kagura setup claude --no-auto-context  # always show full context list
    """
    try:
        run_setup_claude(
            api_key=api_key,
            mcp_url=mcp_url,
            context_id=context_id,
            project_dir=project_dir,
            non_interactive=non_interactive,
            no_auto_context=no_auto_context,
            profile=profile,
            scope=scope,
            guardrails=guardrails,
            tool_profile=tool_profile,
            add_tools=add_tools,
            default_context=default_context,
            notices=notices,
            session_hook=session_hook,
            sync_hook=sync_hook,
            commands=commands,
        )
    except (click.Abort, click.ClickException):
        # click.Abort fires on Ctrl+D / explicit abort during prompts — let Click
        # render its default "Aborted!" UX instead of reporting "Setup failed: Abort".
        raise
    except Exception as e:
        raise click.ClickException(f"Setup failed: {_exc_message(e)}") from e


# `kagura setup codex|hermes|openclaw` (#260): one option set, worded per harness.
_HARNESS_GUARDRAILS_HELP = {
    "codex": (
        "Add `--guardrails` to the kagura-mcp arguments (the URL's ?guardrails= with "
        "--url-form; server v0.74.0+). Codex reads the MCP instructions, which then carry "
        "that context's tool guardrail digest. Defaults to --context-id, or to 'off' with "
        "--url-form and an API key while the kagura-memory plugin's guardrail hooks are on. "
        "Use a context whose editor list you control. 'off' also removes the guardrails block "
        "from get_context_info. With --oauth, changing it later means `codex mcp login` again."
    ),
    "hermes": (
        "Never written: Hermes does not read MCP instructions. 'off' is refused (it would "
        "remove the get_context_info guardrails block, Hermes's only guardrail lane); a "
        "context UUID only picks the AGENTS.md export's context. A ?guardrails= context in "
        "--mcp-url is dropped too."
    ),
    "openclaw": (
        "Never written: OpenClaw does not read MCP instructions. 'off' is refused (it would "
        "remove the get_context_info guardrails block, OpenClaw's only guardrail lane); a "
        "context UUID only picks the AGENTS.md export's context. A ?guardrails= context in "
        "--mcp-url is dropped too."
    ),
}
_HARNESS_AGENTS_MD_HELP = {
    "codex": (
        "Also write the context's tool guardrail export block into PATH (default "
        "~/.codex/AGENTS.md, or AGENTS.override.md when it exists). Rarely needed: the "
        "digest already arrives in the MCP instructions. Only the marked block changes."
    ),
    "hermes": (
        "Write the context's tool guardrail export block into PATH (default: the context "
        "file Hermes loads from here: the nearest .hermes.md or HERMES.md up to the git "
        "root, else this directory's AGENTS file, else its CLAUDE.md, else a new "
        "AGENTS.md; none when only Cursor rules load, which a new AGENTS.md would stop "
        "loading). An interactive run offers it. Only the marked block changes; an empty "
        "set removes it."
    ),
    "openclaw": (
        "Write the context's tool guardrail export block into PATH (default AGENTS.md in "
        "the workspace OpenClaw loads every session: $OPENCLAW_WORKSPACE_DIR, else workspace/ "
        "in $OPENCLAW_STATE_DIR or ~/.openclaw). An interactive run offers it. Only the "
        "marked block changes."
    ),
}
_HARNESS_KEY_ENV_HELP = {
    "codex": (
        "With --url-form: the variable Codex reads the API key from (bearer_token_env_var; "
        "default KAGURA_API_KEY, which every kagura command also ranks above OAuth profiles). "
        "Not with --oauth."
    ),
    "hermes": (
        "Not accepted: Hermes names the variable MCP_<NAME>_API_KEY and asks for the key itself."
    ),
    "openclaw": (
        "With --url-form: the variable the Authorization header references, kept in "
        "OpenClaw's .env ($OPENCLAW_STATE_DIR, else ~/.openclaw; default KAGURA_API_KEY). "
        "Not with --oauth."
    ),
}
_HARNESS_OAUTH_HELP = {
    "codex": (
        "With --url-form: a URL entry with no key. memory-cloud 0.77.0+ (setup checks first) "
        "accepts Codex's client registration, and Codex then signs in itself: `codex mcp add` "
        "starts the browser sign-in, so it runs only with a terminal and without -y; otherwise "
        "setup prints the table, and you sign in with `codex mcp login NAME` (--no-browser "
        "when the browser cannot reach Codex's loopback callback)."
    ),
    "hermes": (
        "With --url-form: a URL entry with `auth: oauth` and no key. memory-cloud 0.77.0+ "
        "(setup checks first) accepts Hermes's client registration, and Hermes then signs in "
        "itself when `hermes mcp add` probes it (given --connect-timeout 315, which Hermes "
        "keeps), or later with `hermes mcp login NAME`; on memory-cloud 0.78.0+, "
        "`hermes mcp login NAME --flow device` signs in with a code and needs no loopback "
        "callback."
    ),
    "openclaw": (
        "With --url-form: a URL entry with `auth: oauth` and no key. memory-cloud 0.77.0+ "
        "(setup checks first) accepts OpenClaw's client registration. OpenClaw saves the "
        "entry without probing; sign in with `openclaw mcp login NAME`, then run "
        "`openclaw mcp doctor NAME --probe`."
    ),
}


def _harness_command(harness: HarnessName):
    """Register ``kagura setup <harness>`` with the options every harness takes."""

    def decorate(f):
        options = [
            click.option(
                "--profile",
                help=(
                    "OAuth profile (from `kagura auth login`) the entry runs "
                    "`kagura-mcp --profile` with. Required unless --url-form."
                ),
            ),
            click.option(
                "--name",
                default=MCP_SERVER_NAME,
                show_default=True,
                help=(
                    "MCP server name in the harness config: 1-64 letters, digits, '-' or '_', "
                    "starting with a letter or digit"
                ),
            ),
            click.option(
                "--context-id",
                help="Context ID or name, for the guardrails lane and the AGENTS.md export only",
            ),
            click.option(
                "--guardrails",
                default=None,
                metavar="off|CONTEXT_ID",
                callback=_guardrails_option,
                help=_HARNESS_GUARDRAILS_HELP[harness],
            ),
            click.option(
                "--tool-profile",
                default=None,
                metavar="NAME",
                callback=_tool_profile_option,
                help=_TOOL_PROFILE_HELP
                + " On the stdio entry it becomes `kagura-mcp --tool-profile`; with "
                "--url-form, a ?profile= already in --mcp-url is kept without it.",
            ),
            click.option(
                "--add-tools",
                multiple=True,
                metavar="NAME[,NAME...]",
                callback=_add_tools_option,
                help=_ADD_TOOLS_HELP
                + " On the stdio entry it becomes `kagura-mcp --add-tools`; with "
                "--url-form, an ?add_tools= already in --mcp-url is kept without it.",
            ),
            click.option(
                "--notices",
                default=None,
                metavar="off",
                callback=_notices_option,
                help=_NOTICES_HELP
                + " On the stdio entry it becomes `kagura-mcp --notices off`; with "
                "--url-form, a ?notices= already in --mcp-url is kept without it.",
            ),
            click.option(
                "--agents-md",
                is_flag=False,
                flag_value="",
                default=None,
                metavar="[PATH]",
                callback=_agents_md_option,
                help=_HARNESS_AGENTS_MD_HELP[harness],
            ),
            click.option(
                "--url-form",
                is_flag=True,
                help=(
                    "Write a URL entry instead of the kagura-mcp stdio entry (needs --mcp-url). "
                    "It sends a long-lived API key from an environment variable, which setup "
                    "never sees; with --oauth it holds no key, and the harness signs in itself."
                ),
            ),
            click.option(
                "--mcp-url",
                help=(
                    "With --url-form: the MCP URL your API key works with, or that the harness "
                    "signs in to with --oauth (…/mcp/w/<workspace>)"
                ),
            ),
            click.option("--api-key-env", metavar="VAR", help=_HARNESS_KEY_ENV_HELP[harness]),
            click.option("--oauth", is_flag=True, help=_HARNESS_OAUTH_HELP[harness]),
            click.option(
                "--force", is_flag=True, help="Replace an existing entry of the same name"
            ),
            click.option(
                "--non-interactive",
                "-y",
                is_flag=True,
                help="No prompts; never hands the terminal to a harness CLI",
            ),
            click.option(
                "--dry-run",
                is_flag=True,
                help="Show the command or block, the entry and the AGENTS.md step; change nothing",
            ),
        ]
        for option in reversed(options):
            f = option(f)
        return setup.command(name=harness, cls=_HarnessCommand)(f)

    return decorate


def _run_setup_harness_command(harness: HarnessName, params: dict[str, Any]) -> None:
    try:
        run_setup_harness(harness, **params)
    except (click.Abort, click.ClickException):
        raise
    except Exception as e:
        raise click.ClickException(f"Setup failed: {_exc_message(e)}") from e


@_harness_command("codex")
def setup_codex(**params):
    """
    Set up Kagura Memory for OpenAI Codex (CLI and IDE extension).

    Adds the kagura-memory MCP server with `codex mcp add`, which writes
    ~/.codex/config.toml ($CODEX_HOME); with --force the same command
    replaces an entry of the same name. By default the entry runs the
    refresh-aware kagura-mcp proxy, by absolute path, on your `kagura auth
    login` profile: no API key, and Codex never signs in to Kagura itself.
    Without codex on PATH, setup prints the [mcp_servers] table to add
    instead.

    Codex reads the server's MCP instructions, so --context-id (or
    --guardrails CONTEXT_ID) puts that context's tool guardrail digest in
    them. The kagura-memory Codex plugin's guardrail hooks read only a URL
    entry's bearer: with them turned on, use --url-form with an API key.

    With --url-form --oauth (memory-cloud 0.77.0+, whose client registration
    accepts Codex; setup checks the version first), the entry is a bare URL
    and Codex then signs in itself: `codex mcp add` starts the browser
    sign-in, so setup runs it only with a terminal and without -y, and
    otherwise prints the table for you to add and sign in with `codex mcp
    login NAME`. Codex keeps the token in its own store, keyed on the URL.
    The stdio entry stays the default.

    \b
    Examples:
      kagura setup codex --profile default
      kagura setup codex --profile default --context-id CTX_UUID
      kagura setup codex --url-form --mcp-url https://memory.kagura-ai.com/mcp/w/WS_ID
      kagura setup codex --url-form --oauth --mcp-url https://memory.kagura-ai.com/mcp/w/WS_ID
      kagura setup codex --profile default --dry-run
    """
    _run_setup_harness_command("codex", params)


@_harness_command("hermes")
def setup_hermes(**params):
    """
    Set up Kagura Memory for Hermes Agent.

    Runs `hermes mcp add` attached to this terminal: it probes the server,
    asks which tools to enable, and asks before replacing an entry. With
    -y, without a terminal or without hermes on PATH, setup prints the
    mcp_servers block and the config.yaml to add it to ($HERMES_HOME, or
    the active Hermes profile's) and changes nothing; when that file
    already has an mcp_servers key, only the entry to put under it. The
    entry runs the refresh-aware kagura-mcp proxy, by absolute path, on
    your `kagura auth login` profile.

    Hermes does not read MCP instructions: guardrails reach it through
    get_context_info (on by default) and, if you choose, an export block
    (--agents-md; an interactive run offers it) in the context file Hermes
    loads from this directory, so a user's own file keeps loading. Hermes
    loads only the first type it finds (.hermes.md/HERMES.md, AGENTS files,
    CLAUDE.md, Cursor rules); with only Cursor rules, name a file with
    --agents-md PATH.

    With --url-form --oauth (memory-cloud 0.77.0+, whose client registration
    accepts Hermes Agent; setup checks the version first), the entry is a
    URL with `auth: oauth`, and Hermes then signs in itself when `hermes mcp
    add` probes it (setup gives the add --connect-timeout 315, the bound
    `hermes mcp login` uses, which Hermes keeps as the entry's
    connect_timeout), or later with `hermes mcp login NAME` (the browser
    flow, or --flow device on memory-cloud 0.78.0+). The stdio entry stays
    the default.

    \b
    Examples:
      kagura setup hermes --profile default
      kagura setup hermes --profile default --context-id CTX_UUID --agents-md
      kagura setup hermes --url-form --mcp-url https://memory.kagura-ai.com/mcp/w/WS_ID
      kagura setup hermes --url-form --oauth --mcp-url https://memory.kagura-ai.com/mcp/w/WS_ID
      kagura setup hermes --profile default -y     # print the block only
    """
    _run_setup_harness_command("hermes", params)


@_harness_command("openclaw")
def setup_openclaw(**params):
    """
    Set up Kagura Memory for OpenClaw.

    Adds the kagura-memory MCP server with `openclaw mcp add`, which
    probes it before saving; --force replaces an entry with
    `openclaw mcp set`. Both write openclaw.json in $OPENCLAW_STATE_DIR
    (else ~/.openclaw), or $OPENCLAW_CONFIG_PATH, which the Gateway
    hot-reloads. Without openclaw on PATH, setup prints the mcp.servers
    block instead. The entry runs the refresh-aware kagura-mcp proxy, by
    absolute path, on your `kagura auth login` profile; a --url-form
    entry always sets transport "streamable-http" (OpenClaw defaults a
    URL entry to SSE).

    OpenClaw does not read MCP instructions: guardrails reach it through
    get_context_info (on by default) and, if you choose, an export block in
    AGENTS.md in its default workspace, $OPENCLAW_WORKSPACE_DIR or else
    workspace/ in that state directory (--agents-md; an interactive run
    offers it).

    With --url-form --oauth (memory-cloud 0.77.0+, whose client registration
    accepts OpenClaw; setup checks the version first), the entry is a URL
    with `auth: "oauth"` and no header, which OpenClaw saves without
    probing: sign in with `openclaw mcp login NAME`, then check it with
    `openclaw mcp doctor NAME --probe`. The stdio entry stays the
    default.

    \b
    Examples:
      kagura setup openclaw --profile default
      kagura setup openclaw --profile default --context-id CTX_UUID --agents-md
      kagura setup openclaw --url-form --mcp-url https://memory.kagura-ai.com/mcp/w/WS_ID
      kagura setup openclaw --url-form --oauth --mcp-url https://memory.kagura-ai.com/mcp/w/WS_ID
      kagura setup openclaw --profile default --force
    """
    _run_setup_harness_command("openclaw", params)


# =============================================================================
# Resource Token Commands
# =============================================================================


def _resolve_cli_auth(config: dict[str, Any]) -> _StaticAuth | _OAuthAuth:
    """Resolve a REST client's credential via the canonical SDK chain.

    Walks :func:`_resolve_auth`'s precedence (``env > OAuth profile >
    .kagura.json``), matching :class:`FilesClient` and :class:`KaguraClient`,
    and turns a credential error into a clean ``ClickException``.
    """
    from .exceptions import KaguraAuthError

    try:
        # No explicit URL, so each resolver branch pairs its credential with
        # its own URL source (env → KAGURA_MCP_URL, OAuth → profile's stored
        # mcp_url, config → .kagura.json's mcp_url). Forwarding
        # ``config.get("mcp_url")`` would send every branch's credential to
        # the file's URL (see PR #119 review).
        auth = _resolve_config_auth(config)
    except KaguraAuthError as e:
        raise click.ClickException(_exc_message(e)) from e
    _echo_unused_config_url(config, auth)
    return auth


def _get_resource_client(*, mcp_url: str | None = None, typed: str | None = None) -> ResourceClient:
    """Load config and create ResourceClient via the canonical SDK chain.

    OAuth-only operators can run all ``kagura resource`` commands except
    ``kagura resource setup``, which currently requires a static api_key
    (see :meth:`ResourceClient.setup_resource`).

    ``typed`` names a value typed for this command that rides on the
    client's requests (the ``-k`` resource key); ``mcp_url`` is that
    command's ``--mcp-url``. See :func:`_resolve_typed_secret_cli_auth`.
    """
    config = load_config()
    if typed is None:
        return ResourceClient._from_resolved_auth(_resolve_cli_auth(config))
    return ResourceClient._from_resolved_auth(
        _resolve_typed_secret_cli_auth(config, mcp_url, typed)
    )


def _resolve_typed_secret_cli_auth(
    config: dict[str, Any], mcp_url: str | None, typed: str
) -> _StaticAuth | _OAuthAuth:
    """The credential for a command that sends ``typed``, a value typed for it.

    With ``--mcp-url`` the credential the chain resolves goes there. Without
    it each credential keeps its own URL, and the command stops before
    sending anything when the server would come from a ``.kagura.json`` in
    the current directory (see
    :func:`~kagura_memory._auth._typed_secret_refusal`). When it is not
    stopped and the account is that file's api_key, one line on stderr says so
    (:func:`~kagura_memory._auth._typed_value_account_note`).
    """
    from .exceptions import KaguraAuthError

    try:
        auth, refusal = _resolve_typed_secret_auth(config, mcp_url, typed)
    except KaguraAuthError as e:
        raise click.ClickException(_exc_message(e)) from e
    if refusal is not None:
        raise click.ClickException(refusal)
    if note := _typed_value_account_note(config, auth):
        click.echo(note, err=True)
    if mcp_url is None or not mcp_url.strip():
        _echo_unused_config_url(config, auth)
    return auth


def _get_kagura_client() -> KaguraClient:
    """Load config and create KaguraClient.

    Unlike :func:`_get_resource_client`, this does NOT pre-check for
    an api_key — ``KaguraClient.__init__`` runs the full resolution
    chain (env > OAuth profile > .kagura.json) so a ``kagura auth
    login``-only setup works without a static api_key. The credential
    error from the chain is translated to a ``ClickException`` so the
    operator sees a clean message instead of a traceback.
    """
    from .exceptions import KaguraAuthError

    config = load_config()
    try:
        return _config_client(config)
    except KaguraAuthError as e:
        raise click.ClickException(_exc_message(e)) from e


def _run_resource_command(
    operation: Callable[[ResourceClient], Awaitable[Any]],
    *,
    mcp_url: str | None = None,
    typed: str | None = None,
) -> None:
    """Execute a ResourceClient operation with standard boilerplate.

    ``typed`` / ``mcp_url``: see :func:`_get_resource_client`.
    """
    try:
        client = (
            _get_resource_client()
            if typed is None
            else _get_resource_client(mcp_url=mcp_url, typed=typed)
        )

        async def _run() -> Any:
            async with client:
                return await operation(client)

        result = asyncio.run(_run())
        if result is not None:
            click.echo(result)
    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(_cli_error_message(e)) from e


# What the typed-value refusal names for ``kagura resource ingest`` /
# ``ingest-batch`` / ``import`` (see _resolve_typed_secret_cli_auth).
_RESOURCE_KEY = "the resource key (-k)"


@main.group()
def resource():
    """Manage resource tokens and ingest external data."""
    pass


@resource.group(name="tokens")
def resource_tokens():
    """Manage resource tokens (CRUD)."""
    pass


@resource_tokens.command(name="list")
@click.option("--resource-id", "-r", help="Filter by resource ID")
@click.option("--limit", "-l", type=int, default=50, help="Results per page (max 100)")
def tokens_list(resource_id, limit):
    """
    List resource tokens.

    \b
    Examples:
      kagura resource tokens list
      kagura resource tokens list --resource-id products
    """

    async def op(client: ResourceClient) -> str:
        result = await client.list_tokens(resource_id=resource_id, limit=limit)
        return result.model_dump_json(indent=2)

    _run_resource_command(op)


@resource_tokens.command(name="create")
@click.option("--resource-id", "-r", required=True, help="Resource ID to scope token to")
@click.option("--description", "-d", help="Token description")
@click.option("--quota", "-q", type=int, default=1000, help="Events per hour (1-10000)")
def tokens_create(resource_id, description, quota):
    """
    Create a new resource token.

    The token is shown ONLY once — save it immediately.

    \b
    Examples:
      kagura resource tokens create -r products
      kagura resource tokens create -r slack-messages -d "Slack integration" -q 5000
    """

    async def op(client: ResourceClient) -> str:
        result = await client.create_token(
            resource_id=resource_id,
            description=description,
            quota_events_per_hour=quota,
        )
        return result.model_dump_json(indent=2)

    _run_resource_command(op)


@resource_tokens.command(name="update")
@click.argument("token_id")
@click.option("--description", "-d", help="Updated description")
@click.option("--quota", "-q", type=int, help="Updated events per hour (1-10000)")
def tokens_update(token_id, description, quota):
    """
    Update a resource token.

    \b
    Examples:
      kagura resource tokens update rtok_0123456789abcdefABCDEF -d "New description"
      kagura resource tokens update 42 -q 2000   # integer id (server < v0.89.0)
    """
    if description is None and quota is None:
        raise click.ClickException("At least --description or --quota is required")

    async def op(client: ResourceClient) -> str:
        result = await client.update_token(
            token_id=token_id,
            description=description,
            quota_events_per_hour=quota,
        )
        return result.model_dump_json(indent=2)

    _run_resource_command(op)


@resource_tokens.command(name="revoke")
@click.argument("token_id")
def tokens_revoke(token_id):
    """
    Revoke (soft-delete) a resource token.

    \b
    Examples:
      kagura resource tokens revoke rtok_0123456789abcdefABCDEF
    """

    async def op(client: ResourceClient) -> str:
        await client.revoke_token(token_id)
        return "Token revoked."

    _run_resource_command(op)


@resource.command(name="ingest")
@click.option("--resource-id", "-r", required=True, help="Resource ID")
@click.option("--api-key", "-k", required=True, help="Resource API key (X-Resource-API-Key)")
@click.option("--doc-id", required=True, help="Document ID")
@click.option("--op", type=click.Choice(["upsert", "delete"]), default="upsert", help="Operation")
@click.option("--version", "-V", type=int, help="Document version (>=1)")
@click.option("--payload", "-p", help="JSON payload string")
@click.option("--importance", "-i", type=float, help="Importance 0.0-1.0")
@click.option(
    "--mcp-url",
    metavar="URL",
    default=None,
    help="MCP URL of the server to send the resource key to (default: the credential's own URL)",
)
def ingest(resource_id, api_key, doc_id, op, version, payload, importance, mcp_url):
    """
    Ingest a single resource event.

    The -k key goes to your account credential's server. When that server
    would come from a .kagura.json in the current directory, the command
    stops before sending: pass --mcp-url with the server's URL.

    \b
    Examples:
      kagura resource ingest -r products -k KEY --doc-id SKU-001 -p '{"name":"Widget","price":9.99}'
      kagura resource ingest -r products -k KEY --doc-id SKU-999 --op delete
    """
    try:
        parsed_payload = json.loads(payload) if payload else None
    except json.JSONDecodeError as e:
        raise click.ClickException(f"Invalid JSON payload: {_exc_message(e)}") from e

    event = ResourceEventRequest(
        op=op,
        doc_id=doc_id,
        version=version,
        payload=parsed_payload,
        importance=importance,
    )

    async def op_fn(client: ResourceClient) -> str:
        result = await client.ingest_event(resource_id, api_key, event)
        return result.model_dump_json(indent=2)

    _run_resource_command(op_fn, mcp_url=mcp_url, typed=_RESOURCE_KEY)


@resource.command(name="ingest-batch")
@click.option("--resource-id", "-r", required=True, help="Resource ID")
@click.option("--api-key", "-k", required=True, help="Resource API key (X-Resource-API-Key)")
@click.option("--file", "-f", type=click.File("r"), required=True, help="JSON events array")
@click.option(
    "--mcp-url",
    metavar="URL",
    default=None,
    help="MCP URL of the server to send the resource key to (default: the credential's own URL)",
)
def ingest_batch(resource_id, api_key, file, mcp_url):
    """
    Ingest a batch of resource events from a JSON file.

    The file should contain a JSON array of event objects.

    The -k key goes to your account credential's server. When that server
    would come from a .kagura.json in the current directory, the command
    stops before sending: pass --mcp-url with the server's URL.

    \b
    Examples:
      kagura resource ingest-batch -r products -k KEY -f events.json
    """
    try:
        data = json.load(file)
    except json.JSONDecodeError as e:
        raise click.ClickException(f"Invalid JSON file: {_exc_message(e)}") from e

    if not isinstance(data, list):
        raise click.ClickException("JSON file must contain an array of events")

    events = [ResourceEventRequest(**e) for e in data]

    async def op(client: ResourceClient) -> str:
        result = await client.ingest_events(resource_id, api_key, events)
        return result.model_dump_json(indent=2)

    _run_resource_command(op, mcp_url=mcp_url, typed=_RESOURCE_KEY)


@resource.command(name="stats")
@click.option("--resource-id", "-r", required=True, help="Resource ID")
def resource_stats(resource_id):
    """
    Show resource impact statistics.

    \b
    Examples:
      kagura resource stats -r products
    """

    async def op(client: ResourceClient) -> str:
        result = await client.get_resource_impact(resource_id)
        return result.model_dump_json(indent=2)

    _run_resource_command(op)


@resource.command(name="list")
def resource_list():
    """
    List all resources in the workspace (owner only).

    \b
    Examples:
      kagura resource list
    """

    async def op(client: ResourceClient) -> str:
        result = await client.list_resources()
        return result.model_dump_json(indent=2)

    _run_resource_command(op)


@resource.command(name="indexer-status")
@click.option("--resource-id", "-r", required=True, help="Resource ID")
def resource_indexer_status(resource_id):
    """
    Show indexer state and recent ingest events for a resource.

    The ``state`` field is null when the indexer has never run for this
    resource (this is a normal 200 response, distinct from a 404).

    \b
    Examples:
      kagura resource indexer-status -r products
    """

    async def op(client: ResourceClient) -> str:
        result = await client.get_indexer_status(resource_id)
        return result.model_dump_json(indent=2)

    _run_resource_command(op)


@resource.command(name="events")
@click.argument("resource_id")
@click.option(
    "--limit", "-l", type=click.IntRange(1, 100), default=50, help="Events per page (1-100)"
)
@click.option("--cursor", "-c", help="Pagination cursor from a prior next_cursor")
@click.option("--op", type=click.Choice(["upsert", "delete"]), help="Filter by operation")
@click.option("--doc-id", help="Filter by document ID")
@click.option("--version", "-V", type=int, help="Filter by document version")
@click.option("--since", help="Only events at/after this ISO 8601 time (e.g. 2026-06-01T00:00:00Z)")
def resource_events(resource_id, limit, cursor, op, doc_id, version, since):
    """
    List ingested events for a resource (cursor-paginated).

    The response includes a ``next_cursor``; pass it back via --cursor to
    page forward (null on the last page).

    \b
    Examples:
      kagura resource events products
      kagura resource events products --op upsert --limit 20
      kagura resource events products --since 2026-06-01T00:00:00Z
      kagura resource events products --cursor "eyJ..."
    """
    parsed_since: datetime | None = None
    if since is not None:
        try:
            parsed_since = datetime.fromisoformat(since)
        except ValueError as e:
            raise click.ClickException(
                f"Invalid --since value (expected ISO 8601, e.g. 2026-06-01T00:00:00Z): "
                f"{_exc_message(e)}"
            ) from e

    async def op_fn(client: ResourceClient) -> str:
        result = await client.list_resource_events(
            resource_id,
            limit=limit,
            cursor=cursor,
            op=op,
            doc_id=doc_id,
            version=version,
            since=parsed_since,
        )
        return result.model_dump_json(indent=2)

    _run_resource_command(op_fn)


@resource.command(name="schema")
@click.option("--resource-id", "-r", required=True, help="Resource ID")
@click.option("--version", "-v", "schema_version", type=int, help="Schema version")
def resource_schema(resource_id, schema_version):
    """
    Show resource field definitions (schema).

    \b
    Examples:
      kagura resource schema -r products
      kagura resource schema -r products -v 2
    """

    async def op(client: ResourceClient) -> str:
        result = await client.get_resource_schema(resource_id, schema_version=schema_version)
        if result is None:
            return "No schema registered for this resource."
        return result.model_dump_json(indent=2)

    _run_resource_command(op)


# Printed to stderr when ``resource setup`` is given ``--summary``. The flag is
# still accepted so existing scripts keep working, but the server's
# ``setup_resource`` has no summary and never had one, so it is not sent (#273).
_SETUP_SUMMARY_IGNORED_NOTE = (
    "Note: --summary is ignored, since the server's setup_resource has no summary. "
    "Set it after setup with `kagura context update <context_id> --summary ...` "
    "(context owner only)."
)


@resource.command(name="setup")
@click.option("--resource-id", "-r", required=True, help="Resource identifier")
@click.option(
    "--name",
    "-n",
    help=(
        "Context name (default: the resource id; lowercase letters, digits, hyphens, "
        "underscores; max 100). Needed when a context of that name already exists"
    ),
)
@click.option(
    "--summary",
    "-s",
    help="Deprecated and ignored by the server; use `kagura context update` after setup",
)
@click.option("--description", "-d", help="Token description")
@click.option("--quota", "-q", type=click.IntRange(1, 10000), default=1000, help="Events/hour")
def resource_setup(resource_id, name, summary, description, quota):
    """
    One-shot resource setup: create context + set resource_id + create token.

    \b
    Examples:
      kagura resource setup -r products
      kagura resource setup -r products -n product-catalog
      kagura resource setup -r slack-messages -d "Slack sync" -q 5000
    """
    if summary is not None:
        click.echo(_SETUP_SUMMARY_IGNORED_NOTE, err=True)

    async def op(client: ResourceClient) -> str:
        token = await client.setup_resource(
            resource_id=resource_id,
            context_name=name,
            description=description,
            quota_events_per_hour=quota,
        )
        return token.model_dump_json(indent=2)

    _run_resource_command(op)


@resource.command(name="import")
@click.option("--resource-id", "-r", required=True, help="Resource ID")
@click.option("--api-key", "-k", required=True, help="Resource API key")
@click.option("--file", "-f", "input_file", type=click.File("r"), default="-")
@click.option(
    "--format", "fmt", type=click.Choice(["auto", "csv", "json", "jsonl"]), default="auto"
)
@click.option("--id-column", help="Column name to use as doc_id (default: row number)")
@click.option("--version", "-V", type=click.IntRange(1), default=1, help="Version (>=1)")
@click.option(
    "--verbose",
    "-v",
    count=True,
    help="Increase verbosity (repeatable: -v, -vv, -vvv).",
)
@click.option(
    "--progress",
    type=click.Choice(_PROGRESS_CHOICES, case_sensitive=False),
    default=None,
    help=(
        "Progress output format. Default: rich if -v given, none otherwise. "
        "Use json for AI agents / scripts."
    ),
)
@click.option(
    "--mcp-url",
    metavar="URL",
    default=None,
    help="MCP URL of the server to send the resource key to (default: the credential's own URL)",
)
def resource_import(
    resource_id, api_key, input_file, fmt, id_column, version, verbose, progress, mcp_url
):
    """
    Import data from CSV, JSON, or JSONL file.

    Auto-detects format from file extension, or specify --format.
    Each row/object becomes a resource event with op=upsert.

    The -k key goes to your account credential's server. When that server
    would come from a .kagura.json in the current directory, the command
    stops before sending: pass --mcp-url with the server's URL.

    \b
    Examples:
      kagura resource import -r products -k TOKEN -f products.csv
      kagura resource import -r products -k TOKEN -f data.jsonl
      cat items.json | kagura resource import -r products -k TOKEN --format json
    """
    import csv
    from io import StringIO

    # Detect format
    if fmt == "auto":
        name = getattr(input_file, "name", "")
        if name.endswith(".csv"):
            fmt = "csv"
        elif name.endswith(".jsonl"):
            fmt = "jsonl"
        elif name.endswith(".json"):
            fmt = "json"
        else:
            raise click.ClickException("Cannot detect format. Use --format csv|json|jsonl")

    # Parse input
    try:
        raw = input_file.read()
    except Exception as e:
        raise click.ClickException(f"Failed to read input: {_exc_message(e)}") from e

    rows: list[dict] = []
    if fmt == "csv":
        reader = csv.DictReader(StringIO(raw))
        rows = list(reader)
    elif fmt == "json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise click.ClickException(f"Invalid JSON: {_exc_message(e)}") from e
        if not isinstance(data, list):
            raise click.ClickException("JSON must be an array of objects")
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise click.ClickException(f"JSON item {i} is not an object: {type(item).__name__}")
        rows = data
    elif fmt == "jsonl":
        for line_num, line in enumerate(raw.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise click.ClickException(
                    f"Invalid JSONL at line {line_num}: {_exc_message(e)}"
                ) from e
            if not isinstance(obj, dict):
                raise click.ClickException(f"JSONL line {line_num} is not an object")
            rows.append(obj)

    if not rows:
        raise click.ClickException("No data found in input")

    # Build events. A bad row is a ClickException naming it, never a
    # pydantic traceback (#285).
    events = []
    for i, row in enumerate(rows):
        if id_column:
            if id_column not in row:
                raise click.ClickException(
                    f"Row {i + 1}: column '{id_column}' not found. Keys: {list(row.keys())}"
                )
            doc_id = str(row[id_column])
            if not 1 <= len(doc_id) <= 255:
                raise click.ClickException(
                    f"Row {i + 1}: doc_id from column '{id_column}' must be 1-255 "
                    f"characters, got {len(doc_id)}."
                )
        else:
            doc_id = str(i + 1)
        if None in row:
            # csv.DictReader files a row's cells past the header under None.
            raise click.ClickException(f"Row {i + 1}: more fields than the header has columns.")
        events.append(
            ResourceEventRequest(
                op="upsert",
                doc_id=doc_id,
                version=version,
                payload=row,
            )
        )

    logger = _resolve_progress_logger(verbose, progress)

    # Batch ingest (100 at a time). The CLI command is ONE user-facing
    # operation, so it must emit exactly one terminal event. ``ingest_events``
    # also has its own per-call terminal contract — calling it N times with
    # the same logger would produce N ``kind=success`` events and break the
    # "wait for the first success/error" reader contract. Resolution: pass
    # ``logger=None`` to the SDK (suppresses its terminal events), emit
    # per-batch progress here at the CLI level, and close with one terminal
    # event at the very end covering the whole import.
    async def op(client: ResourceClient) -> str:
        # Pre-flight announcement: keep stdout strictly machine-readable (the
        # JSON output below) by routing the human-readable count to stderr.
        # Suppress entirely when progress is silent (--progress=none, or no -v
        # and no --progress) so scripts piping stderr to /dev/null see nothing
        # unexpected; otherwise emit it as a structured "start" action through
        # the logger so the rich path stays consistent and json consumers get
        # a parseable event. Only here, once the client is built: from this
        # event on the stream ends with exactly one success or error (#285).
        if logger is not None:
            logger.action(
                "Importing events",
                f"{len(events)} event(s)",
                stage="import_start",
            )
        total_created = 0
        total_failed = 0
        all_errors: list[dict] = []
        batch_count = (len(events) + 99) // 100
        try:
            for i, start in enumerate(range(0, len(events), 100), 1):
                batch = events[start : start + 100]
                if logger is not None:
                    logger.action(
                        "Ingesting batch",
                        f"{i}/{batch_count} ({len(batch)} event(s))",
                        stage="import_batch",
                    )
                result = await client.ingest_events(resource_id, api_key, batch, logger=None)
                total_created += result.created_count
                total_failed += result.failed_count
                all_errors.extend(result.errors[:5])  # Keep first 5 errors per batch
        except BaseException as e:
            if logger is not None:
                logger.error(
                    f"Import failed: {_exc_message(e)}",
                    stage="complete",
                    detail={
                        "created_so_far": total_created,
                        "failed_so_far": total_failed,
                        "total_events": len(events),
                    },
                )
            raise
        output: dict = {"created": total_created, "failed": total_failed, "total": len(events)}
        if all_errors:
            output["errors"] = all_errors[:10]  # Show first 10 errors total
        if logger is not None:
            logger.success(
                "Import complete",
                stage="complete",
                detail={
                    "created": total_created,
                    "failed": total_failed,
                    "total": len(events),
                },
            )
        return json.dumps(output, indent=2, ensure_ascii=False)

    _run_resource_command(op, mcp_url=mcp_url, typed=_RESOURCE_KEY)


# =============================================================================
# Files (`kagura files ...`) — server v0.15.1+
# =============================================================================

# Sentinel for `kagura setup claude`-generated `.kagura.json` — means
# "fill in workspace_id from the credential source the resolver picks
# at runtime." Defined as a constant so the CLI, tests, and any future
# config writer share one source of truth and cannot drift.
_CONTEXT_ID_AUTO = "auto"


def _config_context_id(config: dict[str, Any]) -> str:
    """``.kagura.json``'s ``context_id``, stripped; a non-string reads as absent (#285)."""
    value = config.get("context_id")
    return value.strip() if isinstance(value, str) else ""


def _resolve_workspace_from_source(
    auth: _StaticAuth | _OAuthAuth,
    config: dict[str, Any],
    explicit_ctx: str | None,
    *,
    flag: str = "--context-id",
) -> str:
    """Resolve workspace_id from the SAME source as ``api_key`` (issue #115).

    An api_key is provisioned for one specific workspace; mixing one
    source's api_key with another source's workspace_id is never
    correct (best case: 403; worst case: silently writing to the wrong
    workspace). This function pairs the two so the resolver picks both
    from the same branch:

    1. ``--context-id <uuid>`` always wins — operator override.
    2. ``_OAuthAuth`` → ``workspace_id`` snapshot from the OAuth
       profile (i.e. what ``kagura auth login`` stored).
    3. ``_StaticAuth(source="config")`` → ``.kagura.json``'s
       ``context_id`` (skipping the :data:`_CONTEXT_ID_AUTO` sentinel).
    4. ``_StaticAuth(source="env" | "explicit")`` → error, because env
       / explicit api_keys carry no associated workspace source. The
       operator must pass ``--context-id``.

    Raises ``click.ClickException`` with an actionable message when no
    same-source workspace can be formed.
    """
    # 1. Explicit -c always wins, regardless of source. Normalize via .strip()
    #    so that whitespace-padded inputs (e.g. ``--context-id "  auto  "`` or
    #    a UUID with surrounding spaces) are treated consistently: the
    #    sentinel comparison ignores padding, and the returned value never
    #    carries spaces downstream to FilesClient's UUID validator.
    if explicit_ctx:
        stripped_ctx = explicit_ctx.strip()
        if stripped_ctx and stripped_ctx != _CONTEXT_ID_AUTO:
            return stripped_ctx

    # 2. OAuth path: workspace is a snapshot from the profile.
    if isinstance(auth, _OAuthAuth):
        if auth.workspace_id:
            return auth.workspace_id
        raise click.ClickException(
            "OAuth profile has no workspace bound. Re-run `kagura auth login` "
            f"or pass {flag} <uuid>."
        )

    # 3. Static api_key from .kagura.json → workspace must come from the
    #    same .kagura.json (context_id field, not the "auto" sentinel).
    if auth.source == "config":
        cfg_ctx = _config_context_id(config)
        if cfg_ctx and cfg_ctx != _CONTEXT_ID_AUTO:
            return cfg_ctx
        raise click.ClickException(
            '.kagura.json has api_key but context_id is missing or "auto". '
            "Set context_id to the workspace UUID bound to this api_key, "
            f"or pass {flag}. (Falling back to the OAuth profile would "
            "mix credential sources — see issue #115.)"
        )

    # 4. env / explicit api_key: no associated workspace source.
    raise click.ClickException(
        f"api_key from {_SOURCE_LABEL[auth.source]} has no associated workspace; "
        f"pass {flag} "
        "(mixing api_key and OAuth profile's workspace is not allowed — see issue #115)."
    )


def _bound_workspace_for_hint(auth: _StaticAuth | _OAuthAuth, config: dict[str, Any]) -> str | None:
    """The workspace BOUND to the api_key source — for 403 hint display only.

    Used by :func:`_run_files_command` to thread the right
    "source workspace" prefix into :class:`FilesClient` so a 403 can
    show ``api_key source: .kagura.json (workspace=<source-bound>)``
    next to the request's target workspace. Returns ``None`` when no
    workspace is bound to the source (env / explicit api_key) so the
    formatter renders ``<none>`` instead.

    OAuth callers receive their workspace hint via the resolver
    (``_OAuthAuth.workspace_id``); this helper only fills the
    ``_StaticAuth(source="config")`` case where the bound workspace
    lives in ``.kagura.json``'s ``context_id`` field.
    """
    if isinstance(auth, _StaticAuth) and auth.source == "config":
        cfg_ctx = _config_context_id(config)
        if cfg_ctx and cfg_ctx != _CONTEXT_ID_AUTO:
            return cfg_ctx
    return None


def _run_files_command(
    operation: Callable[[FilesClient, str], Awaitable[Any]],
    context_id: str | None,
    *,
    needs_context: bool = True,
) -> None:
    """Execute a FilesClient operation with standard boilerplate.

    Resolves credentials via :func:`_resolve_auth` (the canonical SDK
    chain ``env > OAuth profile > .kagura.json``). When
    ``needs_context=True`` (the default), workspace_id is resolved
    from the same source via :func:`_resolve_workspace_from_source`.
    When ``needs_context=False`` (file-id-based operations like
    ``download-url`` / ``delete``) only the client is built; ``ctx_id``
    is the empty string and operations must ignore it.
    """
    try:
        config = load_config()
        # No explicit URL — let the resolver pair each credential source
        # with its own URL. Forwarding ``config.get("mcp_url")`` would send
        # KAGURA_API_KEY or an OAuth profile's token to the file's URL
        # (see PR #119 review).
        auth = _resolve_config_auth(config)
        _echo_unused_config_url(config, auth)

        ctx_id = ""
        if needs_context:
            ctx_id = _resolve_workspace_from_source(auth, config, context_id)
            client = FilesClient._from_resolved_auth(
                auth, workspace_id_hint=_bound_workspace_for_hint(auth, config)
            )
        else:
            client = FilesClient._from_resolved_auth(auth)

        async def _run() -> Any:
            async with client:
                return await operation(client, ctx_id)

        result = asyncio.run(_run())
        if result is not None:
            click.echo(result)
    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(_cli_error_message(e)) from e


@main.group()
def files():
    """Upload, list, and manage files in Kagura Memory Cloud."""
    pass


async def _remember_file_object(
    ctx: str,
    path: Path,
    file_obj: FileObject,
    summary: str | None,
    memory_type: str,
    importance: float,
    tags: str | None,
) -> dict[str, Any]:
    """Create a summary memory linked to an uploaded file_object.

    The memory carries ``source_uri``/``source_type`` provenance plus a
    ``details.file_id`` back-reference — the same mechanism ``kagura ingest``
    uses so callers can resolve memory → original bytes. No LLM is invoked;
    the summary defaults to the filename, which keeps this path usable for
    binaries and in environments without LLM credentials.

    ``KaguraClient()`` is constructed with no arguments on purpose: it then
    runs the exact same ``_resolve_auth`` chain (env > OAuth profile >
    .kagura.json) that ``_run_files_command`` used for the upload, so the
    memory write shares the identity that owns the resolved workspace ``ctx``.
    Passing config-derived ``api_key``/``mcp_url`` would force the "explicit"
    branch and could diverge from the upload's source for users with
    credentials in more than one place (cross-workspace 403).
    """
    client = KaguraClient()
    content = (
        f"Uploaded file `{file_obj.filename}` "
        f"({file_obj.size_bytes} bytes, {file_obj.content_type}). "
        f"Stored as file_object {file_obj.id}."
    )
    async with client:
        result = await client.remember(
            context_id=ctx,
            summary=summary or f"File: {file_obj.filename}",
            content=content,
            type=memory_type,
            importance=importance,
            tags=_parse_tags(tags),
            source_uri=path.resolve().as_uri(),
            source_type="file",
            details={
                "file_id": file_obj.id,
                "sha256": file_obj.sha256,
                "size_bytes": file_obj.size_bytes,
                "content_type": file_obj.content_type,
            },
        )
    # remember() now raises KaguraError/KaguraNotFoundError on MCP domain
    # errors (issue #180). A successful response can still in principle lack
    # memory_id; treat that as a failure so the caller's handler can surface
    # the file_id and exit non-zero instead of printing an incomplete payload
    # as success.
    if not isinstance(result, dict) or not result.get("memory_id"):
        raise KaguraError(f"memory write reported an error: {result}")
    return result


class _HeldSuccessLogger(VerboseLogger):
    """A :class:`VerboseLogger` that holds its ``success`` event until :meth:`release`.

    Every other event goes out as the wrapped logger would send it.
    """

    def __init__(self, inner: VerboseLogger) -> None:
        super().__init__(inner.level, inner._console, output_format=inner.output_format)
        self._held: tuple[str, str | None, dict[str, Any] | None] | None = None

    def success(
        self, message: str, *, stage: str | None = None, detail: dict[str, Any] | None = None
    ) -> None:
        self._held = (message, stage, detail)

    def release(self) -> None:
        """Send the held ``success`` event, if there is one."""
        if self._held is not None:
            message, stage, detail = self._held
            super().success(message, stage=stage, detail=detail)


@files.command(name="upload")
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--context-id", "-c", help="Target context (workspace) UUID")
@click.option("--content-type", "-t", help="MIME type override (default: sniffed)")
@click.option(
    "--binding-context-id",
    "binding_context_id",
    default=None,
    help=(
        "Optional owning context UUID to bind the file to for access control "
        "(server v0.41.0+). Distinct from --context-id (the workspace). Must be a "
        "write-accessible context within the workspace. Omit for a workspace-scoped file."
    ),
)
@click.option(
    "--remember",
    is_flag=True,
    default=False,
    help="Also create a summary memory linked to the uploaded file_object (no LLM).",
)
@click.option(
    "--summary",
    default=None,
    help="Summary for the --remember memory (default: derived from filename).",
)
@click.option(
    "--type",
    "memory_type",
    default="note",
    show_default=True,
    help="Memory type for the --remember memory.",
)
@click.option(
    "--importance",
    type=_FloatRange(0.0, 1.0),
    default=0.5,
    show_default=True,
    help="Importance 0.0-1.0 for the --remember memory.",
)
@click.option("--tags", default=None, help="Comma-separated tags for the --remember memory.")
@click.option(
    "--verbose",
    "-v",
    count=True,
    help="Increase verbosity (repeatable: -v, -vv, -vvv).",
)
@click.option(
    "--progress",
    type=click.Choice(_PROGRESS_CHOICES, case_sensitive=False),
    default=None,
    help=(
        "Progress output format. Default: rich if -v given, none otherwise. "
        "Use json for AI agents / scripts."
    ),
)
def files_upload(
    path: Path,
    context_id: str | None,
    content_type: str | None,
    binding_context_id: str | None,
    remember: bool,
    summary: str | None,
    memory_type: str,
    importance: float,
    tags: str | None,
    verbose: int,
    progress: str | None,
):
    """
    Upload a file to Kagura Memory Cloud.

    With --remember, also creates one summary memory linked to the
    file_object (provenance + details.file_id back-reference), without
    invoking an LLM — works for binaries and keyless environments. For
    LLM-extracted section memories use `kagura ingest` instead.

    \b
    Examples:
      kagura files upload ./report.pdf --context-id ctx-uuid
      kagura files upload ./diagram.png --remember --tags "design,arch"
    """
    # Fail loud rather than silently drop memory-only flags passed without
    # --remember (the None-default flags are the ones that signal clear intent).
    if not remember and (summary is not None or tags is not None):
        raise click.UsageError("--summary and --tags require --remember.")

    logger = _resolve_progress_logger(verbose, progress)
    # With --remember the upload is not the whole command: its success is
    # held until the memory is written, so a stream that ends in success
    # never belongs to a command that failed (#285).
    upload_logger = _HeldSuccessLogger(logger) if remember and logger is not None else logger

    async def op(client: FilesClient, ctx: str) -> str:
        file_obj = await client.upload(
            context_id=ctx,
            source=path,
            content_type=content_type,
            binding_context_id=binding_context_id,
            logger=upload_logger,
        )
        if not remember:
            return file_obj.model_dump_json(indent=2)
        try:
            memory = await _remember_file_object(
                ctx, path, file_obj, summary, memory_type, importance, tags
            )
        except BaseException as e:  # Ctrl-C too: the stream still ends in an error
            # The upload already succeeded — surface the file_id so the user
            # knows the file_object exists and does not re-upload a duplicate.
            message = (
                f"File uploaded (file_id={file_obj.id}), but creating the linked "
                f"memory failed: {_exc_message(e)}. The file_object is stored; "
                f"retry the memory write separately or reference it by file_id."
            )
            if logger is not None:
                logger.error(
                    message,
                    stage="complete",
                    detail={
                        "reserved_file_id": file_obj.id,
                        "uploaded": True,
                        "confirm_started": True,
                        "confirmed": True,
                    },
                )
            if not isinstance(e, Exception):
                raise
            raise click.ClickException(_cli_error_message(e, message)) from e
        if isinstance(upload_logger, _HeldSuccessLogger):
            upload_logger.release()
        return json.dumps(
            {"file": file_obj.model_dump(mode="json"), "memory": memory},
            indent=2,
            ensure_ascii=False,
        )

    _run_files_command(op, context_id)


@files.command(name="download-url")
@click.argument("file_id")
@click.option("--context-id", "-c", help="Context (workspace) UUID the file belongs to")
def files_download_url(file_id: str, context_id: str | None):
    """
    Print a short-lived presigned GET URL for a file.

    The owning context (workspace) is required (server v0.41.0): pass
    ``--context-id`` or set it in your OAuth profile / .kagura.json.

    \b
    Example:
      kagura files download-url <file_id> -c <context-id>
    """

    async def op(client: FilesClient, ctx: str) -> str:
        return await client.download_url(file_id, context_id=ctx)

    _run_files_command(op, context_id)


@files.command(name="delete")
@click.argument("file_id")
@click.option("--context-id", "-c", help="Context (workspace) UUID the file belongs to")
def files_delete(file_id: str, context_id: str | None):
    """
    Soft-delete a file by id.

    The owning context (workspace) is required (server v0.41.0): pass
    ``--context-id`` or set it in your OAuth profile / .kagura.json.

    \b
    Example:
      kagura files delete <file_id> -c <context-id>
    """

    async def op(client: FilesClient, ctx: str) -> str:
        await client.delete(file_id, context_id=ctx)
        return f"Deleted {file_id}"

    _run_files_command(op, context_id)


@files.command(name="list")
@click.option("--context-id", "-c", help="Context (workspace) UUID to list")
@click.option(
    "--limit",
    "-l",
    type=click.IntRange(1, 500),
    default=50,
    help="Max results (1-500)",
)
@click.option("--cursor", help="Forward-compat cursor (server v0.16+)")
def files_list(context_id: str | None, limit: int, cursor: str | None):
    """
    List uploaded files in a context, newest first.

    \b
    Example:
      kagura files list --context-id ctx-uuid
    """

    async def op(client: FilesClient, ctx: str) -> str:
        result = await client.list(context_id=ctx, limit=limit, cursor=cursor)
        return result.model_dump_json(indent=2)

    _run_files_command(op, context_id)


# ---------------------------------------------------------------------------
# Workspace member / invitation management (#225, server v0.42.0+)
# ---------------------------------------------------------------------------


def _run_workspace_command(
    operation: Callable[[WorkspaceClient, str], Awaitable[Any]],
    workspace_id: str | None,
    *,
    confirm: Callable[[str], None] | None = None,
) -> None:
    """Execute a WorkspaceClient operation with standard boilerplate.

    Resolves credentials via the canonical SDK chain and pairs the target
    workspace with the SAME credential source (issue #115) unless the
    operator overrides it with ``--workspace``. These endpoints require
    the workspace OWNER's static API key (server v0.42.0): an OAuth
    profile still resolves and connects, but the server rejects it with
    an actionable 403 — better than failing client-side, since the same
    message channel also covers the deployment kill-switch case.

    ``confirm`` runs AFTER workspace resolution with the resolved UUID and
    before any network call — destructive commands prompt against the
    workspace that will actually be targeted, not the raw flag value
    (and outside the event loop; python.md "never block it").
    """
    if workspace_id is not None:
        stripped_ws = workspace_id.strip()
        if not stripped_ws or stripped_ws == _CONTEXT_ID_AUTO:
            # An empty/"auto" override would be silently swallowed by the
            # resolver's truthiness check and fall back to the credential
            # source's workspace — fatal on destructive commands run with
            # --yes (e.g. --workspace "$WS" with $WS unset in a script).
            raise click.ClickException(
                "--workspace was provided but empty (or 'auto') — refusing to "
                "fall back to the credential source's workspace. Pass the "
                "target workspace UUID."
            )
    try:
        config = load_config()
        auth = _resolve_config_auth(config)
        _echo_unused_config_url(config, auth)
        ws_id = _resolve_workspace_from_source(auth, config, workspace_id, flag="--workspace")
        # Checked before the prompt, so nobody confirms against an id that
        # was never valid (#285).
        ws_id = normalize_uuid(ws_id, label="workspace_id")
        if confirm is not None:
            confirm(ws_id)
        client = WorkspaceClient._from_resolved_auth(
            auth, workspace_id_hint=_bound_workspace_for_hint(auth, config)
        )

        async def _run() -> Any:
            async with client:
                return await operation(client, ws_id)

        result = asyncio.run(_run())
        if result is not None:
            click.echo(result)
    except (click.ClickException, click.Abort):
        raise
    except Exception as e:
        raise click.ClickException(_cli_error_message(e)) from e


_WORKSPACE_OPT_HELP = "Workspace UUID (default: the credential source's workspace)"


def _user_id_param(_ctx: click.Context, _param: click.Parameter, value: str) -> str:
    """Refuse a user id :func:`path_segment` refuses, before anything runs (#285)."""
    try:
        path_segment(value, label="user id")
    except ValueError:
        raise click.BadParameter(f"{value!r} is not a valid user id.") from None
    return value


def _context_uuids_param(
    _ctx: click.Context, _param: click.Parameter, value: tuple[str, ...]
) -> tuple[str, ...]:
    """``--context`` values as canonical UUIDs, checked locally on every server.

    memory-cloud answers a non-UUID context id with 422 ``VAL-001`` since
    v0.80.0 (#1693) and failed on it before (#285).
    """
    canonical = []
    for c in value:
        try:
            canonical.append(normalize_uuid(c, label="--context"))
        except ValueError:
            raise click.BadParameter(f"{c!r} is not a valid context UUID.") from None
    return tuple(canonical)


@main.group()
def workspace():
    """Workspaces: list yours (no owner key needed), and administer members and
    invitations (owner API key required, server v0.42.0+)."""
    pass


def _display_width(text: str) -> int:
    """Terminal columns of ``text``: East Asian wide / fullwidth characters take two."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad_display(text: str, width: int) -> str:
    """``text`` padded with spaces to ``width`` terminal columns (never cut)."""
    return text + " " * max(0, width - _display_width(text))


def _workspaces_table(result: dict[str, Any]) -> str:
    """The ``kagura workspace list`` table: one row per workspace, the reason when unusable.

    The NAME column is as wide as the longest name in terminal columns (at
    least the header), so no name is cut and CJK names stay aligned.
    """
    workspaces = result.get("workspaces", [])
    names = [str(ws.get("name", "")) for ws in workspaces]
    name_width = max([_display_width("NAME"), *(_display_width(n) for n in names)])
    lines = [f"{'ID':<36} {_pad_display('NAME', name_width)} {'ROLE':<7} {'CURRENT':<7} USABLE"]
    for ws, name in zip(workspaces, names, strict=True):
        usable = "yes" if ws.get("usable") else "no"
        if ws.get("reason"):
            usable += f" ({ws['reason']})"
        current = "yes" if ws.get("current") else "-"
        lines.append(
            f"{ws.get('id', ''):<36} {_pad_display(name, name_width)} {ws.get('role', ''):<7} "
            f"{current:<7} {usable}"
        )
    return "\n".join(lines)


@workspace.command(name="list")
@click.option("--json", "as_json", is_flag=True, default=False, help="Raw JSON output")
def workspace_list(as_json: bool) -> None:
    """
    List the workspaces your account is a member of (memory-cloud 0.177.0+).

    Calls the MCP tool list_workspaces with the configured credential (no
    owner key needed): your role in each, the connection's workspace
    (CURRENT), and whether 'kagura context list --workspace-id ID' can list
    it now (USABLE, with the reason when not). A workspace-scoped API key
    sees only its own workspace.

    \b
    Examples:
      kagura workspace list
      kagura workspace list --json
    """

    async def op(client: KaguraClient, _: str) -> dict[str, Any]:
        return (await client.list_workspaces()).model_dump(mode="json")

    _run_client_command(
        op,
        context_id=None,
        needs_context=False,
        render=None if as_json else _workspaces_table,
    )


@workspace.group()
def member():
    """Manage workspace members.

    Requires the workspace OWNER's static API key — OAuth tokens are
    rejected by the server on this surface.
    """
    pass


@member.command(name="list")
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
@click.option("--json", "as_json", is_flag=True, default=False, help="Raw JSON output")
def member_list(workspace_id: str | None, as_json: bool):
    """
    List workspace members with role, email, and join date.

    \b
    Example:
      kagura workspace member list -w <workspace-uuid>
    """

    async def op(client: WorkspaceClient, ws: str) -> str:
        members = await client.list_members(ws)
        if as_json:
            return json.dumps(
                [m.model_dump(mode="json") for m in members], indent=2, ensure_ascii=False
            )
        lines = [f"{'USER':<28} {'ROLE':<8} {'EMAIL':<30} JOINED"]
        for m in members:
            joined = m.joined_at.date().isoformat() if m.joined_at else "-"
            lines.append(f"{m.user_id:<28} {m.role:<8} {m.user_email or '-':<30} {joined}")
        return "\n".join(lines)

    _run_workspace_command(op, workspace_id)


@member.command(name="add")
@click.argument("user_id", callback=_user_id_param)
@click.option(
    "--role",
    type=click.Choice(["member", "admin", "viewer"]),
    required=True,
    help="Role for the new member (owner cannot be assigned programmatically)",
)
@click.option(
    "--context",
    "contexts",
    multiple=True,
    callback=_context_uuids_param,
    help="Grant this context (repeatable).",
)
@click.option("--no-contexts", is_flag=True, help="Grant no context access.")
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def member_add(
    user_id: str, role: str, workspace_id: str | None, contexts: tuple[str, ...], no_contexts: bool
):
    """
    Add an ALREADY-REGISTERED user to the workspace by user id.

    The server does not validate that USER_ID exists (v0.42.0) — a typo
    creates a dangling membership row. Prefer
    `kagura workspace invite create <email>` for onboarding.

    On memory-cloud v0.144.0+ use --context or --no-contexts to set access.
    Omit both to use the role default.

    \b
    Example:
      kagura workspace member add google_1234 --role member
    """

    if contexts and no_contexts:
        raise click.UsageError("Choose --context or --no-contexts.")

    async def op(client: WorkspaceClient, ws: str) -> str:
        options = {"allowed_context_ids": list(contexts)} if contexts or no_contexts else {}
        m = await client.add_member(ws, user_id, role=role, **options)
        return f"Added {m.user_id} as {m.role}"

    _run_workspace_command(op, workspace_id)


@member.command(name="get-context-access")
@click.argument("user_id", callback=_user_id_param)
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def member_get_context_access(user_id: str, workspace_id: str | None):
    """Print the member's access list and assignable contexts as JSON."""

    async def op(client: WorkspaceClient, ws: str) -> str:
        return (await client.get_member_context_access(ws, user_id)).model_dump_json(indent=2)

    _run_workspace_command(op, workspace_id)


@member.command(name="set-context-access")
@click.argument("user_id", callback=_user_id_param)
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
@click.option(
    "--context",
    "contexts",
    multiple=True,
    callback=_context_uuids_param,
    help="Grant this context (repeatable).",
)
@click.option("--no-contexts", is_flag=True, help="Grant no context access.")
@click.option("--role-default", is_flag=True, help="Clear the list and restore role defaults.")
def member_set_context_access(
    user_id: str,
    workspace_id: str | None,
    contexts: tuple[str, ...],
    no_contexts: bool,
    role_default: bool,
):
    """Replace the member's access list and print the result as JSON."""
    if sum((bool(contexts), no_contexts, role_default)) != 1:
        raise click.UsageError("Choose one of --context, --no-contexts, or --role-default.")

    async def op(client: WorkspaceClient, ws: str) -> str:
        ids = None if role_default else list(contexts)
        return (await client.set_member_context_access(ws, user_id, ids)).model_dump_json(indent=2)

    _run_workspace_command(op, workspace_id)


@context.command(name="add-member")
@click.argument("context_id", type=click.UUID)
@click.argument("user_id", callback=_user_id_param)
@click.option("--role", required=True, type=click.Choice(["owner", "editor", "viewer"]))
@click.option("--extend-access-list/--no-extend-access-list", default=None)
@click.option("--server", required=True, help="Origin of the signed-in web session.")
def context_add_member(
    context_id, user_id: str, role: str, extend_access_list: bool | None, server: str
):
    """Add a shared-context member with a signed-in web session. Prints JSON."""
    cookie = os.environ.get("KAGURA_SESSION_COOKIE") or click.prompt(
        "kagura_session", hide_input=True
    )

    async def run() -> str:
        async with WorkspaceClient.from_web_session(
            base_url=server, session_cookie=cookie
        ) as client:
            row = await client.add_context_member(
                str(context_id), user_id, role, extend_access_list=extend_access_list
            )
            return row.model_dump_json(indent=2)

    try:
        click.echo(asyncio.run(run()))
    except KaguraError as e:
        raise click.ClickException(_cli_error_message(e)) from e
    except ValueError as e:
        raise click.ClickException(str(e)) from e


@member.command(name="set-role")
@click.argument("user_id", callback=_user_id_param)
@click.option(
    "--role",
    type=click.Choice(["member", "admin", "viewer"]),
    required=True,
    help="New role (owner changes go through the ownership transfer flow)",
)
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def member_set_role(user_id: str, role: str, workspace_id: str | None):
    """
    Change a member's role.

    \b
    Example:
      kagura workspace member set-role google_1234 --role admin
    """

    async def op(client: WorkspaceClient, ws: str) -> str:
        m = await client.update_member_role(ws, user_id, role=role)
        return f"{m.user_id} is now {m.role}"

    _run_workspace_command(op, workspace_id)


@member.command(name="remove")
@click.argument("user_id", callback=_user_id_param)
@click.option("--yes", "-y", is_flag=True, default=False, help="Skip confirmation")
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def member_remove(user_id: str, yes: bool, workspace_id: str | None):
    """
    Remove a member from the workspace.

    Prompts for confirmation unless --yes is passed.

    \b
    Example:
      kagura workspace member remove google_1234 --yes
    """

    async def op(client: WorkspaceClient, ws: str) -> str:
        await client.remove_member(ws, user_id)
        return f"Removed {user_id}"

    def confirm(ws: str) -> None:
        # Prompt names the RESOLVED workspace UUID, not the raw flag value.
        click.confirm(f"Remove {user_id} from workspace {ws}?", abort=True)

    _run_workspace_command(op, workspace_id, confirm=None if yes else confirm)


@workspace.group()
def invite():
    """Manage workspace invitations.

    Requires the workspace OWNER's static API key — OAuth tokens are
    rejected by the server on this surface.
    """
    pass


@invite.command(name="create")
@click.argument("email")
@click.option(
    "--role",
    type=click.Choice(["member", "admin", "viewer"]),
    default="member",
    show_default=True,
    help="Role granted on accept (owner invitations are not supported)",
)
@click.option(
    "--context",
    "-c",
    "context_ids",
    multiple=True,
    callback=_context_uuids_param,
    help="Context UUID the invitee may access (repeatable; required for member/viewer)",
)
@click.option(
    "--expires-days",
    type=click.Choice(["7", "30", "90", "365"]),
    default=None,
    help="Expiry preset (server accepts only these; omit = never expires)",
)
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def invite_create(
    email: str,
    role: str,
    context_ids: tuple[str, ...],
    expires_days: str | None,
    workspace_id: str | None,
):
    """
    Invite a not-yet-registered user by EMAIL.

    The invitation URL is printed ONCE — it is a join credential and is
    never shown again (invite list returns metadata only).

    \b
    Example:
      kagura workspace invite create new@example.com --role member -c <context-uuid>
    """

    if role in ("member", "viewer") and not context_ids:
        # Fail here with the CLI flag's real name; the SDK-level guard would
        # surface "allowed_context_ids", which is not a flag on this command.
        raise click.UsageError(
            f"--role {role} requires at least one --context/-c <uuid> "
            "(the invitee's context grant)."
        )

    async def op(client: WorkspaceClient, ws: str) -> str:
        inv = await client.create_invitation(
            ws,
            email,
            role=role,
            allowed_context_ids=list(context_ids) or None,
            expires_in_days=int(expires_days) if expires_days else None,
        )
        click.echo(
            "⚠ The invitation URL below is shown once — treat it as a join credential.",
            err=True,
        )
        expires = inv.expires_at.date().isoformat() if inv.expires_at else "never"
        return (
            f"Invitation {inv.id} → {inv.email or '-'} (role={inv.role}, expires={expires})\n"
            f"{inv.invitation_url or inv.token or '(no url returned)'}"
        )

    _run_workspace_command(op, workspace_id)


def _id_column_width(ids: Iterable[int | str]) -> int:
    """Width of a table's ID column: 6 as before, wider for string ids (#1008)."""
    return max([6, *(len(str(i)) for i in ids)])


@invite.command(name="list")
@click.option("--include-accepted", is_flag=True, default=False, help="Include accepted rows")
@click.option("--json", "as_json", is_flag=True, default=False, help="Raw JSON output")
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def invite_list(include_accepted: bool, as_json: bool, workspace_id: str | None):
    """
    List invitations (pending by default).

    Tokens/URLs are never shown here — the server nulls them for API-key
    callers, and the JSON output drops the fields entirely.

    \b
    Example:
      kagura workspace invite list
    """

    async def op(client: WorkspaceClient, ws: str) -> str:
        invs = await client.list_invitations(ws, include_accepted=include_accepted)
        if as_json:
            return json.dumps(
                [i.model_dump(mode="json", exclude={"token", "invitation_url"}) for i in invs],
                indent=2,
                ensure_ascii=False,
            )
        w = _id_column_width(i.id for i in invs)
        lines = [f"{'ID':<{w}} {'EMAIL':<30} {'ROLE':<8} {'STATE':<9} EXPIRES"]
        for i in invs:
            state = "accepted" if i.is_accepted else ("expired" if i.is_expired else "pending")
            expires = i.expires_at.date().isoformat() if i.expires_at else "never"
            lines.append(f"{i.id!s:<{w}} {i.email or '-':<30} {i.role:<8} {state:<9} {expires}")
        return "\n".join(lines)

    _run_workspace_command(op, workspace_id)


@invite.command(name="revoke")
@click.argument("invitation_id")
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def invite_revoke(invitation_id: str, workspace_id: str | None):
    """
    Revoke a pending invitation by its id (see `invite list`).

    \b
    Example:
      kagura workspace invite revoke winv_0123456789abcdefABCDEF
    """

    async def op(client: WorkspaceClient, ws: str) -> str:
        await client.revoke_invitation(ws, invitation_id)
        return f"Revoked invitation {invitation_id}"

    _run_workspace_command(op, workspace_id)


# ---------------------------------------------------------------------------
# Owner-provisioned member API keys (#201, server v0.42.0+)
# ---------------------------------------------------------------------------


@click.command(name="create-key")
@click.option(
    "--user",
    "-u",
    "user_id",
    required=True,
    callback=_user_id_param,
    help="Target member's user id (must hold member/viewer role; not yourself)",
)
@click.option("--name", "-n", "key_name", required=True, help="Key name (unique per workspace)")
@click.option(
    "--expires-days",
    type=click.IntRange(1, 3650),
    required=True,
    help="Key lifetime in days (required — never-expiring provisioned keys are not allowed)",
)
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def auth_create_key(user_id: str, key_name: str, expires_days: int, workspace_id: str | None):
    """
    Mint an API key for another workspace member (owner API key required).

    The key is printed ONCE and never persisted — save it immediately.
    Owner-provisioned keys are privilege-downgrade provisioning for
    member/viewer service identities: the server rejects self-targets
    and owner/admin targets. For your own key, use the web dashboard.

    \b
    Example:
      kagura auth create-key --user google_1234 --name ci-bot --expires-days 90
    """

    async def op(client: WorkspaceClient, ws: str) -> str:
        key = await client.mint_member_key(ws, user_id, key_name, expires_days)
        click.echo("⚠ Save this key now — it cannot be shown again.", err=True)
        expires = key.expires_at.date().isoformat() if key.expires_at else "never"
        return (
            f"Key {key.id} '{key.name}' for {user_id} "
            f"(prefix={key.key_prefix}, expires={expires})\n"
            f"{key.plaintext_key or '(no plaintext returned)'}"
        )

    _run_workspace_command(op, workspace_id)


@click.command(name="list-keys")
@click.option(
    "--user",
    "-u",
    "user_id",
    required=True,
    callback=_user_id_param,
    help="Target member's user id",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Raw JSON output")
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def auth_list_keys(user_id: str, as_json: bool, workspace_id: str | None):
    """
    List a member's API keys — metadata only, never the plaintext.

    \b
    Example:
      kagura auth list-keys --user google_1234
    """

    async def op(client: WorkspaceClient, ws: str) -> str:
        keys = await client.list_member_keys(ws, user_id)
        if as_json:
            return json.dumps(
                [k.model_dump(mode="json", exclude={"plaintext_key"}) for k in keys],
                indent=2,
                ensure_ascii=False,
            )
        w = _id_column_width(k.id for k in keys)
        lines = [f"{'ID':<{w}} {'NAME':<24} {'PREFIX':<18} {'CREATED':<12} {'EXPIRES':<12} REVOKED"]
        for k in keys:
            created = k.created_at.date().isoformat() if k.created_at else "-"
            expires = k.expires_at.date().isoformat() if k.expires_at else "never"
            revoked = k.revoked_at.date().isoformat() if k.revoked_at else "-"
            lines.append(
                f"{k.id!s:<{w}} {k.name:<24} {k.key_prefix:<18} "
                f"{created:<12} {expires:<12} {revoked}"
            )
        return "\n".join(lines)

    _run_workspace_command(op, workspace_id)


@click.command(name="revoke-key")
@click.argument("key_id")
@click.option(
    "--user",
    "-u",
    "user_id",
    required=True,
    callback=_user_id_param,
    help="The member the key belongs to",
)
@click.option("--yes", "-y", is_flag=True, default=False, help="Skip confirmation")
@click.option("--workspace", "-w", "workspace_id", help=_WORKSPACE_OPT_HELP)
def auth_revoke_key(key_id: str, user_id: str, yes: bool, workspace_id: str | None):
    """
    Revoke a member's API key by its id (see `list-keys`).

    Server-side this is a soft revoke — the row is kept for audit.

    \b
    Example:
      kagura auth revoke-key akey_0123456789abcdefABCDEF --user google_1234 --yes
    """

    async def op(client: WorkspaceClient, ws: str) -> str:
        await client.revoke_member_key(ws, user_id, key_id)
        return f"Revoked key {key_id} of {user_id}"

    def confirm(ws: str) -> None:
        # Prompt names the RESOLVED workspace UUID, not the raw flag value.
        click.confirm(f"Revoke key {key_id} of {user_id} in workspace {ws}?", abort=True)

    _run_workspace_command(op, workspace_id, confirm=None if yes else confirm)


# `kagura auth` lives in auth/cli.py; these owner-provisioning commands are
# defined here because they ride the workspace-command plumbing
# (_run_workspace_command / WorkspaceClient) — attaching avoids a circular
# import between auth/cli.py and this module.
_auth_group.add_command(auth_create_key)
_auth_group.add_command(auth_list_keys)
_auth_group.add_command(auth_revoke_key)


if __name__ == "__main__":  # pragma: no cover
    main()
