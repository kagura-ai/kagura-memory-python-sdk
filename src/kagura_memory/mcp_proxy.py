"""``kagura-mcp`` — refresh-aware stdio MCP proxy for Claude Code.

Claude Code's MCP client reads ``.mcp.json`` once at startup and replays the
configured ``Authorization`` header forever — it never refreshes. Baking a
short-lived OAuth ``access_token`` into ``.mcp.json`` therefore 401s silently
after ``expires_at``. This module is the fix: a stdio-mode MCP server that
Claude Code spawns as a child process, which owns ``~/.kagura/credentials.json``
and forwards every MCP request to memory-cloud's HTTP ``/mcp`` endpoint with an
always-fresh bearer token.

Design (see issue #101, gate1 review):

- **Transparent JSON-RPC bridge, not a tool-registering server.** Claude Code
  speaks newline-delimited JSON-RPC on stdin/stdout; we forward each message
  verbatim to the upstream HTTP endpoint and write the upstream response back.
  This is a thin pump rather than the ``mcp`` SDK's tool-registration server
  API, which keeps ``tools/list`` / ``tools/call`` / future methods working
  without enumerating them here.
- **Auth via the existing :class:`KaguraOAuth`** httpx.Auth — it injects a
  fresh token per request and refreshes within the skew window through the
  shared in-process lock. On an upstream ``401`` (token rotated/revoked
  out-of-band, outside the skew window) we force one refresh + retry; if the
  refresh itself fails we return an actionable MCP error pointing at
  ``kagura auth login``.
- **mcp_url comes from the profile** (or ``--server``) explicitly — never from
  ``KAGURA_MCP_URL`` or a ``.kagura.json`` ``mcp_url``: the profile's token
  goes only to the URL it was logged in against or the one passed on the
  command line. ``--guardrails``,
  ``--tool-profile``, ``--add-tools``, ``--context`` and ``--notices`` set
  memory-cloud's ``?guardrails=`` / ``?profile=`` / ``?add_tools=`` /
  ``?context=`` / ``?notices=`` on it at run time (issues #258, #300, #342),
  so the profile's URL never has to be copied into ``--server`` to carry a
  query.
- **The proxy can name the session** (issue #300). Claude Code talks stdio, so
  there is no incoming HTTP header to pass on: ``--session-id`` (or
  ``KAGURA_MCP_SESSION_ID``) is sent as memory-cloud's ``Kagura-Session-Id``
  header on every upstream request (v0.114.0+, memory-cloud#2122). A
  ``params._meta["ai.kagura/sessionId"]`` in a message is forwarded untouched
  and wins over the header for that call.
- **The proxy owns the upstream session** (issue #252). When an upstream
  drops the MCP session it answers the next request with ``404`` (MCP
  Streamable HTTP), and Claude Code, which only talks stdio to us, can neither
  see that nor re-initialize. On that ``404`` we replay the downstream's own
  cached ``initialize`` and retry the message once, mirroring the one-shot
  ``401`` refresh. (memory-cloud re-adopts a session id it minted after an
  idle cleanup or a restart, and since v0.82.0 answers ``404`` for any other
  unknown id or an ended one; see ``mcp_session_expired``.)
- **Upstream JSON-RPC errors pass through.** A non-2xx whose body is a
  JSON-RPC ``error`` (``-32600``, ``-32022`` …) is forwarded with its own
  code/message/data rather than flattened into ``-32000``. Only the ``401``
  and the ``403`` ``insufficient_scope`` (the proxy's re-login message) and a
  failed ``initialize`` replay (the
  proxy's own ``-32000``, since the error is not about the message being
  answered) are reported by the proxy itself.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from ._http import (
    SDK_VERSION,
    ErrorBody,
    insufficient_scope_error,
    mcp_session_expired,
    mcp_session_header,
    mcp_url_has_tools_allowlist,
    mcp_url_with_query,
    normalize_add_tools,
    normalize_guardrails,
    normalize_notices,
    normalize_tool_profile,
    normalize_uuid,
    validate_https_url,
)
from .auth.credentials import KaguraOAuth, get_shared_state

_PROXY_TIMEOUT_SEC = 60.0
_JSONRPC_INTERNAL_ERROR = -32000
_INITIALIZED_NOTIFICATION: dict[str, Any] = {
    "jsonrpc": "2.0",
    "method": "notifications/initialized",
}


class _Upstream:
    """Forwards JSON-RPC messages to an HTTP MCP endpoint with fresh bearers.

    Owns the upstream ``mcp-session-id`` lifecycle: the value returned by the
    ``initialize`` response header is captured and replayed on every
    subsequent request, mirroring :class:`KaguraClient`'s transport. When the
    upstream drops the session, the downstream's cached ``initialize`` is
    replayed to open a new one.
    """

    def __init__(self, http: httpx.AsyncClient, mcp_url: str, oauth: KaguraOAuth) -> None:
        self._http = http
        self._mcp_url = mcp_url
        self._oauth = oauth
        self._session_id: str | None = None
        # The last ``initialize`` the upstream accepted, kept for replay.
        self._initialize: dict[str, Any] | None = None

    async def forward(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Forward one JSON-RPC message; return the response dict, or ``None``.

        ``None`` means "no response body to write back" — a JSON-RPC
        notification (no ``id``) the upstream acknowledged with ``202`` /
        an empty body, or answered with an error. The caller must not emit
        anything in that case.

        Raises:
            httpx.HTTPStatusError: A ``401`` that survived the forced refresh,
                a non-2xx without a JSON-RPC error body to forward, or a
                replayed ``initialize`` that failed (see :meth:`_reopen_session`).
        """
        is_initialize = message.get("method") == "initialize"
        # ``initialize`` opens a new session; sending the old id with it would
        # 404 once that session had expired.
        session_id = None if is_initialize else self._session_id
        resp = await self._post_with_retry(message, session_id)
        if mcp_session_expired(resp, session_id):
            # Rejected before dispatch, so the one retry is safe for tools/call.
            await self._reopen_session()
            resp = await self._post_with_retry(message, self._session_id)
        if is_initialize and resp.is_success:
            self._initialize = message
        return _downstream_response(message, resp)

    async def _reopen_session(self) -> None:
        """Open a new upstream session in place of one the upstream dropped.

        Replays the downstream's cached ``initialize`` and the
        ``notifications/initialized`` the MCP lifecycle requires after it.
        With nothing cached the stale id is only forgotten, and the retry goes
        without one (memory-cloud then opens a session for it).

        Raises:
            httpx.HTTPStatusError: The replayed ``initialize`` failed.
        """
        self._session_id = None
        if self._initialize is None:
            return
        resp = await self._post_with_retry(self._initialize, None)
        resp.raise_for_status()
        await self._post_with_retry(_INITIALIZED_NOTIFICATION, self._session_id)

    async def _post_with_retry(
        self, message: dict[str, Any], session_id: str | None
    ) -> httpx.Response:
        """POST once in ``session_id``; on ``401`` force a token refresh and retry once.

        Captures the ``mcp-session-id`` the response carries, so the next
        message goes out in the session an ``initialize`` just opened.
        """
        headers = mcp_session_header(session_id)
        resp = await self._http.post(self._mcp_url, json=message, headers=headers)
        if resp.status_code == 401:
            # The per-request KaguraOAuth refresh only fires inside the skew
            # window; a 401 here means the token was rejected anyway, so force
            # a refresh and retry the single request.
            await self._oauth.force_refresh()
            resp = await self._http.post(self._mcp_url, json=message, headers=headers)
        new_session_id = resp.headers.get("mcp-session-id")
        if new_session_id:
            self._session_id = new_session_id
        return resp


class _UpstreamError(httpx.HTTPStatusError):
    """A non-2xx upstream reply with nothing to forward, and its body as already read.

    :func:`_error_response` words the reply from :attr:`body`, so the
    upstream's error body is decoded at most once per message (#311).
    """

    def __init__(
        self,
        message: str,
        *,
        request: httpx.Request,
        response: httpx.Response,
        body: ErrorBody,
    ) -> None:
        super().__init__(message, request=request, response=response)
        self.body = body


def _downstream_response(message: dict[str, Any], resp: httpx.Response) -> dict[str, Any] | None:
    """Turn the upstream reply to ``message`` into the line to write back, if any.

    A non-2xx carrying a JSON-RPC error body is forwarded unchanged — only a
    ``null`` id (the server could not read one) is replaced with the
    downstream's. A ``401`` and a ``403`` ``insufficient_scope`` (memory-cloud
    v0.79.0+: the OAuth sign-in lacks the tool's scope) always raise so
    :func:`_error_response` can attach the re-login hint; a ``401``'s body is
    never read.

    Raises:
        _UpstreamError: A non-2xx with nothing to forward (an
            ``httpx.HTTPStatusError`` with httpx's message, carrying the body).
    """
    if not resp.is_success:
        error = ErrorBody(resp)
        if not _needs_login(resp, error) and (body := error.jsonrpc) is not None:
            msg_id = message.get("id")
            if msg_id is None:  # a notification never gets a reply, not even an error
                return None
            return {**body, "id": msg_id} if body.get("id") is None else body
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise _UpstreamError(str(exc), request=exc.request, response=resp, body=error) from None
    if resp.status_code == 202 or not resp.content:
        return None
    return resp.json()


def _error_response(message: dict[str, Any], exc: Exception) -> dict[str, Any] | None:
    """Build a JSON-RPC error response for ``message``, or ``None`` if it had no id.

    A notification (no ``id``) gets no response even on failure — replying
    would violate JSON-RPC. The error text is made actionable for the common
    refresh-failure case so Claude Code surfaces the re-login hint to the user;
    any other HTTP error carries the server's own explanation when it sent one
    (e.g. the OAuth-style ``error_description`` of a workspace-URL ``403``).
    """
    msg_id = message.get("id")
    if msg_id is None:
        return None
    detail = str(exc)
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 401:
            detail = (
                "Kagura authentication failed and the token could not be refreshed. "
                "Run `kagura auth login` to re-authenticate."
            )
        else:
            # The body _downstream_response already read, when it raised.
            body = exc.body if isinstance(exc, _UpstreamError) else ErrorBody(exc.response)
            scope_error = insufficient_scope_error(exc.response, body) if status == 403 else None
            if scope_error is not None:
                detail = str(scope_error)
            elif body.detail:
                detail = f"HTTP {status}: {body.detail}"
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": _JSONRPC_INTERNAL_ERROR, "message": f"kagura-mcp: {detail}"},
    }


async def serve(
    upstream: _Upstream,
    read_line: Callable[[], Awaitable[str]],
    write_line: Callable[[str], None],
) -> None:
    """Run the stdio bridge loop until EOF.

    ``read_line`` returns the next newline-terminated line (``""`` at EOF);
    ``write_line`` emits one serialized JSON-RPC response. Both are injected so
    tests can drive the loop with in-memory streams instead of real stdio.
    """
    while True:
        line = await read_line()
        if line == "":  # EOF
            return
        stripped = line.strip()
        if not stripped:
            continue
        try:
            message = json.loads(stripped)
        except json.JSONDecodeError:
            # Unparseable input has no id to correlate an error to — drop it.
            continue
        if not isinstance(message, dict):
            # Nor has a batch array (the upstream rejects batches) or a scalar.
            continue
        try:
            response = await upstream.forward(message)
        except Exception as exc:  # noqa: BLE001 - bridge must never crash the loop
            response = _error_response(message, exc)
        if response is not None:
            write_line(json.dumps(response))


def _guardrails_arg(value: str) -> str:
    try:
        return normalize_guardrails(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _tool_profile_arg(value: str) -> str:
    try:
        return normalize_tool_profile(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _add_tools_arg(value: str) -> str:
    try:
        names = normalize_add_tools([value])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    if not names:
        raise argparse.ArgumentTypeError("must name at least one tool")
    return names


def _notices_arg(value: str) -> str:
    try:
        return normalize_notices(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _context_arg(value: str) -> str:
    try:
        return normalize_uuid(value.strip(), label="context")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


#: SESSION_ENV names the session when ``--session-id`` is not given.
SESSION_ENV = "KAGURA_MCP_SESSION_ID"
#: memory-cloud's session id rule (``api/correlation.py``); it silently drops
#: any other value instead of failing the request, so the proxy refuses it.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
_SESSION_HEADER = "Kagura-Session-Id"


def _session_id_arg(value: str) -> str:
    session_id = value.strip()
    if not _SESSION_ID_RE.fullmatch(session_id):
        raise argparse.ArgumentTypeError(
            "use 1-128 letters, digits, '.', '_' or '-' (memory-cloud drops any other value)"
        )
    return session_id


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kagura-mcp",
        description="Refresh-aware stdio MCP proxy for Claude Code (Kagura Memory).",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="OAuth profile in ~/.kagura/credentials.json (default: the file's default_profile).",
    )
    parser.add_argument(
        "--server",
        default=None,
        help="Override the upstream MCP URL (default: the profile's mcp_url).",
    )
    # Both are set on the upstream URL at run time, never stored in the
    # profile: its mcp_url is shared with KaguraClient and the REST clients.
    parser.add_argument(
        "--guardrails",
        type=_guardrails_arg,
        default=None,
        metavar="off|CONTEXT_ID",
        help=(
            "Set ?guardrails= on the upstream URL (server v0.74.0+), replacing any "
            "earlier value. 'off' stops the server's guardrail digest AND removes the "
            "guardrails block from get_context_info: use it only when client hooks "
            "(e.g. the kagura-memory plugin's) deliver guardrails. A context UUID "
            "selects that context's digest."
        ),
    )
    parser.add_argument(
        "--tool-profile",
        type=_tool_profile_arg,
        default=None,
        metavar="NAME",
        help=(
            "Set ?profile= on the upstream URL: the tools tools/list shows (server "
            "v0.73.0+). Without it memory-cloud 0.93.0+ lists 'core' (22 tools on 0.231.0); "
            "'full' lists every tool (77); 'google' and its alias 'microsoft' (v0.158.0+) "
            "list 'core' without describe_tools and guide; 'write' (v0.195.0+) lists only "
            "remember, remember_batch, update_memory and forget. Names are case-sensitive, and "
            "the server fails tools/list for one it does not know. A profile is a view, "
            "not an authorization boundary: tools/call reaches unlisted tools too, except "
            "that the google views refuse describe_tools and guide (unknown_tool), and that a "
            "URL with strict=1 (server v0.229.0+) refuses every unlisted tool "
            "(permission_denied). A ?tools= allowlist already on the URL wins over it."
        ),
    )
    parser.add_argument(
        "--add-tools",
        type=_add_tools_arg,
        action="append",
        default=None,
        metavar="NAME[,NAME...]",
        help=(
            "Set ?add_tools= on the upstream URL (server v0.129.0+): tools listed on top "
            "of the profile, e.g. 'explore', which recall's explore_hints need (or "
            "--tool-profile full). Comma-separated, may repeat; at most 100 names. The "
            "server ignores an unknown name, and the whole list next to a ?tools= allowlist."
        ),
    )
    parser.add_argument(
        "--context",
        type=_context_arg,
        default=None,
        metavar="CONTEXT_ID",
        help=(
            "Set ?context= on the upstream URL (server v0.114.0+): the default context for "
            "context-scoped tools called without context_id. An explicit context_id wins; "
            "it is checked like one, so it never widens access."
        ),
    )
    parser.add_argument(
        "--notices",
        type=_notices_arg,
        default=None,
        metavar="off",
        help=(
            "Set ?notices=off on the upstream URL (server v0.161.0+): bootstrap replies "
            "carry no service notices and, from v0.213.0, none of Sleep's questions. A "
            "notice is delivered once per person, so only a "
            "headless connection, one no person reads, should turn them off. 'off' is "
            "the only value."
        ),
    )
    parser.add_argument(
        "--session-id",
        type=_session_id_arg,
        default=None,
        metavar="NAME",
        help=(
            f"Send NAME as the {_SESSION_HEADER} header on every upstream request "
            f"(server v0.114.0+; default: ${SESSION_ENV}), so writes are recorded under "
            "that session for changes_since. 1-128 letters, digits, '.', '_' or '-' "
            "(an invalid variable is ignored with a warning). "
            'A tools/call\'s params._meta["ai.kagura/sessionId"] passes through and wins.'
        ),
    )
    return parser


async def _amain(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        add_tools = normalize_add_tools(args.add_tools or [])
    except ValueError as exc:  # over 100 names across repeated --add-tools
        parser.error(f"argument --add-tools: {exc}")
    session_id = args.session_id
    if session_id is None and (from_env := os.environ.get(SESSION_ENV, "").strip()):
        try:
            session_id = _session_id_arg(from_env)
        except argparse.ArgumentTypeError as exc:
            # The variable may come from the ambient environment: a value the
            # server would drop must not take every Kagura tool down with it.
            print(f"kagura-mcp: warning: ignoring {SESSION_ENV}: {exc}", file=sys.stderr)

    state = get_shared_state(profile=args.profile)
    if state is None:
        which = f" --profile {args.profile}" if args.profile else ""
        print(
            f"kagura-mcp: no OAuth profile found in ~/.kagura/credentials.json.\n"
            f"  Run: kagura auth login{which}",
            file=sys.stderr,
        )
        return 1

    base_url = args.server or state.credentials.mcp_url
    view_flags = [
        flag
        for flag, value in (("--tool-profile", args.tool_profile), ("--add-tools", add_tools))
        if value
    ]
    if view_flags and mcp_url_has_tools_allowlist(base_url):
        print(
            "kagura-mcp: warning: the upstream URL has a ?tools= allowlist, which the "
            f"server applies instead of {' and '.join(view_flags)}.",
            file=sys.stderr,
        )
    mcp_url = mcp_url_with_query(
        base_url,
        guardrails=args.guardrails,
        tool_profile=args.tool_profile,
        add_tools=[add_tools] if add_tools else None,
        context=args.context,
        notices=args.notices,
    )
    # Enforce HTTPS (localhost allowed for dev), matching KaguraClient.
    validate_https_url(mcp_url, label="MCP URL")

    oauth = KaguraOAuth(state)
    headers = {"User-Agent": f"kagura-mcp/{SDK_VERSION}"}
    if session_id is not None:
        headers[_SESSION_HEADER] = session_id
    async with httpx.AsyncClient(
        timeout=_PROXY_TIMEOUT_SEC,
        auth=oauth,
        headers=headers,
    ) as http:
        upstream = _Upstream(http, mcp_url, oauth)

        async def read_line() -> str:
            # Run the blocking stdin read off the event loop so concurrent
            # refresh round-trips are not starved.
            return await asyncio.to_thread(sys.stdin.readline)

        def write_line(text: str) -> None:
            sys.stdout.write(text + "\n")
            sys.stdout.flush()

        await serve(upstream, read_line, write_line)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Console-script entry point for ``kagura-mcp``."""
    try:
        return asyncio.run(_amain(argv))
    except KeyboardInterrupt:  # pragma: no cover - interactive interrupt
        return 130


def _needs_login(resp: httpx.Response, body: ErrorBody) -> bool:
    """Whether ``resp`` is answered with the proxy's re-login hint, not forwarded.

    A ``401`` (the token was rejected even after the forced refresh) and a
    ``403`` ``insufficient_scope`` (the sign-in lacks the tool's scope, e.g. a
    ``kagura auth login --read-only`` profile calling a write tool; a refresh
    keeps the same scope, so only a new sign-in helps). ``body`` is ``resp``'s
    body, as :class:`~kagura_memory._http.ErrorBody` reads it.
    """
    if resp.status_code == 401:
        return True
    return resp.status_code == 403 and insufficient_scope_error(resp, body) is not None


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
