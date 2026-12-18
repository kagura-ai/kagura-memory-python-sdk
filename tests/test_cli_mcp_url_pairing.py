"""Which MCP URL each CLI client-construction path sends a credential to.

A credential goes only to the URL that belongs with it: an OAuth profile's
token to the profile's stored ``mcp_url``, a static key to the URL configured
next to it (``.kagura.json`` / ``KAGURA_MCP_URL``) or the built-in default.
``load_config`` fills in that default when neither is set, and the default
must never pull an OAuth profile's token away from the profile's server.

Every test runs against a throwaway home and working directory with a fake,
unexpired OAuth profile, real ``load_config`` / ``_resolve_auth``, and no
network: the end-to-end test swaps httpx's transport for a recorder.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from kagura_memory import KaguraClient, cli
from kagura_memory._auth import _DEFAULT_MCP_URL, _OAuthAuth, reset_profile_warnings
from kagura_memory._http import base_url_from_mcp
from kagura_memory.auth.credentials import (
    CredentialsFile,
    KaguraOAuth,
    reset_state_cache,
    save_credentials_file,
)
from kagura_memory.config import load_config

from .conftest import make_oauth_creds

PROFILE_URL = "https://profile.example.test/mcp"
FILE_URL = "https://file.example.test/mcp"
ENV_URL = "https://env.example.test/mcp"
DEFAULT_URL = _DEFAULT_MCP_URL

PROFILE_TOKEN = "atok-profile-fake"
ENV_KEY = "kagura_env-key-fake"
FILE_KEY = "kagura_file-key-fake"
WORKSPACE_ID = "00000000-0000-0000-0000-0000000000aa"

_KAGURA_ENV = (
    "KAGURA_API_KEY",
    "KAGURA_MCP_URL",
    "KAGURA_PROFILE",
    "KAGURA_REQUIRE_PROFILE",
    "KAGURA_CONTEXT_ID",
    "KAGURA_MODEL",
)


@dataclass
class World:
    home: Path
    cwd: Path
    credentials: Path


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Throwaway home + cwd, an empty credentials file path, no KAGURA_* env."""
    home = tmp_path / "home"
    cwd = tmp_path / "cwd"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(cwd)
    credentials = home / ".kagura" / "credentials.json"
    monkeypatch.setattr("kagura_memory.auth.credentials.DEFAULT_CREDENTIALS_PATH", credentials)
    for var in _KAGURA_ENV:
        monkeypatch.delenv(var, raising=False)
    reset_state_cache()
    reset_profile_warnings()
    yield World(home=home, cwd=cwd, credentials=credentials)
    reset_state_cache()
    reset_profile_warnings()


def _save_profile(world: World) -> None:
    """One OAuth profile bound to PROFILE_URL with a fake, unexpired token."""
    cf = CredentialsFile()
    cf.set_profile(
        "default",
        make_oauth_creds(
            server="https://profile.example.test",
            access_token=PROFILE_TOKEN,
            workspace_id=WORKSPACE_ID,
        ),
    )
    save_credentials_file(cf, world.credentials)


def _arrange(world: World, monkeypatch: pytest.MonkeyPatch, cred: str, url: str) -> None:
    """Set up one credential source x URL source cell.

    The OAuth profile is present in every cell but ``file_key_only``, so the
    static-key cells also check whether a static key outranks it and which
    URL it keeps.
    """
    if cred != "file_key_only":
        _save_profile(world)
    kagura_json: dict[str, Any] = {}
    if cred == "env_key":
        monkeypatch.setenv("KAGURA_API_KEY", ENV_KEY)
    elif cred in ("file_key", "file_key_only"):
        kagura_json["api_key"] = FILE_KEY
    else:
        assert cred == "oauth"
    if url == "file":
        kagura_json["mcp_url"] = FILE_URL
    elif url == "env":
        monkeypatch.setenv("KAGURA_MCP_URL", ENV_URL)
    else:
        assert url == "none"
    if kagura_json:
        (world.cwd / ".kagura.json").write_text(json.dumps(kagura_json), encoding="utf-8")


def _mcp_client(client: KaguraClient) -> tuple[str, str]:
    if isinstance(client._client.auth, KaguraOAuth):
        cred = "oauth"
    else:
        cred = client._client.headers["Authorization"].removeprefix("Bearer ")
    return client.mcp_url, cred


def _via_run_client_command() -> tuple[str, str]:
    seen: list[tuple[str, str]] = []

    async def op(client: KaguraClient, _ctx: str) -> dict[str, Any]:
        seen.append(_mcp_client(client))
        return {}

    cli._run_client_command(op, None, needs_context=False)
    return seen[0]


def _via_get_kagura_client() -> tuple[str, str]:
    client = cli._get_kagura_client()
    try:
        return _mcp_client(client)
    finally:
        asyncio.run(client.close())


def _via_resolve_cli_auth() -> tuple[str, str]:
    auth = cli._resolve_cli_auth(load_config())
    if isinstance(auth, _OAuthAuth):
        return auth.mcp_url, "oauth"
    return auth.mcp_url, auth.api_key


def _rest(client: Any) -> tuple[str, str]:
    """(REST base URL, credential) of a REST client: the MCP URL without its path."""
    http = client._client
    cred = (
        "oauth"
        if isinstance(http.auth, KaguraOAuth)
        else http.headers["Authorization"].removeprefix("Bearer ")
    )
    return client.base_url, cred


def _via_resource_client() -> tuple[str, str]:
    client = cli._get_resource_client()
    try:
        return _rest(client)
    finally:
        asyncio.run(client.close())


def _via_files_command() -> tuple[str, str]:
    seen: list[tuple[str, str]] = []

    async def op(client: Any, _ctx: str) -> None:
        seen.append(_rest(client))

    cli._run_files_command(op, None, needs_context=False)
    return seen[0]


def _via_workspace_command() -> tuple[str, str]:
    seen: list[tuple[str, str]] = []

    async def op(client: Any, _ws: str) -> None:
        seen.append(_rest(client))

    cli._run_workspace_command(op, WORKSPACE_ID)
    return seen[0]


def _via_library() -> tuple[str, str]:
    """``KaguraClient()`` — what a library user and ``kagura files upload``'s memory write get."""
    client = KaguraClient()
    try:
        return _mcp_client(client)
    finally:
        asyncio.run(client.close())


# Paths that build a KaguraClient (MCP URL) and the REST paths (base URL).
_MCP_PATHS: dict[str, Callable[[], tuple[str, str]]] = {
    "run_client_command": _via_run_client_command,
    "get_kagura_client": _via_get_kagura_client,
    "resolve_cli_auth": _via_resolve_cli_auth,
    "library": _via_library,
}
_REST_PATHS: dict[str, Callable[[], tuple[str, str]]] = {
    "resource_client": _via_resource_client,
    "files_command": _via_files_command,
    "workspace_command": _via_workspace_command,
}

# The commands that pass load_config's api_key to KaguraClient (so a
# .kagura.json key outranks a profile there) and, with a static key, its URL.
# The rest leave both to _resolve_auth (env key > OAuth profile > .kagura.json),
# which pairs KAGURA_API_KEY with KAGURA_MCP_URL only.
_FORWARDS_CONFIG = {"run_client_command", "get_kagura_client"}

_Dest = tuple[str, str]  # (credential sent, MCP URL)

# (credential source, URL source) -> (forwarding paths, resolver paths).
# ``none`` is no .kagura.json mcp_url and no KAGURA_MCP_URL: load_config then
# fills in the default URL, which must never take an OAuth token elsewhere.
_CELLS: dict[tuple[str, str], tuple[_Dest, _Dest]] = {
    # An OAuth profile's token always goes to the profile's own URL.
    ("oauth", "none"): (("oauth", PROFILE_URL), ("oauth", PROFILE_URL)),
    ("oauth", "file"): (("oauth", PROFILE_URL), ("oauth", PROFILE_URL)),
    ("oauth", "env"): (("oauth", PROFILE_URL), ("oauth", PROFILE_URL)),
    # KAGURA_API_KEY outranks the profile and keeps its URL.
    ("env_key", "none"): ((ENV_KEY, DEFAULT_URL), (ENV_KEY, DEFAULT_URL)),
    ("env_key", "file"): ((ENV_KEY, FILE_URL), (ENV_KEY, DEFAULT_URL)),
    ("env_key", "env"): ((ENV_KEY, ENV_URL), (ENV_KEY, ENV_URL)),
    # .kagura.json's api_key goes with .kagura.json's mcp_url (or the default);
    # on the resolver paths the profile outranks it.
    ("file_key", "none"): ((FILE_KEY, DEFAULT_URL), ("oauth", PROFILE_URL)),
    ("file_key", "file"): ((FILE_KEY, FILE_URL), ("oauth", PROFILE_URL)),
    ("file_key", "env"): ((FILE_KEY, DEFAULT_URL), ("oauth", PROFILE_URL)),
    ("file_key_only", "none"): ((FILE_KEY, DEFAULT_URL), (FILE_KEY, DEFAULT_URL)),
    ("file_key_only", "file"): ((FILE_KEY, FILE_URL), (FILE_KEY, FILE_URL)),
    ("file_key_only", "env"): ((FILE_KEY, DEFAULT_URL), (FILE_KEY, DEFAULT_URL)),
}


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
@pytest.mark.parametrize("path", list(_MCP_PATHS))
def test_mcp_destination(world, monkeypatch, capsys, path, cred, url):
    _arrange(world, monkeypatch, cred, url)
    forwarding, resolver = _CELLS[(cred, url)]
    expected_cred, expected_url = forwarding if path in _FORWARDS_CONFIG else resolver
    assert _MCP_PATHS[path]() == (expected_url, expected_cred)


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
@pytest.mark.parametrize("path", list(_REST_PATHS))
def test_rest_destination(world, monkeypatch, capsys, path, cred, url):
    _arrange(world, monkeypatch, cred, url)
    _forwarding, (expected_cred, expected_url) = _CELLS[(cred, url)]
    assert _REST_PATHS[path]() == (base_url_from_mcp(expected_url), expected_cred)


# ---------------------------------------------------------------------------
# End to end: the request itself, recorded at the transport
# ---------------------------------------------------------------------------


@pytest.fixture
def recorded_requests(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Every request any httpx client would send, as (url, Authorization); none leaves."""
    seen: list[tuple[str, str]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization", "")))
        return httpx.Response(401, json={"error": "recorded, not sent"}, request=request)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected sync request to {request.url}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    return seen


@pytest.mark.parametrize(
    "command", [["context", "list"], ["recall", "anything", "-c", WORKSPACE_ID]]
)
def test_oauth_profile_token_goes_to_profile_url_when_no_url_is_configured(
    world, recorded_requests, command
):
    """No .kagura.json and no KAGURA_MCP_URL: load_config's default URL must not win.

    The profile's token is sent to the profile's stored mcp_url, never to the
    default host.
    """
    _save_profile(world)

    result = CliRunner().invoke(cli.main, command)

    assert recorded_requests, result.output
    for url, authorization in recorded_requests:
        assert url.startswith(PROFILE_URL), url
        assert authorization == f"Bearer {PROFILE_TOKEN}"
    assert not any(base_url_from_mcp(DEFAULT_URL) in url for url, _ in recorded_requests)


def test_blank_kagura_api_key_does_not_pull_the_profile_token_to_the_config_url(
    world, monkeypatch, capsys
):
    """A whitespace-only KAGURA_API_KEY is skipped, so the profile's token is used:
    it still goes to the profile's URL, not .kagura.json's."""
    _save_profile(world)
    monkeypatch.setenv("KAGURA_API_KEY", "   ")
    (world.cwd / ".kagura.json").write_text(json.dumps({"mcp_url": FILE_URL}), encoding="utf-8")

    assert _via_run_client_command() == (PROFILE_URL, "oauth")
    assert _via_get_kagura_client() == (PROFILE_URL, "oauth")


def test_blank_kagura_json_api_key_does_not_pull_the_profile_token_to_its_url(
    world, monkeypatch, capsys
):
    """A whitespace-only .kagura.json api_key is skipped the same way: the
    forwarding paths send the profile's token to the profile's URL."""
    _save_profile(world)
    (world.cwd / ".kagura.json").write_text(
        json.dumps({"api_key": " ", "mcp_url": FILE_URL}), encoding="utf-8"
    )

    assert _via_run_client_command() == (PROFILE_URL, "oauth")
    assert _via_get_kagura_client() == (PROFILE_URL, "oauth")


@pytest.mark.parametrize(
    ("env_key", "kagura_json"),
    [
        pytest.param("   ", None, id="blank-env-key"),
        pytest.param(None, {"api_key": " "}, id="blank-file-key"),
        pytest.param(None, {"api_key": " ", "mcp_url": FILE_URL}, id="blank-file-key-with-url"),
    ],
)
@pytest.mark.parametrize("archive", [[], ["--no-archive"]], ids=["archive", "no-archive"])
def test_ingest_with_a_blank_key_sends_nothing(
    world, monkeypatch, recorded_requests, env_key, kagura_json, archive
):
    """`kagura ingest` takes only a static key. A blank one is refused up
    front instead of letting the resolver fall through to the OAuth profile
    while ingest still names its own (default or .kagura.json) URL."""
    _save_profile(world)
    if env_key is not None:
        monkeypatch.setenv("KAGURA_API_KEY", env_key)
    if kagura_json is not None:
        (world.cwd / ".kagura.json").write_text(json.dumps(kagura_json), encoding="utf-8")
    doc = world.cwd / "doc.txt"
    doc.write_text("hello", encoding="utf-8")

    result = CliRunner().invoke(cli.main, ["ingest", str(doc), "-c", WORKSPACE_ID, *archive])

    assert result.exit_code != 0
    assert "No API key found" in result.output
    assert recorded_requests == []
