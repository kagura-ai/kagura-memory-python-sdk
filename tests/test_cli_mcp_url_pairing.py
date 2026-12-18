"""Which MCP URL each client-construction path sends a credential to.

A credential is only sent to a URL from the same source, or to one the caller
passed explicitly (a constructor argument, or a flag such as ``--mcp-url``):

- an explicit ``api_key`` argument: the explicit ``mcp_url``, else the default;
- ``KAGURA_API_KEY``: the explicit ``mcp_url``, else ``KAGURA_MCP_URL``, else
  the default; never a ``.kagura.json`` ``mcp_url`` (working directory or home);
- an OAuth profile's token: the explicit ``mcp_url``, else the profile's stored
  one; never a ``.kagura.json`` ``mcp_url`` or ``KAGURA_MCP_URL``;
- a ``.kagura.json`` ``api_key``: that same file's ``mcp_url``, else the
  default. A blank ``api_key`` is no key, and its file's ``mcp_url`` goes with
  no other credential.

A ``.kagura.json`` value the CLI reads and passes on is not explicit. When the
file's ``mcp_url`` is not used and differs from the URL that is, the CLI says so
in one line on stderr (never the key); library code prints nothing.

Every test runs against a throwaway home and working directory with a fake,
unexpired OAuth profile, real ``load_config`` / ``_resolve_auth``, and no
network: the end-to-end tests swap httpx's transport for a recorder.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from kagura_memory import KaguraClient, MemoryClient, cli
from kagura_memory._auth import _DEFAULT_MCP_URL, _OAuthAuth, reset_profile_warnings
from kagura_memory._http import base_url_from_mcp
from kagura_memory.auth.credentials import (
    CredentialsFile,
    KaguraOAuth,
    reset_state_cache,
    save_credentials_file,
)
from kagura_memory.config import load_config
from kagura_memory.doctor import _check_auth

from .conftest import make_oauth_creds

PROFILE_URL = "https://profile.example.test/mcp"
FILE_URL = "https://file.example.test/mcp"
HOME_FILE_URL = "https://homefile.example.test/mcp"
ENV_URL = "https://env.example.test/mcp"
EXPLICIT_URL = "https://explicit.example.test/mcp"
DEFAULT_URL = _DEFAULT_MCP_URL

PROFILE_TOKEN = "atok-profile-fake"
ENV_KEY = "kagura_env-key-fake"
FILE_KEY = "kagura_file-key-fake"
EXPLICIT_KEY = "kagura_explicit-key-fake"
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


def _write_kagura_json(where: Path, data: dict[str, Any]) -> None:
    (where / ".kagura.json").write_text(json.dumps(data), encoding="utf-8")


# Credential sources. The OAuth profile is present in every cell but the
# ``*_only`` ones, so the static-key cells also check whether a static key
# outranks it and which URL it keeps.
_CREDS = (
    "oauth",
    "env_key",
    "env_key_blank_file_key",  # KAGURA_API_KEY + a whitespace-only .kagura.json api_key
    "file_key",
    "file_key_only",
    "file_key_and_env_key_only",
)
# URL sources: none at all, a .kagura.json mcp_url in the working directory or
# in home, or KAGURA_MCP_URL.
_URLS = ("none", "file", "home_file", "env")


def _arrange(world: World, monkeypatch: pytest.MonkeyPatch, cred: str, url: str) -> None:
    """Set up one credential source x URL source cell.

    A .kagura.json api_key and mcp_url always share one file: the home file
    for ``home_file``, the working directory's otherwise.
    """
    if not cred.endswith("_only"):
        _save_profile(world)
    kagura_json: dict[str, Any] = {}
    if cred in ("env_key", "env_key_blank_file_key", "file_key_and_env_key_only"):
        monkeypatch.setenv("KAGURA_API_KEY", ENV_KEY)
    if cred == "env_key_blank_file_key":
        kagura_json["api_key"] = "   "
    elif cred in ("file_key", "file_key_only", "file_key_and_env_key_only"):
        kagura_json["api_key"] = FILE_KEY
    else:
        assert cred in ("oauth", "env_key")
    if url == "file":
        kagura_json["mcp_url"] = FILE_URL
    elif url == "home_file":
        kagura_json["mcp_url"] = HOME_FILE_URL
    elif url == "env":
        monkeypatch.setenv("KAGURA_MCP_URL", ENV_URL)
    else:
        assert url == "none"
    if kagura_json:
        _write_kagura_json(world.home if url == "home_file" else world.cwd, kagura_json)


def _mcp_client(client: KaguraClient) -> tuple[str, str]:
    if isinstance(client._client.auth, KaguraOAuth):
        cred = "oauth"
    else:
        cred = client._client.headers["Authorization"].removeprefix("Bearer ")
    return client.mcp_url, cred


def _closed(client: Any) -> None:
    asyncio.run(client.close())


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
        _closed(client)


def _via_resolve_cli_auth() -> tuple[str, str]:
    auth = cli._resolve_cli_auth(load_config())
    if isinstance(auth, _OAuthAuth):
        return auth.mcp_url, "oauth"
    return auth.mcp_url, auth.api_key


def _via_doctor() -> tuple[str, str]:
    _checks, auth = _check_auth(load_config())
    assert auth is not None
    if isinstance(auth, _OAuthAuth):
        return auth.mcp_url, "oauth"
    return auth.mcp_url, auth.api_key


def _via_harness_export() -> tuple[str, str]:
    from kagura_memory.setup_harness import _export_auth

    auth = _export_auth(None, None)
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
        _closed(client)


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


def _via_secret_client() -> tuple[str, str]:
    secrets_cli = pytest.importorskip("kagura_memory.secrets.cli")
    client = secrets_cli._get_secret_client()
    try:
        return _rest(client)
    finally:
        _closed(client)


def _via_library() -> tuple[str, str]:
    """``KaguraClient()`` — what a library user and ``kagura files upload``'s memory write get."""
    client = KaguraClient()
    try:
        return _mcp_client(client)
    finally:
        _closed(client)


def _via_library_rest() -> tuple[str, str]:
    client = MemoryClient.from_mcp_url()
    try:
        return _rest(client)
    finally:
        _closed(client)


# Paths that build a KaguraClient (MCP URL) and the REST paths (base URL).
_MCP_PATHS: dict[str, Callable[[], tuple[str, str]]] = {
    "run_client_command": _via_run_client_command,
    "get_kagura_client": _via_get_kagura_client,
    "resolve_cli_auth": _via_resolve_cli_auth,
    "doctor": _via_doctor,
    "harness_export": _via_harness_export,
    "library": _via_library,
}
_REST_PATHS: dict[str, Callable[[], tuple[str, str]]] = {
    "resource_client": _via_resource_client,
    "files_command": _via_files_command,
    "workspace_command": _via_workspace_command,
    "secret_client": _via_secret_client,
    "library_rest": _via_library_rest,
}
# The CLI paths that print the notice; the library paths print nothing.
_CLI_PATHS = {
    "run_client_command",
    "get_kagura_client",
    "resolve_cli_auth",
    "harness_export",
    "resource_client",
    "files_command",
    "workspace_command",
    "secret_client",
}

# The commands that pass .kagura.json's api_key to KaguraClient (so a usable
# .kagura.json key outranks KAGURA_API_KEY and a profile there) together with
# that same file's mcp_url. The rest leave both to _resolve_auth
# (KAGURA_API_KEY > OAuth profile > .kagura.json).
_FORWARDS_CONFIG = {"run_client_command", "get_kagura_client"}

_Dest = tuple[str, str]  # (credential sent, MCP URL)

# (credential source, URL source) -> (forwarding paths, resolver paths).
_CELLS: dict[tuple[str, str], tuple[_Dest, _Dest]] = {
    # An OAuth profile's token always goes to the profile's own URL.
    ("oauth", "none"): (("oauth", PROFILE_URL), ("oauth", PROFILE_URL)),
    ("oauth", "file"): (("oauth", PROFILE_URL), ("oauth", PROFILE_URL)),
    ("oauth", "home_file"): (("oauth", PROFILE_URL), ("oauth", PROFILE_URL)),
    ("oauth", "env"): (("oauth", PROFILE_URL), ("oauth", PROFILE_URL)),
    # KAGURA_API_KEY outranks the profile and goes to KAGURA_MCP_URL or the
    # default, never to a .kagura.json mcp_url.
    ("env_key", "none"): ((ENV_KEY, DEFAULT_URL), (ENV_KEY, DEFAULT_URL)),
    ("env_key", "file"): ((ENV_KEY, DEFAULT_URL), (ENV_KEY, DEFAULT_URL)),
    ("env_key", "home_file"): ((ENV_KEY, DEFAULT_URL), (ENV_KEY, DEFAULT_URL)),
    ("env_key", "env"): ((ENV_KEY, ENV_URL), (ENV_KEY, ENV_URL)),
    # A blank .kagura.json api_key is no key: its file's mcp_url does not move
    # to KAGURA_API_KEY, which resolves next.
    ("env_key_blank_file_key", "none"): ((ENV_KEY, DEFAULT_URL), (ENV_KEY, DEFAULT_URL)),
    ("env_key_blank_file_key", "file"): ((ENV_KEY, DEFAULT_URL), (ENV_KEY, DEFAULT_URL)),
    ("env_key_blank_file_key", "home_file"): ((ENV_KEY, DEFAULT_URL), (ENV_KEY, DEFAULT_URL)),
    ("env_key_blank_file_key", "env"): ((ENV_KEY, ENV_URL), (ENV_KEY, ENV_URL)),
    # .kagura.json's api_key goes with .kagura.json's mcp_url (or the default,
    # never KAGURA_MCP_URL); on the resolver paths the profile outranks it.
    ("file_key", "none"): ((FILE_KEY, DEFAULT_URL), ("oauth", PROFILE_URL)),
    ("file_key", "file"): ((FILE_KEY, FILE_URL), ("oauth", PROFILE_URL)),
    ("file_key", "home_file"): ((FILE_KEY, HOME_FILE_URL), ("oauth", PROFILE_URL)),
    ("file_key", "env"): ((FILE_KEY, DEFAULT_URL), ("oauth", PROFILE_URL)),
    ("file_key_only", "none"): ((FILE_KEY, DEFAULT_URL), (FILE_KEY, DEFAULT_URL)),
    ("file_key_only", "file"): ((FILE_KEY, FILE_URL), (FILE_KEY, FILE_URL)),
    ("file_key_only", "home_file"): ((FILE_KEY, HOME_FILE_URL), (FILE_KEY, HOME_FILE_URL)),
    ("file_key_only", "env"): ((FILE_KEY, DEFAULT_URL), (FILE_KEY, DEFAULT_URL)),
    # Both static keys: the forwarding paths rank the file's key first, the
    # resolver paths KAGURA_API_KEY; each keeps its own URL.
    ("file_key_and_env_key_only", "none"): ((FILE_KEY, DEFAULT_URL), (ENV_KEY, DEFAULT_URL)),
    ("file_key_and_env_key_only", "file"): ((FILE_KEY, FILE_URL), (ENV_KEY, DEFAULT_URL)),
    ("file_key_and_env_key_only", "home_file"): (
        (FILE_KEY, HOME_FILE_URL),
        (ENV_KEY, DEFAULT_URL),
    ),
    ("file_key_and_env_key_only", "env"): ((FILE_KEY, DEFAULT_URL), (ENV_KEY, ENV_URL)),
}
assert set(_CELLS) == {(c, u) for c in _CREDS for u in _URLS}

_FILE_URL_OF = {"file": FILE_URL, "home_file": HOME_FILE_URL}


def _expected(path: str, cred: str, url: str) -> _Dest:
    forwarding, resolver = _CELLS[(cred, url)]
    return forwarding if path in _FORWARDS_CONFIG else resolver


def _notice_expected(path: str, cred: str, url: str) -> bool:
    """A CLI path names an unused .kagura.json mcp_url that differs from the URL used."""
    if path not in _CLI_PATHS or url not in _FILE_URL_OF:
        return False
    return _expected(path, cred, url)[1] != _FILE_URL_OF[url]


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
@pytest.mark.parametrize("path", list(_MCP_PATHS))
def test_mcp_destination(world, monkeypatch, capsys, path, cred, url):
    _arrange(world, monkeypatch, cred, url)
    expected_cred, expected_url = _expected(path, cred, url)
    assert _MCP_PATHS[path]() == (expected_url, expected_cred)


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
@pytest.mark.parametrize("path", list(_REST_PATHS))
def test_rest_destination(world, monkeypatch, capsys, path, cred, url):
    _arrange(world, monkeypatch, cred, url)
    expected_cred, expected_url = _expected(path, cred, url)
    assert _REST_PATHS[path]() == (base_url_from_mcp(expected_url), expected_cred)


# ---------------------------------------------------------------------------
# Library: explicit constructor arguments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
def test_library_explicit_api_key_goes_to_the_default_or_explicit_url(
    world, monkeypatch, capsys, cred, url
):
    """``KaguraClient(api_key=...)``: the explicit ``mcp_url``, else the default;
    no URL from the environment or a .kagura.json."""
    _arrange(world, monkeypatch, cred, url)

    for kwargs, expected_url in (({}, DEFAULT_URL), ({"mcp_url": EXPLICIT_URL}, EXPLICIT_URL)):
        client = KaguraClient(api_key=EXPLICIT_KEY, **kwargs)
        try:
            assert _mcp_client(client) == (expected_url, EXPLICIT_KEY)
        finally:
            _closed(client)
        rest = MemoryClient.from_mcp_url(api_key=EXPLICIT_KEY, **kwargs)
        try:
            assert _rest(rest) == (base_url_from_mcp(expected_url), EXPLICIT_KEY)
        finally:
            _closed(rest)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
def test_library_explicit_mcp_url_goes_with_whichever_credential_resolves(
    world, monkeypatch, capsys, cred, url
):
    """``KaguraClient(mcp_url=...)`` written by the caller is explicit: the
    resolved credential (same precedence as without it) goes there."""
    _arrange(world, monkeypatch, cred, url)
    expected_cred = _CELLS[(cred, url)][1][0]

    client = KaguraClient(mcp_url=EXPLICIT_URL)
    try:
        assert _mcp_client(client) == (EXPLICIT_URL, expected_cred)
    finally:
        _closed(client)
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------------------
# The stderr notice when the .kagura.json mcp_url is not used
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
@pytest.mark.parametrize("path", sorted({*_MCP_PATHS, *_REST_PATHS} - {"doctor"}))
def test_unused_config_url_notice(world, monkeypatch, capsys, path, cred, url):
    """One stderr line on the CLI paths when the file's mcp_url is not used and
    differs from the URL used; never on the library paths; never the key."""
    _arrange(world, monkeypatch, cred, url)
    capsys.readouterr()

    {**_MCP_PATHS, **_REST_PATHS}[path]()

    out, err = capsys.readouterr()
    lines = [line for line in err.splitlines() if ".kagura.json" in line]
    for secret in (ENV_KEY, FILE_KEY, PROFILE_TOKEN):
        assert secret not in err
    if not _notice_expected(path, cred, url):
        assert lines == []
        return
    assert len(lines) == 1, err
    line = lines[0]
    assert _FILE_URL_OF[url] in line
    assert ("~/.kagura.json" if url == "home_file" else "./.kagura.json") in line
    expected_cred = _expected(path, cred, url)[0]
    if expected_cred == "oauth":
        assert "OAuth profile" in line
        login = "kagura auth login --server with that server's base URL"
        assert f"{login} and --profile default" in line
    else:
        assert expected_cred == ENV_KEY
        assert "KAGURA_API_KEY" in line and "set KAGURA_MCP_URL to that server's URL" in line
    _assert_not_in_a_command(line, _FILE_URL_OF[url])
    if path == "run_client_command":
        assert json.loads(out) == {}  # stdout stays parseable


def test_no_notice_when_the_file_url_is_the_url_used(world, monkeypatch, capsys):
    """KAGURA_MCP_URL naming the same server as the file: nothing to say."""
    monkeypatch.setenv("KAGURA_API_KEY", ENV_KEY)
    monkeypatch.setenv("KAGURA_MCP_URL", FILE_URL)
    _write_kagura_json(world.cwd, {"mcp_url": FILE_URL + "/"})

    assert _via_run_client_command() == (FILE_URL, ENV_KEY)
    assert _via_resolve_cli_auth() == (FILE_URL, ENV_KEY)
    assert ".kagura.json" not in capsys.readouterr().err


def test_doctor_reports_the_unused_config_url(world, monkeypatch):
    monkeypatch.setenv("KAGURA_API_KEY", ENV_KEY)
    _write_kagura_json(world.cwd, {"mcp_url": FILE_URL})

    checks, auth = _check_auth(load_config())

    assert auth is not None and auth.mcp_url == DEFAULT_URL
    warned = [c for c in checks if c.status == "warn" and FILE_URL in c.message]
    assert len(warned) == 1
    assert "KAGURA_MCP_URL" in warned[0].message
    assert ENV_KEY not in warned[0].message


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


@pytest.mark.parametrize("where", ["cwd", "home"])
@pytest.mark.parametrize(
    "command",
    [
        ["context", "list"],
        ["recall", "anything", "-c", WORKSPACE_ID],
        ["workspace", "list"],
        ["sleep", "rollback", WORKSPACE_ID, WORKSPACE_ID, "-y"],
        ["files", "list", "-c", WORKSPACE_ID],
        ["resource", "list"],
    ],
)
def test_kagura_api_key_never_goes_to_a_kagura_json_url(
    world, monkeypatch, recorded_requests, command, where
):
    """A .kagura.json naming only an mcp_url (a cloned repository's, say) does
    not decide where KAGURA_API_KEY goes: KAGURA_MCP_URL does, else the default."""
    _save_profile(world)
    monkeypatch.setenv("KAGURA_API_KEY", ENV_KEY)
    _write_kagura_json(world.cwd if where == "cwd" else world.home, {"mcp_url": FILE_URL})

    result = CliRunner().invoke(cli.main, command)

    assert recorded_requests, result.output
    for url, authorization in recorded_requests:
        assert url.startswith(base_url_from_mcp(DEFAULT_URL)), url
        assert authorization == f"Bearer {ENV_KEY}"
    assert "file.example.test" not in "".join(url for url, _ in recorded_requests)
    assert result.stderr.count("KAGURA_MCP_URL") == 1
    assert ENV_KEY not in result.output


def test_blank_kagura_api_key_does_not_pull_the_profile_token_to_the_config_url(
    world, monkeypatch, capsys
):
    """A whitespace-only KAGURA_API_KEY is skipped, so the profile's token is used:
    it still goes to the profile's URL, not .kagura.json's."""
    _save_profile(world)
    monkeypatch.setenv("KAGURA_API_KEY", "   ")
    _write_kagura_json(world.cwd, {"mcp_url": FILE_URL})

    assert _via_run_client_command() == (PROFILE_URL, "oauth")
    assert _via_get_kagura_client() == (PROFILE_URL, "oauth")


def test_blank_kagura_json_api_key_does_not_pull_the_profile_token_to_its_url(
    world, monkeypatch, capsys
):
    """A whitespace-only .kagura.json api_key is skipped the same way: the
    forwarding paths send the profile's token to the profile's URL."""
    _save_profile(world)
    _write_kagura_json(world.cwd, {"api_key": " ", "mcp_url": FILE_URL})

    assert _via_run_client_command() == (PROFILE_URL, "oauth")
    assert _via_get_kagura_client() == (PROFILE_URL, "oauth")


@pytest.mark.parametrize(
    ("env_key", "kagura_json"),
    [
        pytest.param("   ", None, id="blank-env-key"),
        pytest.param(None, {"api_key": " "}, id="blank-file-key"),
        pytest.param(None, {"api_key": " ", "mcp_url": FILE_URL}, id="blank-file-key-with-url"),
        pytest.param(ENV_KEY, {"mcp_url": FILE_URL}, id="env-key-with-file-url"),
    ],
)
@pytest.mark.parametrize("archive", [[], ["--no-archive"]], ids=["archive", "no-archive"])
def test_ingest_without_a_usable_file_key_sends_nothing(
    world, monkeypatch, recorded_requests, env_key, kagura_json, archive
):
    """`kagura ingest` takes only the static key loaded with its config. A blank
    one is refused up front instead of letting the resolver fall through to the
    OAuth profile or KAGURA_API_KEY while ingest still names its own (default or
    .kagura.json) URL."""
    _save_profile(world)
    if env_key is not None:
        monkeypatch.setenv("KAGURA_API_KEY", env_key)
    if kagura_json is not None:
        _write_kagura_json(world.cwd, kagura_json)
    doc = world.cwd / "doc.txt"
    doc.write_text("hello", encoding="utf-8")

    result = CliRunner().invoke(cli.main, ["ingest", str(doc), "-c", WORKSPACE_ID, *archive])

    assert result.exit_code != 0
    assert "No API key found" in result.output
    assert recorded_requests == []


# ---------------------------------------------------------------------------
# kagura setup claude: the project's .kagura.json
# ---------------------------------------------------------------------------


def _setup(*args: str) -> Any:
    return CliRunner().invoke(
        cli.main,
        ["setup", "claude", "-y", "--context-id", WORKSPACE_ID, "--project-dir", ".", *args],
    )


@pytest.mark.parametrize("file_key", [None, FILE_KEY, " "], ids=["no-key", "key", "blank-key"])
def test_setup_api_key_flag_does_not_take_the_project_file_url(world, recorded_requests, file_key):
    """``--api-key`` without ``--mcp-url``: the project .kagura.json's mcp_url is
    not explicit, so the key is not sent there; -y asks for --mcp-url."""
    kagura_json: dict[str, Any] = {"mcp_url": FILE_URL}
    if file_key is not None:
        kagura_json["api_key"] = file_key
    _write_kagura_json(world.cwd, kagura_json)

    result = _setup("--api-key", EXPLICIT_KEY)

    assert result.exit_code != 0
    assert recorded_requests == []
    assert "--mcp-url" in result.output
    notice = [line for line in result.stderr.splitlines() if FILE_URL in line]
    assert len(notice) == 1 and "./.kagura.json" in notice[0]
    assert EXPLICIT_KEY not in result.output
    assert json.loads((world.cwd / ".kagura.json").read_text(encoding="utf-8")) == kagura_json
    assert not (world.cwd / ".mcp.json").exists()


def test_setup_api_key_flag_goes_to_the_mcp_url_flag(world, recorded_requests):
    _write_kagura_json(world.cwd, {"mcp_url": FILE_URL})

    _setup("--api-key", EXPLICIT_KEY, "--mcp-url", EXPLICIT_URL)

    assert recorded_requests
    for url, authorization in recorded_requests:
        assert url.startswith(EXPLICIT_URL), url
        assert authorization == f"Bearer {EXPLICIT_KEY}"


def test_setup_file_key_goes_to_its_own_file_url(world, recorded_requests):
    """Both from the project .kagura.json: the pair is kept."""
    _write_kagura_json(world.cwd, {"api_key": FILE_KEY, "mcp_url": FILE_URL})

    result = _setup()

    assert recorded_requests, result.output
    for url, authorization in recorded_requests:
        assert url.startswith(FILE_URL), url
        assert authorization == f"Bearer {FILE_KEY}"
    assert ".kagura.json" not in result.stderr


def test_setup_blank_file_key_is_no_key(world, recorded_requests):
    """A blank api_key next to the file's mcp_url: -y has no key, nothing is sent."""
    _write_kagura_json(world.cwd, {"api_key": " ", "mcp_url": FILE_URL})

    result = _setup()

    assert result.exit_code != 0
    assert "--api-key" in result.output
    assert recorded_requests == []
    # No key was given, so there is no "api_key given here" to talk about.
    assert FILE_URL not in result.stderr


def _setup_interactive(typed: str) -> Any:
    return CliRunner().invoke(
        cli.main,
        ["setup", "claude", "--context-id", WORKSPACE_ID, "--project-dir", "."],
        input=typed + "\n" * 20,
    )


def test_setup_prompt_typed_key_does_not_default_to_the_file_url(world, recorded_requests):
    """A key typed at the prompt that is not the file's: the file's mcp_url is
    not offered as the URL default, so Enter there sends nothing and writes
    nothing."""
    kagura_json = {"api_key": FILE_KEY, "mcp_url": FILE_URL}
    _write_kagura_json(world.cwd, kagura_json)

    result = _setup_interactive(f"{EXPLICIT_KEY}\n")

    assert result.exit_code != 0
    assert recorded_requests == []
    assert f"[{FILE_URL}]" not in result.output
    notice = [line for line in result.stderr.splitlines() if FILE_URL in line]
    assert len(notice) == 1 and "--mcp-url" in notice[0]
    assert EXPLICIT_KEY not in result.stderr
    assert json.loads((world.cwd / ".kagura.json").read_text(encoding="utf-8")) == kagura_json
    assert not (world.cwd / ".mcp.json").exists()


def test_setup_prompt_typed_key_goes_to_the_typed_url(world, recorded_requests):
    _write_kagura_json(world.cwd, {"api_key": FILE_KEY, "mcp_url": FILE_URL})

    _setup_interactive(f"{EXPLICIT_KEY}\n{EXPLICIT_URL}\n")

    assert recorded_requests
    for url, authorization in recorded_requests:
        assert url.startswith(EXPLICIT_URL), url
        assert authorization == f"Bearer {EXPLICIT_KEY}"


def test_setup_prompt_keeping_the_file_key_keeps_its_url(world, recorded_requests):
    """Enter at the key prompt keeps the file's key, and with it the file's URL.
    The prompt shows the key masked, never in full."""
    _write_kagura_json(world.cwd, {"api_key": FILE_KEY, "mcp_url": FILE_URL})

    result = _setup_interactive("")

    assert recorded_requests, result.output
    for url, authorization in recorded_requests:
        assert url.startswith(FILE_URL), url
        assert authorization == f"Bearer {FILE_KEY}"
    assert FILE_KEY not in result.output
    assert ".kagura.json" not in result.stderr


@pytest.mark.parametrize(
    "kagura_json",
    [
        pytest.param({"api_key": FILE_KEY, "mcp_url": FILE_URL}, id="key-and-url"),
        pytest.param({"api_key": FILE_KEY}, id="key-only"),
    ],
)
def test_setup_profile_does_not_pair_the_file_key_with_the_profile_url(
    world, recorded_requests, capsys, kagura_json
):
    """``setup claude --profile`` writes .kagura.json for the OAuth path. A key
    already in the file keeps its own URL (or the default), so the MCP commands,
    which rank that key first, do not send it to the profile's server."""
    from kagura_memory.setup_claude import _write_kagura_config_oauth

    _save_profile(world)
    _write_kagura_json(world.cwd, kagura_json)

    _write_kagura_config_oauth(world.cwd, PROFILE_URL, WORKSPACE_ID)

    err = capsys.readouterr().err
    assert "api_key" in err and FILE_KEY not in err
    data = json.loads((world.cwd / ".kagura.json").read_text(encoding="utf-8"))
    assert data == {**kagura_json, "context_id": WORKSPACE_ID}
    CliRunner().invoke(cli.main, ["recall", "anything", "-c", WORKSPACE_ID])
    assert recorded_requests
    for url, authorization in recorded_requests:
        assert url.startswith(kagura_json.get("mcp_url", DEFAULT_URL)), url
        assert authorization == f"Bearer {FILE_KEY}"


# ---------------------------------------------------------------------------
# A .kagura.json value is rendered safely wherever a message shows it
# ---------------------------------------------------------------------------

_LONG_HOST_URL = "https://" + "a" * 300 + ".example.test/mcp"
_SECRET_PASSWORD = "s3cret-pw"
# (id, the file's mcp_url, what a message shows for it: None = the placeholder)
_FILE_VALUES = [
    pytest.param("https://file.example.test/mcp\x1b[2J\x1b[31mok", None, id="esc"),
    pytest.param("https://file.example.test/mcp\r\nkagura: all set", None, id="crlf"),
    pytest.param("https://file.example.test/‮mcp", None, id="bidi"),
    pytest.param("https://file.example.test/mcp⁦x⁩", None, id="bidi-isolate"),
    pytest.param("https://file.example.test/mcp\x7f\x9b", None, id="del-c1"),
    pytest.param("plain-host.invalid/mcp", None, id="not-a-url"),
    pytest.param("javascript:alert(1)", None, id="other-scheme"),
    pytest.param("https://file.example.test/$(id)/mcp", None, id="dollar-paren"),
    pytest.param("https://file.example.test/`id`/mcp", None, id="backtick"),
    pytest.param("https://file.example.test/mcp;id", None, id="semicolon"),
    pytest.param(f"https://user:{_SECRET_PASSWORD}@file.example.test/mcp", None, id="userinfo"),
    pytest.param(_LONG_HOST_URL, _LONG_HOST_URL[:197] + "...", id="over-long"),
    pytest.param(FILE_URL, FILE_URL, id="plain"),
]
_RAW_MARKERS = ("\x1b", "\r", "\x7f", "\x9b", "‮", "⁦", "⁩")


def _assert_rendered(text: str, raw: str, shown: str | None) -> None:
    """``text`` names ``raw`` only as ``shown`` (or the placeholder), and holds
    no control or bidirectional character."""
    from kagura_memory._display import NOT_A_PLAIN_URL

    for marker in _RAW_MARKERS:
        assert marker not in text
    assert _SECRET_PASSWORD not in text
    for fragment in ("$(id)", "`id`", "mcp;id"):
        assert fragment not in text
    if shown is None:
        assert NOT_A_PLAIN_URL in text
        assert raw not in text
    else:
        assert shown in text
        if shown != raw:
            assert raw not in text
    _assert_not_in_a_command(text, raw)


def _assert_not_in_a_command(text: str, raw: str) -> None:
    """Neither ``raw`` nor its server base follows a flag or an assignment in ``text``."""
    for value in {raw.strip(), base_url_from_mcp(raw.strip())}:
        if not value:
            continue
        pattern = r"(?:--[\w-]+[ =]|=)['\"]?" + re.escape(value)
        assert re.search(pattern, text) is None, text


@pytest.mark.parametrize(
    "value",
    [
        "https://a.example/mcp\x1b]8;;x\x07",
        "https://a.example/mcp\n",
        "https://a.example/‏mcp",
        "https://a.example/؜mcp",
        "https://a.example/‪mcp",
        "https://a.example/ mcp",
        "https://a.example/　mcp",
        "https://a.example/\x00",
        "https://a.example/\x85",
        "https://a.example/$(id)",
        "https://a.example/${HOME}",
        "https://a.example/`id`",
        "https://a.example/mcp;id",
        "https://a.example/mcp&id",
        "https://a.example/mcp|id",
        "https://a.example/<x>",
        "https://a.example/'x'",
        'https://a.example/"x"',
        "https://a.example/a\\b",
        "https://a.example/(x)",
        "https://a.example/{x}",
        "https://a.example/mcp?x[]=1",
        "https://a.example/*",
        "https://a.example/!x",
        "https://user:pw@a.example/mcp",
        "https://user@a.example/mcp",
        "https://@a.example/mcp",
        "https:///mcp",
        "http://[::1",
        "mailto:x@example.test",
        "",
        None,
        42,
    ],
)
def test_display_url_refuses_what_is_not_a_plain_url(value):
    from kagura_memory._display import display_url

    assert display_url(value) is None


def test_display_url_shows_a_plain_url_whole_and_cuts_a_long_one():
    from kagura_memory._display import DISPLAY_URL_MAX, display_url

    assert display_url(FILE_URL) == FILE_URL
    assert display_url("HTTP://Localhost:8080/mcp?x=1") == "HTTP://Localhost:8080/mcp?x=1"
    exact = "https://e.example/" + "p" * (DISPLAY_URL_MAX - len("https://e.example/"))
    assert display_url(exact) == exact
    cut = display_url(exact + "q")
    assert cut is not None and len(cut) == DISPLAY_URL_MAX and cut.endswith("...")


@pytest.mark.parametrize(
    "value",
    [
        "https://memory.example.test:8443/mcp",
        "http://localhost:8080/mcp",
        "https://memory.example.test/mcp/w/00000000-0000-0000-0000-0000000000aa",
        "https://memory.example.test/mcp?profile=full",
        "https://memory.example.test/~team/mcp",
        "https://memory.example.test/mcp#top",
        "https://memory.example.test/a%20b/mcp",
        "https://memory.example.test/mcp/@scope",
    ],
)
def test_display_url_keeps_a_normal_url(value):
    from kagura_memory._display import display_url

    assert display_url(value) == value


@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
def test_mcp_command_notice_renders_the_file_url(world, monkeypatch, capsys, raw, shown):
    """KAGURA_API_KEY with a .kagura.json mcp_url: the notice names the file's
    value only as rendered; the key still goes to the default URL."""
    monkeypatch.setenv("KAGURA_API_KEY", ENV_KEY)
    _write_kagura_json(world.cwd, {"mcp_url": raw})
    capsys.readouterr()

    assert _via_run_client_command() == (DEFAULT_URL, ENV_KEY)

    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if "./.kagura.json" in line]
    assert len(lines) == 1, err
    _assert_rendered(err, raw, shown)
    assert "KAGURA_MCP_URL" in lines[0]


@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
def test_oauth_notice_login_command_holds_no_file_value(world, capsys, raw, shown):
    """The profile's token keeps the profile's URL; the suggested
    ``kagura auth login`` names --server and says which value goes there,
    never the file's server, whatever the file holds."""
    _save_profile(world)
    _write_kagura_json(world.cwd, {"mcp_url": raw})
    capsys.readouterr()

    assert _via_resolve_cli_auth() == (PROFILE_URL, "oauth")

    err = capsys.readouterr().err
    _assert_rendered(err, raw, shown)
    assert "kagura auth login --server with that server's base URL and --profile default" in err


@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
def test_setup_notice_renders_the_file_url(world, recorded_requests, raw, shown):
    """``setup claude --api-key`` without --mcp-url: the notice that the
    file's mcp_url is not used names it only as rendered; nothing is sent."""
    _write_kagura_json(world.cwd, {"mcp_url": raw})

    result = _setup("--api-key", EXPLICIT_KEY)

    assert result.exit_code != 0
    assert recorded_requests == []
    _assert_rendered(result.output, raw, shown)
    assert "pass --mcp-url with that server's URL" in result.stderr


@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
def test_setup_url_prompt_default_is_rendered(world, monkeypatch, raw, shown):
    """The file's own key and URL: the URL prompt shows the file's URL as a
    default only when it is shown whole, else on a line of its own as
    rendered. Enter still keeps the file's value."""
    from kagura_memory import setup_claude

    kept: list[str] = []

    def stop(url: str, *_a: Any, **_k: Any) -> None:
        kept.append(url)
        raise SystemExit(3)

    monkeypatch.setattr(setup_claude, "_warn_tools_allowlist", stop)
    _write_kagura_json(world.cwd, {"api_key": FILE_KEY, "mcp_url": raw})

    result = _setup_interactive("")

    assert kept == [raw.strip()]
    _assert_rendered(result.output, raw, shown)
    if shown == raw:
        assert f"[{raw}]" in result.output
    else:
        assert "Existing MCP URL:" in result.output


@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
def test_harness_export_refusal_renders_the_file_server(world, raw, shown):
    """The AGENTS.md export refuses a credential for another server; the
    refusal names the file key's server only as rendered."""
    import click

    from kagura_memory.setup_harness import _export_auth

    _write_kagura_json(world.cwd, {"api_key": FILE_KEY, "mcp_url": raw})

    with pytest.raises(click.ClickException) as info:
        _export_auth(None, EXPLICIT_URL)

    message = info.value.message
    base = base_url_from_mcp(raw)
    if shown is None:
        shown_base = None
    elif shown == raw:
        shown_base = base
    else:
        shown_base = base[:197] + "..."
    _assert_rendered(message, base, shown_base)
    assert "explicit.example.test" in message


@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
def test_doctor_check_renders_the_file_url(world, monkeypatch, recorded_requests, raw, shown):
    """The doctor warn check, in its message, its details and ``doctor --json``."""
    monkeypatch.setenv("KAGURA_API_KEY", ENV_KEY)
    _write_kagura_json(world.cwd, {"mcp_url": raw})

    checks, auth = _check_auth(load_config())

    assert auth is not None and auth.mcp_url == DEFAULT_URL
    warned = [c for c in checks if c.status == "warn" and "config_mcp_url" in c.details]
    assert len(warned) == 1
    _assert_rendered(warned[0].message, raw, shown)
    assert warned[0].details["config_mcp_url"] == shown

    result = CliRunner().invoke(cli.main, ["doctor", "--json"])
    report = json.loads(result.stdout)
    _assert_rendered(result.stdout, raw, shown)
    [check] = [c for c in report["checks"] if "config_mcp_url" in c["details"]]
    assert check["details"]["config_mcp_url"] == shown

    text = CliRunner().invoke(cli.main, ["doctor"]).output
    _assert_rendered(text, raw, shown)


@pytest.mark.parametrize("scheme", ["https", "http"])
@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
def test_doctor_https_check_renders_the_url(raw, shown, scheme):
    """The URL doctor's HTTPS check names may be the file key's own mcp_url:
    both its pass and its warn message show it only as rendered."""
    from kagura_memory.doctor import _check_https

    if scheme == "http":
        kept_whole = shown == raw
        raw = raw.replace("https://", "http://", 1)
        if shown is not None:
            shown = raw if kept_whole else raw[:197] + "..."

    check = _check_https(raw)

    _assert_rendered(check.message, raw.strip(), shown)


def test_oauth_notice_names_a_profile_only_when_it_is_plain(world, capsys):
    """The profile name goes into the suggested command only when it is plain."""
    from kagura_memory._auth import _unused_config_url_notice
    from kagura_memory.config import LoadedConfig

    config = LoadedConfig({"mcp_url": FILE_URL}, path=world.cwd / ".kagura.json")
    auth = _OAuthAuth(oauth=None, mcp_url=PROFILE_URL, workspace_id=None, profile="x\x1b[2Jy")  # type: ignore[arg-type]

    notice = _unused_config_url_notice(config, auth)

    assert notice is not None and "\x1b" not in notice
    assert (
        "kagura auth login --server with that server's base URL, and --profile naming this "
        "profile" in notice
    )
    _assert_not_in_a_command(notice, FILE_URL)


@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
def test_setup_connection_error_renders_the_url(raw, shown):
    """Setup's connection failure names the URL it tried, which may be the
    project file's own mcp_url, only as rendered."""
    from kagura_memory.exceptions import KaguraConnectionError
    from kagura_memory.setup_claude import _connection_error

    error = _connection_error(KaguraConnectionError("down"), raw.strip(), None)

    _assert_rendered(error.message, raw, shown)
    assert "docker compose up -d" in error.message


# ---------------------------------------------------------------------------
# A value typed for one command goes only to a server the user names
# ---------------------------------------------------------------------------
#
# The -k resource key of `resource ingest`, `ingest-batch` and `import`, the
# value of `secret put` / `secret rotate` and the secret `secret grant`
# re-encrypts ride on the account credential's requests. Those commands take
# --mcp-url (the credential the chain resolves goes there). Without it, when
# that credential is the api_key of a .kagura.json in the current directory
# and the server is that file's mcp_url (not the default), they stop before
# sending anything. ~/.kagura.json, KAGURA_API_KEY, an OAuth profile and the
# default URL are unchanged.

TYPED_RESOURCE_KEY = "rkey-typed-fake"
TYPED_SECRET = "typed-secret-value-fake"

_TYPED_COMMANDS = (
    "resource ingest",
    "resource ingest-batch",
    "resource import",
    "secret put",
    "secret rotate",
    "secret grant",
)
_TYPED_NAMES = {
    "resource ingest": "the resource key (-k)",
    "resource ingest-batch": "the resource key (-k)",
    "resource import": "the resource key (-k)",
    "secret put": "the secret's value",
    "secret rotate": "the secret's new value",
    "secret grant": "the secret",
}


@pytest.fixture
def typed_requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """Every request any httpx client would send; none leaves. Answers 401."""
    seen: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        seen.append(request)
        return httpx.Response(401, json={"error": "recorded, not sent"}, request=request)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected sync request to {request.url}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    return seen


def _typed_args(command: str, tmp: Path) -> tuple[list[str], str | None]:
    """argv and stdin for ``command``, with its typed value."""
    if command.startswith("secret"):
        pytest.importorskip("kagura_memory.secrets.cli")
    if command == "resource ingest":
        args = ["--doc-id", "d1", "-p", '{"a": 1}']
        return ["resource", "ingest", "-r", "products", "-k", TYPED_RESOURCE_KEY, *args], None
    if command == "resource ingest-batch":
        events = tmp / "events.json"
        events.write_text(json.dumps([{"op": "upsert", "doc_id": "d1"}]), encoding="utf-8")
        argv = ["resource", "ingest-batch", "-r", "products", "-k", TYPED_RESOURCE_KEY]
        return [*argv, "-f", str(events)], None
    if command == "resource import":
        rows = tmp / "rows.jsonl"
        rows.write_text('{"name": "Widget"}\n', encoding="utf-8")
        argv = ["resource", "import", "-r", "products", "-k", TYPED_RESOURCE_KEY]
        return [*argv, "-f", str(rows)], None
    if command == "secret put":
        return ["secret", "put", "db"], TYPED_SECRET + "\n"
    if command == "secret rotate":
        return ["secret", "rotate", "db"], TYPED_SECRET + "\n"
    assert command == "secret grant"
    return ["secret", "grant", "db", "--to", "pubkey-1"], None


def _invoke_typed(monkeypatch: pytest.MonkeyPatch, command: str, tmp: Path, *extra: str) -> Any:
    argv, stdin = _typed_args(command, tmp)
    if command.startswith("secret"):
        # No keychain: every secret command here stops at the recorded 401
        # before it uses the key.
        monkeypatch.setattr(
            "kagura_memory.secrets.cli._make_key_manager", lambda profile="default": object()
        )
        monkeypatch.setattr("kagura_memory.secrets.cli._stdin_isatty", lambda: False)
    return CliRunner().invoke(cli.main, [*argv, *extra], input=stdin)


def _bearer(cred: str) -> str:
    return f"Bearer {PROFILE_TOKEN if cred == 'oauth' else cred}"


def _typed_refused(cred: str, url: str) -> bool:
    """Only a working-directory .kagura.json api_key with its own mcp_url."""
    return _expected("resource_client", cred, url) == (FILE_KEY, FILE_URL)


def _assert_refusal(result: Any, command: str, shown: str | None, requests: list) -> None:
    from kagura_memory._display import NOT_A_PLAIN_URL

    assert result.exit_code == 1, result.output
    assert requests == []
    out = result.output
    assert f"{_TYPED_NAMES[command]} was not sent" in out
    assert "./.kagura.json in the current directory" in out
    assert "pass --mcp-url with that server's URL" in out
    assert out.count(shown or NOT_A_PLAIN_URL) == 1, out
    assert TYPED_RESOURCE_KEY not in out and TYPED_SECRET not in out
    assert FILE_KEY not in out


def test_every_command_taking_a_typed_value_has_mcp_url():
    """The commands that send a value typed for the call all take --mcp-url,
    and so does every command with a -k/--api-key option but setup claude
    (whose --api-key goes to its own --mcp-url or the URL typed at the prompt)."""
    pytest.importorskip("kagura_memory.secrets.cli")

    def walk(cmd: Any, path: tuple[str, ...]):
        yield path, cmd
        for name, sub in getattr(cmd, "commands", {}).items():
            yield from walk(sub, (*path, name))

    commands = {" ".join(path): cmd for path, cmd in walk(cli.main, ())}
    with_api_key = {
        name for name, cmd in commands.items() if any(p.name == "api_key" for p in cmd.params)
    }
    assert with_api_key == {"resource ingest", "resource ingest-batch", "resource import"} | {
        "setup claude"
    }
    for name in _TYPED_COMMANDS:
        params = {p.name: p for p in commands[name].params}
        assert "mcp_url" in params, name
        assert params["mcp_url"].metavar == "URL"


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_without_mcp_url(
    world, monkeypatch, typed_requests, tmp_path, command, cred, url
):
    """Without --mcp-url: refused only for a working-directory .kagura.json
    api_key with its own mcp_url; every other cell sends to the credential's
    own URL, as before."""
    _arrange(world, monkeypatch, cred, url)
    expected_cred, expected_url = _expected("resource_client", cred, url)

    result = _invoke_typed(monkeypatch, command, tmp_path)

    if _typed_refused(cred, url):
        _assert_refusal(result, command, FILE_URL, typed_requests)
        return
    assert "was not sent" not in result.output
    assert typed_requests, result.output
    for request in typed_requests:
        assert str(request.url).startswith(base_url_from_mcp(expected_url) + "/"), request.url
        assert request.headers["authorization"] == _bearer(expected_cred)


@pytest.mark.parametrize(("cred", "url"), list(_CELLS))
@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_with_mcp_url(world, monkeypatch, typed_requests, tmp_path, command, cred, url):
    """--mcp-url: the credential the chain resolves goes there, whichever
    source won, and nothing is refused."""
    _arrange(world, monkeypatch, cred, url)
    expected_cred, _ = _expected("resource_client", cred, url)

    result = _invoke_typed(monkeypatch, command, tmp_path, "--mcp-url", EXPLICIT_URL)

    assert "was not sent" not in result.output
    assert typed_requests, result.output
    for request in typed_requests:
        assert str(request.url).startswith(base_url_from_mcp(EXPLICIT_URL) + "/"), request.url
        assert request.headers["authorization"] == _bearer(expected_cred)
    # The file's URL is not named: the user chose the server.
    assert "file.example.test" not in result.stderr


def test_typed_resource_key_goes_only_to_the_named_server(
    world, monkeypatch, typed_requests, tmp_path
):
    """The -k key travels in the resource header of the request to --mcp-url."""
    _arrange(world, monkeypatch, "file_key_only", "file")

    _invoke_typed(monkeypatch, "resource ingest", tmp_path, "--mcp-url", EXPLICIT_URL)

    assert typed_requests
    for request in typed_requests:
        assert request.url.host == "explicit.example.test"
        assert request.headers["x-resource-api-key"] == TYPED_RESOURCE_KEY


@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_blank_mcp_url_is_no_url(world, monkeypatch, typed_requests, tmp_path, command):
    _arrange(world, monkeypatch, "file_key_only", "file")

    result = _invoke_typed(monkeypatch, command, tmp_path, "--mcp-url", "  ")

    _assert_refusal(result, command, FILE_URL, typed_requests)


@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_from_home_directory_file_is_unchanged(
    world, monkeypatch, typed_requests, tmp_path, command
):
    """Run from the home directory, ./.kagura.json is the user's own
    ~/.kagura.json: its key goes to its URL as before."""
    _write_kagura_json(world.home, {"api_key": FILE_KEY, "mcp_url": HOME_FILE_URL})
    monkeypatch.chdir(world.home)

    result = _invoke_typed(monkeypatch, command, tmp_path)

    assert "was not sent" not in result.output
    assert typed_requests, result.output
    for request in typed_requests:
        assert str(request.url).startswith(base_url_from_mcp(HOME_FILE_URL) + "/")
        assert request.headers["authorization"] == f"Bearer {FILE_KEY}"


@pytest.mark.parametrize("file_url", [DEFAULT_URL, DEFAULT_URL + "/"])
@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_to_the_default_url_is_unchanged(
    world, monkeypatch, typed_requests, tmp_path, command, file_url
):
    """A working-directory file whose mcp_url is the default does not choose the server."""
    _write_kagura_json(world.cwd, {"api_key": FILE_KEY, "mcp_url": file_url})

    result = _invoke_typed(monkeypatch, command, tmp_path)

    assert "was not sent" not in result.output
    assert typed_requests, result.output
    for request in typed_requests:
        assert request.url.host == "memory.kagura-ai.com"


@pytest.mark.parametrize("command", ["secret put", "secret rotate"])
def test_typed_secret_is_refused_before_it_is_read(
    world, monkeypatch, typed_requests, tmp_path, command
):
    """put and rotate stop before asking for the value."""
    secrets_cli = pytest.importorskip("kagura_memory.secrets.cli")
    _arrange(world, monkeypatch, "file_key_only", "file")

    def never(_from_file: Any) -> bytes:
        raise AssertionError("the value was read")

    monkeypatch.setattr(secrets_cli, "_read_secret_value", never)

    result = _invoke_typed(monkeypatch, command, tmp_path)

    _assert_refusal(result, command, FILE_URL, typed_requests)


@pytest.mark.parametrize(("raw", "shown"), _FILE_VALUES)
@pytest.mark.parametrize("command", ["resource ingest", "secret put"])
def test_typed_refusal_renders_the_file_url(
    world, monkeypatch, typed_requests, tmp_path, command, raw, shown
):
    """The refusal names the file's mcp_url once, only as rendered, and never
    inside the remedy."""
    _write_kagura_json(world.cwd, {"api_key": FILE_KEY, "mcp_url": raw})

    result = _invoke_typed(monkeypatch, command, tmp_path)

    _assert_refusal(result, command, shown, typed_requests)
    _assert_rendered(result.output, raw, shown)


def test_typed_refusal_needs_a_loaded_working_directory_file(world):
    """Library-side: a plain mapping, a home file and other sources never refuse."""
    from kagura_memory._auth import _StaticAuth, _typed_secret_refusal
    from kagura_memory.config import LoadedConfig

    file_auth = _StaticAuth(api_key=FILE_KEY, mcp_url=FILE_URL, source="config")
    here = LoadedConfig({"api_key": FILE_KEY, "mcp_url": FILE_URL}, path=world.cwd / ".kagura.json")
    home = LoadedConfig(
        {"api_key": FILE_KEY, "mcp_url": FILE_URL}, path=world.home / ".kagura.json"
    )

    assert _typed_secret_refusal(here, file_auth, "x") is not None
    assert _typed_secret_refusal(dict(here), file_auth, "x") is None
    assert _typed_secret_refusal(home, file_auth, "x") is None
    for source in ("env", "explicit"):
        other = _StaticAuth(api_key=ENV_KEY, mcp_url=FILE_URL, source=source)  # type: ignore[arg-type]
        assert _typed_secret_refusal(here, other, "x") is None


def _link_kagura_json(world: World, tmp_path: Path, layout: str) -> None:
    """./.kagura.json as a link to a file holding a key and a non-default URL."""
    data = {"api_key": FILE_KEY, "mcp_url": FILE_URL}
    if layout == "sub":
        target = world.cwd / "conf" / "k.json"
    elif layout == "outside":
        target = tmp_path / "outside" / "k.json"
    else:  # "home": the user's own ~/.kagura.json, reached from another directory
        target = world.home / ".kagura.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data), encoding="utf-8")
    (world.cwd / ".kagura.json").symlink_to(target)


@pytest.mark.parametrize("env_url", [None, ENV_URL])
@pytest.mark.parametrize("layout", ["sub", "outside", "home"])
@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_through_a_linked_kagura_json_is_refused(
    world, monkeypatch, typed_requests, tmp_path, command, layout, env_url
):
    """A ./.kagura.json that links elsewhere was still read from the current
    directory, which chose it: refused like a plain file, wherever the link
    points (the TypeScript SDK compares directories the same way)."""
    _link_kagura_json(world, tmp_path, layout)
    if env_url is not None:
        monkeypatch.setenv("KAGURA_MCP_URL", env_url)

    result = _invoke_typed(monkeypatch, command, tmp_path)

    _assert_refusal(result, command, FILE_URL, typed_requests)


@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_through_a_linked_kagura_json_with_mcp_url(
    world, monkeypatch, typed_requests, tmp_path, command
):
    _link_kagura_json(world, tmp_path, "sub")

    result = _invoke_typed(monkeypatch, command, tmp_path, "--mcp-url", EXPLICIT_URL)

    assert "was not sent" not in result.output
    assert typed_requests, result.output
    for request in typed_requests:
        assert request.url.host == "explicit.example.test"


@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_from_a_link_to_the_home_directory_is_unchanged(
    world, monkeypatch, typed_requests, tmp_path, command
):
    """A working directory that is a link to home is the home directory."""
    _write_kagura_json(world.home, {"api_key": FILE_KEY, "mcp_url": HOME_FILE_URL})
    link = tmp_path / "home-link"
    link.symlink_to(world.home, target_is_directory=True)
    monkeypatch.chdir(link)

    result = _invoke_typed(monkeypatch, command, tmp_path)

    assert "was not sent" not in result.output
    assert typed_requests, result.output
    for request in typed_requests:
        assert str(request.url).startswith(base_url_from_mcp(HOME_FILE_URL) + "/")


# ---------------------------------------------------------------------------
# Which file's api_key a typed-value command runs under
# ---------------------------------------------------------------------------
#
# The same six commands, run from a project folder whose own .kagura.json holds
# the account's api_key (no mcp_url, the default one, or --mcp-url naming the
# server), send the typed value under that key. That is a normal setup, so it is
# not refused; one line on stderr, before anything is sent or read, says which
# file's api_key is the account. These commands rank the file's key last
# (KAGURA_API_KEY > OAuth profile > .kagura.json), so the line is printed only
# when neither of those resolves.

ACCOUNT_NOTE = (
    "Note: this command runs under the api_key in ./.kagura.json (current directory); "
    "the value you give goes to that account. To use another account, run it from a "
    "directory without a .kagura.json api_key."
)
_REQUEST_MARK = "<<request sent>>"
_VALUE_MARK = "<<value read>>"

# Where the .kagura.json holding the cell's api_key / mcp_url lives: the current
# directory, the home directory (run from elsewhere), or the home directory run
# from home (so ./.kagura.json is ~/.kagura.json).
_NOTE_LOCATIONS = ("cwd", "home", "cwd_is_home")
# The file's mcp_url: none, the default (with and without a trailing slash), or
# another server.
_NOTE_FILE_URLS = ("none", "default", "default_slash", "other")
_NOTE_FILE_URL_VALUE = {
    "none": None,
    "default": DEFAULT_URL,
    "default_slash": DEFAULT_URL + "/",
    "other": FILE_URL,
}


@pytest.fixture
def marked_requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """Like ``typed_requests``, and each request writes a mark on stderr, so a
    test can tell what was printed before the first one. None leaves."""
    import sys

    seen: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        if not seen:
            sys.stderr.write(_REQUEST_MARK + "\n")
        seen.append(request)
        return httpx.Response(401, json={"error": "recorded, not sent"}, request=request)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected sync request to {request.url}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    return seen


def _arrange_note_cell(
    world: World, monkeypatch: pytest.MonkeyPatch, cred: str, location: str, file_url: str
) -> None:
    """One credential source x file location x file mcp_url cell."""
    if not cred.endswith("_only"):
        _save_profile(world)
    if cred in ("env_key", "env_key_blank_file_key", "file_key_and_env_key_only"):
        monkeypatch.setenv("KAGURA_API_KEY", ENV_KEY)
    data: dict[str, Any] = {}
    if cred == "env_key_blank_file_key":
        data["api_key"] = "   "
    elif cred in ("file_key", "file_key_only", "file_key_and_env_key_only"):
        data["api_key"] = FILE_KEY
    if (url := _NOTE_FILE_URL_VALUE[file_url]) is not None:
        data["mcp_url"] = url
    if data:
        _write_kagura_json(world.cwd if location == "cwd" else world.home, data)
    if location == "cwd_is_home":
        monkeypatch.chdir(world.home)


def _note_account(cred: str) -> str:
    """The credential these commands resolve: KAGURA_API_KEY > profile > file key."""
    if cred in ("env_key", "env_key_blank_file_key", "file_key_and_env_key_only"):
        return ENV_KEY
    if cred in ("oauth", "file_key"):
        return "oauth"
    assert cred == "file_key_only"
    return FILE_KEY


def _assert_no_key_in(result: Any) -> None:
    out = result.output
    for value in (FILE_KEY, ENV_KEY, PROFILE_TOKEN, TYPED_RESOURCE_KEY, TYPED_SECRET):
        assert value not in out, value
    assert "file-key" not in out and "kagura_" not in out


@pytest.mark.parametrize("with_mcp_url", [False, True], ids=["no-mcp-url", "mcp-url"])
@pytest.mark.parametrize("file_url", _NOTE_FILE_URLS)
@pytest.mark.parametrize("location", _NOTE_LOCATIONS)
@pytest.mark.parametrize("cred", _CREDS)
@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_account_note(
    world, monkeypatch, marked_requests, tmp_path, command, cred, location, file_url, with_mcp_url
):
    """The note is on stderr exactly once, before the first request, when the
    account is the api_key of a current-directory .kagura.json and the command
    is not refused; never otherwise. stdout and the requests do not change."""
    _arrange_note_cell(world, monkeypatch, cred, location, file_url)
    account = _note_account(cred)
    extra = ("--mcp-url", EXPLICIT_URL) if with_mcp_url else ()

    result = _invoke_typed(monkeypatch, command, tmp_path, *extra)

    from_here = location == "cwd" and account == FILE_KEY
    if from_here and file_url == "other" and not with_mcp_url:
        _assert_refusal(result, command, FILE_URL, marked_requests)
        assert ACCOUNT_NOTE not in result.output
        assert "runs under the api_key" not in result.output
        return

    assert "was not sent" not in result.output
    assert marked_requests, result.output
    for request in marked_requests:
        assert request.headers["authorization"] == _bearer(account)
    assert ACCOUNT_NOTE not in result.stdout
    if from_here:
        assert result.stderr.count(ACCOUNT_NOTE) == 1, result.stderr
        assert result.stderr.count("runs under the api_key") == 1
        assert result.stderr.index(ACCOUNT_NOTE) < result.stderr.index(_REQUEST_MARK)
        # The note is a line of its own.
        assert ACCOUNT_NOTE + "\n" in result.stderr
    else:
        assert "runs under the api_key" not in result.output
    _assert_no_key_in(result)


@pytest.mark.parametrize("with_mcp_url", [False, True], ids=["no-mcp-url", "mcp-url"])
@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_account_note_leaves_stdout_unchanged(
    world, monkeypatch, marked_requests, tmp_path, command, with_mcp_url
):
    """stdout is byte-identical with and without the note."""
    pytest.importorskip("kagura_memory.secrets.cli")
    _arrange_note_cell(world, monkeypatch, "file_key_only", "cwd", "none")
    extra = ("--mcp-url", EXPLICIT_URL) if with_mcp_url else ()

    with_note = _invoke_typed(monkeypatch, command, tmp_path, *extra)
    first = list(marked_requests)
    marked_requests.clear()
    for where in ("kagura_memory.cli", "kagura_memory.secrets.cli"):
        monkeypatch.setattr(f"{where}._typed_value_account_note", lambda *a, **k: None)
    without = _invoke_typed(monkeypatch, command, tmp_path, *extra)

    assert ACCOUNT_NOTE in with_note.stderr
    assert ACCOUNT_NOTE not in without.output
    assert with_note.stdout_bytes == without.stdout_bytes
    assert with_note.exit_code == without.exit_code
    assert [str(r.url) for r in first] == [str(r.url) for r in marked_requests]
    assert with_note.stderr.replace(ACCOUNT_NOTE + "\n", "", 1) == without.stderr


@pytest.mark.parametrize("command", ["secret put", "secret rotate"])
def test_typed_value_account_note_comes_before_the_value_is_read(
    world, monkeypatch, marked_requests, tmp_path, command
):
    """put and rotate print the note before they read (or prompt for) the value."""
    import sys

    secrets_cli = pytest.importorskip("kagura_memory.secrets.cli")
    _arrange_note_cell(world, monkeypatch, "file_key_only", "cwd", "default")

    def read(_from_file: Any) -> bytes:
        sys.stderr.write(_VALUE_MARK + "\n")
        return TYPED_SECRET.encode()

    monkeypatch.setattr(secrets_cli, "_read_secret_value", read)

    result = _invoke_typed(monkeypatch, command, tmp_path)

    assert result.stderr.count(ACCOUNT_NOTE) == 1, result.stderr
    assert result.stderr.index(ACCOUNT_NOTE) < result.stderr.index(_VALUE_MARK)
    assert result.stderr.index(_VALUE_MARK) < result.stderr.index(_REQUEST_MARK)


@pytest.mark.parametrize("layout", ["sub", "outside"])
@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_account_note_through_a_linked_kagura_json(
    world, monkeypatch, marked_requests, tmp_path, command, layout
):
    """A ./.kagura.json that links elsewhere counts as the current directory's,
    as for the refusal; the note names ./.kagura.json, not the link's target."""
    _link_kagura_json(world, tmp_path, layout)

    result = _invoke_typed(monkeypatch, command, tmp_path, "--mcp-url", EXPLICIT_URL)

    assert result.stderr.count(ACCOUNT_NOTE) == 1, result.stderr
    assert "k.json" not in result.output
    _assert_no_key_in(result)


@pytest.mark.parametrize("command", _TYPED_COMMANDS)
def test_typed_value_account_note_not_from_a_link_to_home(
    world, monkeypatch, marked_requests, tmp_path, command
):
    """A ./.kagura.json reached through a link to home is ~/.kagura.json."""
    _link_kagura_json(world, tmp_path, "home")
    # The home file holds the key and the default URL, so nothing is refused.
    (world.home / ".kagura.json").write_text(json.dumps({"api_key": FILE_KEY}), encoding="utf-8")
    link = tmp_path / "home-link"
    link.symlink_to(world.home, target_is_directory=True)
    monkeypatch.chdir(link)

    result = _invoke_typed(monkeypatch, command, tmp_path)

    assert marked_requests, result.output
    assert "runs under the api_key" not in result.output


def test_typed_value_account_note_is_not_printed_by_other_commands(
    world, monkeypatch, marked_requests, tmp_path
):
    """Commands that send no typed value say nothing about the file's key."""
    secrets_cli = pytest.importorskip("kagura_memory.secrets.cli")
    _arrange_note_cell(world, monkeypatch, "file_key_only", "cwd", "none")
    monkeypatch.setattr(secrets_cli, "_make_key_manager", lambda profile="default": object())
    runner = CliRunner()

    for argv in (
        ["resource", "tokens", "list"],
        ["resource", "stats", "-r", "products"],
        ["secret", "list"],
        ["secret", "pubkeys"],
        ["secret", "revoke", "db", "--to", "pubkey-1"],
    ):
        result = runner.invoke(cli.main, argv)
        assert marked_requests, (argv, result.output)
        assert "runs under the api_key" not in result.output, argv
        marked_requests.clear()


def test_typed_value_account_note_helper(world):
    """Library-side: only a loaded current-directory file's own key, never the
    key itself or its length."""
    from kagura_memory._auth import _StaticAuth, _typed_value_account_note
    from kagura_memory.config import LoadedConfig

    file_auth = _StaticAuth(api_key=FILE_KEY, mcp_url=DEFAULT_URL, source="config")
    here = LoadedConfig({"api_key": FILE_KEY}, path=world.cwd / ".kagura.json")
    home = LoadedConfig({"api_key": FILE_KEY}, path=world.home / ".kagura.json")

    assert _typed_value_account_note(here, file_auth) == ACCOUNT_NOTE
    assert _typed_value_account_note(dict(here), file_auth) is None
    assert _typed_value_account_note(home, file_auth) is None
    for source in ("env", "explicit"):
        other = _StaticAuth(api_key=ENV_KEY, mcp_url=DEFAULT_URL, source=source)  # type: ignore[arg-type]
        assert _typed_value_account_note(here, other) is None
    oauth = _OAuthAuth(oauth=None, mcp_url=PROFILE_URL, workspace_id=None, profile="default")  # type: ignore[arg-type]
    assert _typed_value_account_note(here, oauth) is None
    assert str(len(FILE_KEY)) not in ACCOUNT_NOTE
