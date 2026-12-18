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
        login = f"kagura auth login --server {base_url_from_mcp(_FILE_URL_OF[url])}"
        assert f"{login} --profile default" in line
    else:
        assert expected_cred == ENV_KEY
        assert "KAGURA_API_KEY" in line and "KAGURA_MCP_URL" in line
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
