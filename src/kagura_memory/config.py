"""Configuration loading for Kagura Memory SDK."""

import json
import os
from pathlib import Path
from typing import Any


class LoadedConfig(dict[str, Any]):
    """What :func:`load_config` returns: the settings and the file they came from.

    ``path`` is the ``.kagura.json`` that was read, or ``None`` when neither
    file exists and the settings come from the environment. A ``mcp_url``
    read from a file belongs to that file's ``api_key`` only (see
    :func:`kagura_memory._auth._config_credential`).
    """

    def __init__(self, data: dict[str, Any] | None = None, *, path: Path | None = None):
        super().__init__(data or {})
        self.path = path


def load_config() -> dict[str, Any]:
    """
    Load configuration from .kagura.json or environment variables.

    Search order:
    1. ./.kagura.json (current directory)
    2. ~/.kagura.json (home directory)
    3. Environment variables (KAGURA_API_KEY, KAGURA_MCP_URL, KAGURA_MODEL)

    The first one found is used whole; they are never merged. A file's
    ``mcp_url`` is only used together with that same file's ``api_key``:
    ``KAGURA_API_KEY`` goes to ``KAGURA_MCP_URL`` (else the default) and an
    OAuth profile's token to the profile's stored URL, whatever the file says.

    Returns:
        A :class:`LoadedConfig` (a dict) with keys such as api_key, mcp_url,
        model, context_id, llm_api_key; its ``path`` is the file read.
    """
    config: Any = {}
    path: Path | None = None

    # 1. Try current directory
    local_config = Path(".kagura.json")
    if local_config.exists():
        try:
            config = json.loads(local_config.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(
                f"Invalid JSON or encoding in .kagura.json (expected UTF-8): {e}"
            ) from e
        path = local_config.absolute()
    # 2. Try home directory if not found locally
    elif (home_config := Path.home() / ".kagura.json").exists():
        try:
            config = json.loads(home_config.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(
                f"Invalid JSON or encoding in ~/.kagura.json (expected UTF-8): {e}"
            ) from e
        path = home_config
    # 3. Fall back to environment variables
    else:
        config = {
            "api_key": os.getenv("KAGURA_API_KEY", ""),
            "mcp_url": os.getenv("KAGURA_MCP_URL", "https://memory.kagura-ai.com/mcp"),
            "model": os.getenv("KAGURA_MODEL", "gpt-5.4-nano"),
            "context_id": os.getenv("KAGURA_CONTEXT_ID"),
        }

    # C-2: Don't write LLM API key to os.environ (leaks to subprocesses).
    # Instead, keep llm_api_key in config dict and pass it explicitly
    # to litellm.acompletion(api_key=...) in agent.py.

    if not isinstance(config, dict):
        # A file holding JSON that is not an object is returned as it is, as
        # before: callers report it.
        return config  # type: ignore[return-value]
    return LoadedConfig(config, path=path)
