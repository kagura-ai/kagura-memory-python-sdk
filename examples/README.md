# Examples

Runnable scripts for the Kagura Memory SDK clients. All read credentials
from the environment:

```bash
export KAGURA_API_KEY="kagura_..."
export KAGURA_MCP_URL="http://localhost:8080/mcp/w/{workspace_id}"
uv run python examples/<script>.py
```

| Script | Client | Shows |
|--------|--------|-------|
| [`client_basics.py`](client_basics.py) | `KaguraClient` | remember / recall / explore / reference / forget |
| [`client_advanced.py`](client_advanced.py) | `KaguraClient` | recall filters, cross-context recall, `list_tags` (+ `with_tags` drill-down), `recall_nearby` + `list_memories` bbox (WHERE axis), `update_memory`, supersede/history, `get_usage`, `get_memory_stats`, `find_duplicates`, `merge_contexts` |
| [`agent_bootstrap.py`](agent_bootstrap.py) | `KaguraClient` / `AgentsClient` | one-call agent session-start rehydration (`get_agent_bootstrap`, MCP + REST; server v0.49.0+) |
| [`resource_tokens.py`](resource_tokens.py) | `ResourceClient` | resource setup, token lifecycle, single + batch event ingestion |
| [`files_upload.py`](files_upload.py) | `FilesClient` | upload (bytes + dedup), `download_url`, `list`, `delete` |
| [`store_turns.py`](store_turns.py) | `KaguraClient` | sends finished conversation turns only while the context's `store_turns` block says `send`, and stops on `store_turns_off`, `store_turns_paused` or a turn-pool quota (server v0.193.0+; reads `KAGURA_CONTEXT_ID` too) |
| [`operation_history.py`](operation_history.py) | `WorkspaceClient` | session-only operation history, paged by cursor (server v0.154.0+; reads `KAGURA_SERVER` / `KAGURA_SESSION_COOKIE` / `KAGURA_WORKSPACE_ID` instead of an API key) |
| [`ingest_pdf.py`](ingest_pdf.py) | `FileIngestor` | PDF → overview + section memories + file archive |
| [`ingest_documents.py`](ingest_documents.py) | `FileIngestor` | text/Markdown/HTML/DOCX/XLSX/PPTX/EPUB → memory graph |
| [`ingest_audio.py`](ingest_audio.py) | `FileIngestor` | audio/video → transcript → memory graph |
| [`ingest_youtube.py`](ingest_youtube.py) | `FileIngestor` | YouTube captions → memory graph |
| [`ingest_rendered_url.py`](ingest_rendered_url.py) | `FileIngestor` | JS-rendered web page → memory graph |

`ingest_pdf.py` needs the ingest extras (`pip install 'kagura-memory[ingest-pdf]'`)
and a text-LLM key (`ANTHROPIC_API_KEY` for the default `claude` provider).
`ingest_documents.py` works with any supported format — install the matching
extra (or `[ingest-all]`); plain text / Markdown need only the base
`[ingest]` extra (which carries `litellm` for summarization since v0.37.0).
`client_advanced.py` spans several server floors: `list_tags()` needs
memory-cloud v0.15.4+, its `with_tags` drill-down v0.17.2+, supersede
(`supersedes` / `include_superseded`) v0.45.0+, `recall_nearby` /
`details.location` v0.53.0+, and the `list_memories` bbox v0.54.0+ (an older
server ignores the bbox and returns an unfiltered page instead of failing).
Against an older server the other version-gated calls raise
`KaguraConnectionError` ("MCP error: Tool not found") — note the type:
MCP-level errors surface as a *connection* error even though nothing is wrong
with the connection. It subclasses `KaguraError`. The script does not catch them, so it
stops at the first unsupported call. Run it against a current server, or drop
the blocks your server predates. The WHERE-axis block writes two demo memories
and forgets them in a `finally`, so an early failure there still leaves no residue.

`SecretClient` (zero-knowledge secrets) has no standalone script — it is
CLI-first, since real use needs OS-keychain key custody and the put/get/grant
misuse guards. Drive it with `kagura secret` (needs the `[secret]` extra and
memory-cloud v0.39.0+); see the
[`kagura secret`](../README.md#zero-knowledge-secrets-kagura-secret) and
[`SecretClient`](../README.md#secretclient--zero-knowledge-secrets) sections of
the main README.
