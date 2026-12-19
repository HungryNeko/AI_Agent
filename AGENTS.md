# AI Agent Repository Guide

This file is development context for coding agents working on this repository. It is
not runtime memory for the AI Agent application. Application memory lives under
`data/memory` and `backend/runtime/user_data/memory`.

## Project purpose

This is a learning-oriented but fairly complete local AI agent application. It combines:

- a Python 3.11+ FastAPI backend;
- a LangGraph tool-calling conversation loop;
- an OpenAI-compatible Chat Completions client;
- a React/Vite frontend;
- persistent conversations, uploads, local RAG, MCP connections, configurable tools,
  scheduled automations, and project-scoped file editing.

The product UI has seven main areas: Chat, Data, Model Config, Automation, MCP, Tools,
and Settings. Chinese is the default UI language.

Where a setting lives: what changes from message to message stays next to the composer (conversation mode, web access,
security level, approval mode, model and thinking); everything set once is on the Settings page. A setting is edited in
one place only.

## High-level request flow

```text
React UI
  -> POST /api/chat/stream (SSE)
  -> agent.server.build_chat_state()
  -> agent.graph.stream_turn()
  -> first_state
  -> conversation_begin
  -> assistant_step
       -> conversation_end                 when the model gives a final answer
       -> tool_call -> assistant_step      when the model emits tool_calls
       -> tool_error -> assistant_step     when parsing/execution needs correction
  -> save the turn's events to the SQLite database (backend/runtime/app.db)
```

The graph uses native OpenAI-compatible `tools` and `tool_calls`. Do not replace this
with model-written JSON embedded in normal assistant text. The graph has no persistent
LangGraph checkpointer: the frontend carries the public chat state between turns, and
the server separately saves the full conversation (header row + numbered events) in SQLite.

## Important paths

### Backend

- `backend/agent/graph.py`: canonical agent state, LangGraph nodes, routing, streaming
  event conversion, tool budgets, and approval hooks.
- `backend/agent/server.py`: FastAPI app and all `/api/*` endpoints.
- `backend/agent/llm.py`: one OpenAI-compatible `/chat/completions` request.
- `backend/agent/config.py`: model/provider config plus `.env` loading.
- `backend/agent/session_store.py`: one JSON file per saved conversation and context
  compression.
- `backend/agent/subagents.py` / `backend/agent/wakeups.py` / `backend/agent/runs.py`: parallel sub-agents,
  the per-conversation turn gate, live event bus, wake-up turns, and the cancel/pause registries. User turns
  and wake turns share one gate per conversation; saved chat state carries a `rev` so a client that missed a
  wake turn cannot overwrite its history.
- `backend/agent/automation_runner.py`: background scheduler started and stopped by the
  FastAPI lifespan.
- `backend/agent/reviewer.py`: optional AI review for high-risk tool requests.
- `backend/prompts/`: fixed system/tool rules and small per-turn dynamic context.
- `backend/tools/request/`: tool schemas (`schemas*.py`), one parser per tool (`parse.py`), `dispatch.py` (which tools a
  conversation gets, tool calls to requests), `types.py` (`ToolRequest`).
- `backend/tools/settings.py`: backend-only tool modes, limits, and paths.
- `backend/tools/executor.py`: central dispatcher and tool-result formatting.
- `backend/tools/rag/`: the RAG package (chunking, contextual retrieval, BM25, vectors, fusion, reranking, index, search).
- Tools by feature, one folder each: `tools/files/` (reader, editor, lock), `tools/web/` (search, curl, native), `tools/code/`
  (python, procs, bridge, custom tools, parameters), `tools/chat/` (question, approval, plan, todo), `tools/app/`
  (automation, settings tool, models, history), `tools/mcp/` (tool, config, sessions, files, images, paths),
  `tools/memory/` (see below). A complex feature is a folder of small single-purpose modules, never one long file.

### Frontend

- `frontend/src/main.jsx`: the small React application bootstrap.
- `frontend/src/App.jsx`: the React UI, API calls, SSE parsing, conversation state,
  uploads, mentions, settings, automation, and MCP configuration.
- `frontend/src/PackagesView.jsx` (Libraries page), `FilesPane.jsx` (the chat's Files sidebar), `MemoryPanel.jsx`, `RagPanel.jsx`;
  `styles/mobile.css` is the phone layout (under 760px, made to sit inside another system: one top row with a menu button and the conversation name, the page menu folded behind that button, no frames, side panels as drawers, composer tools folded). Test it with real input events (Edge DevTools protocol), not with `element.click()`.
- `frontend/src/ui.jsx`: shared UI primitives: `PopPill` (pill button + popover), `Pill`, `MenuItem`, `StepSlider`,
  `Segmented`, and the resizable panes (`usePane`, `Resizer`, `splitColumns`; widths and collapsed state are kept in
  localStorage).
- `frontend/src/styles.css` imports `styles/tokens.css` (every colour; light/dark/system), `base.css`, `chat.css` and
  `pages.css`. Components never hardcode a colour: use the tokens so both themes stay in step.
- `frontend/vite.config.js`: Vite runs on `127.0.0.1:5173`; `/api` proxies to
  `http://127.0.0.1:8012` unless `VITE_BACKEND_PROXY` overrides it.

### Versioned data and local runtime data

- `data/api_configs.example.json`, `data/settings.example.json`,
  `data/instruction.example.md`, and `data/mcp/servers.example.json`: tracked safe
  templates. The corresponding non-example files and all `*.local.json` overrides are
  local-only and ignored by Git.
- `data/knowledge`, `data/memory`, `data/skills`: system RAG source locations. Local
  memory Markdown is ignored by Git; developer-maintained skills use
  `data/skills/<name>/SKILL.md`.
- `backend/runtime/user_data/{knowledge,memory,skills}`: UI-editable user RAG data,
  ignored by Git.
- `backend/runtime/app.db`: SQLite (WAL, mode 0600): conversations + their events, automations + run records. Only
  `backend/agent/db/` writes SQL; `agent/session_store.py` is the facade for conversations.
- `backend/runtime/conversations/<id>/`: everything one conversation owns, deleted with it (`uploads/`, `parameters/`,
  `workspace/`, `runs/`, `mcp/`, `subagents/`); `agent/layout.py` defines the layout. `backend/runtime/uploads` only holds
  uploads of no conversation (a document staged on the Data page). Memory, knowledge and skills are never conversation
  files: deleting a conversation does not touch them.
- `backend/runtime/legacy/`: old JSON files kept after `agent/migrate/` imported them.
- `backend/runtime/logs`: append-only redacted JSONL debug logs (daily files older than 30 days are pruned at startup).

Storage details, the migration of old data (automatic at startup, or `backend/scripts/migrate_storage.py`) and how to
add storage are in `docs/storage.md`.

Tracked system RAG files are read-only through the Data UI. User data under
`backend/runtime/user_data` is writable. After memory, knowledge, or skills change,
rebuild the RAG index so the new content is searchable.

## Built-in tools

- `webSearch`: DuckDuckGo (`ddgs`) by default; optional SearXNG or Tavily. The Docker stacks run their own SearXNG
  (`ai-agent-search`, configured in `docker/searxng/`). `searxng.enabled` (Settings page only, not the settings tool) is
  written to a file that container watches: `docker/searxng/supervisor.py` runs SearXNG only while it says `on`, so off
  stops the program, and the backend refuses to search through it. The container shares a network with the backend alone.
  Where no control folder is configured (`AI_AGENT_SEARCH_CONTROL_DIR`), off only stops the backend using it. The chat setting `web_search_mode` has four steps:
  `off`, `tool` (the webSearch tool; `auto` is the old name), `native` (the provider's own web search/fetch, switched on
  through the provider's `native_web` config: a preset such as `openrouter`/`dashscope` or `{"body": {...}, "tools": [...]}`
  merged into the request, or `endpoints` for providers that host search/fetch as separate authenticated endpoints:
  DeepSeek's `POST /v1/tools/search` and `/v1/tools/fetch` are used automatically for api.deepseek.com and become the
  `nativeWebSearch` and `webFetch` tools, see `tools/web/native.py`) and `both`.
- `rag`: hybrid search over system and user knowledge, memory, and skills; the code is the package
  `backend/tools/rag/` (one job per module, listed in `docs/rag-ingestion.md`). Chunks are indexed twice, for BM25 and as
  vectors (local character n-grams by default, or a provider's embedding model), after an optional LLM-written context
  for each chunk is added to the indexed text (contextual retrieval). A search runs `hybrid` (default), `bm25` or `vector`
  as the model chooses, fuses ranks with reciprocal rank fusion and can rerank the top candidates with an LLM or a
  provider `/rerank` endpoint. Settings: `rag_ingestion` (chunking, context, embedding model) and `rag_search` (default
  method, reranker, citation check). Search never calls an LLM for contexts; refreshes do and are incremental. Citations are
  enforced in code: after a search the model chose, the graph step `agent/citation_check.py` rejects answers that cite a tag no
  search returned, quote text that is not in the chunk, or cite nothing (it retries twice, then delivers with a notice). Upload-to-Markdown,
  chunking, the caches and the limits are in `docs/rag-ingestion.md`.
- `curl`: bounded public HTTP(S) GET only; credentials in URLs, localhost, and private
  IP targets are blocked.
- `shell` (Agent mode, on with python mode; not for automations): one command line like a terminal (`tools/code/shell.py`),
  in the conversation's workspace folder, at the current security level (not L1; unprivileged user at L2; the backend itself
  at L3), environment scrubbed of the backend's secrets, timeout 60 s (max 900), only commands that wipe a system or disk are
  refused; a high-risk request for aiReview.
- `packages` (Agent mode, on with python mode; not for sub-agents or automations): Python environments and libraries
  (`tools/packages/`). Reads run at once (`envs`, `list`, `outdated`, `mirror`, `plan`); changes (`install`, `upgrade`,
  `uninstall`, `createEnv`, `useEnv`, `deleteEnv`, `setMirror`) never run in the tool: the graph pauses the turn with an
  `approval_request` (`source: "packages"`, the operations in `pending_ops`, packages and the estimated download size from
  `pip install --dry-run --report` plus header sizes), and `agent/packages_approval.py` makes the saved changes on the server
  after the user approves. "Approve, don't ask again in this chat" stores `packages_allow_all` in the saved state (the server
  reads it back each turn, never the client); `deleteEnv` and `setMirror` always ask. Only plain requirement specifiers are
  accepted (no URLs, paths or pip options). The backend's own environment (`system`) is read-only: libraries go into virtual
  environments under `backend/runtime/user_data/envs/`, and the active one (chosen on the Libraries page or by `useEnv`) is the
  interpreter of `python` and the PATH of `shell`. pip runs at the current security level (not L1; the unprivileged user at L2).
  The Libraries page uses `agent/packages_routes.py` (`/api/packages`).
- `python`: calculations, analysis, local reads/network use, plots, and artifacts under
  `backend/runtime/conversations/<id>/runs`; obvious destructive behavior and direct writes outside
  the run directory are blocked. Each call gets a fresh run directory; state that must outlive a call goes in
  the persistent `WORKSPACE` folder (`conversations/<id>/workspace`, a sub-agent's in `workspace/agents/<scope>`; writable, removed
  when the conversation is deleted).
  Code run by `python` and by custom tools can call back into the backend through `tools/bridge.py` (file-based RPC, no
  port): `call_mcp`, `list_mcp_servers`, `list_mcp_tools`, `ask_llm` (one completion) and `run_agent` (a full agent loop on a
  custom prompt, depth-limited). Time spent waiting on those calls does not count against the python timeout.
- `fileReader`: read-only text extraction for uploaded or project PDF, DOCX, PPTX,
  XLSX, HTML, CSV, Markdown, source code, and other UTF-8 text files.
- `fileEditor` / `fileReader` take per-file read/write locks (`tools/filelock.py`) shared by the main agent and
  all sub-agents; waiting is bounded and the error names the holder. A whole-file `write` is also refused when
  the file changed after that agent last read it (lost-update protection, per agent); `replace`/`insert`/`append`
  work on the current text under the lock.
- `fileEditor`: project-scoped `list`, `read`, `write`, `replace`, `insertAfter`,
  `insertBefore`, and `append`; no delete/move/rename. It protects `.git`, secrets,
  runtime output, and dependency directories.
- `mcp`: lists/calls configured stdio or Streamable HTTP MCP servers. Tools load on demand (`tools/mcp/catalog.py`): `listTools`
  gives the model a short index (name, required arguments, one line; `query` narrows it), `describeTool` the full schema of one
  tool; a server's tools are cached for ten minutes, and Streamable HTTP sessions are kept for two minutes (`tools/mcp/pool.py`)
  so a call is one request. Each index and definition carries a fingerprint (`[listing …]`, `[definition …]`); when the same
  one is already in the conversation's tool messages, the graph replaces the repeat with a short "unchanged" note
  (`catalog.deduplicate`), and sends it in full again if it changed or the context was compressed. Python's `list_mcp_tools`
  still returns the server's whole answer. Runtime callers
  cannot supply arbitrary server commands. Uploaded files can be converted to base64
  for supported MCP arguments, and returned images become local artifacts.
- `changeSet` (offered with `mcp` while `change_set.enabled`, the default): MCP writes as steps of `do`, `check` and `undo`
  (`tools/mcp/changeset/`). Each check runs right after its write and must be false before it and true after; on failure the
  earlier steps are undone newest first and each undo is verified. It is compensation, not a transaction: other readers see
  the steps, checks cover only what `expect` names, and a backend that dies mid-call leaves the steps applied with no record.
  Nothing extra is written to disk; the tool result in the conversation is the record. While it is on, `tools/mcp/tool.call_tool`
  refuses direct writes, so the mcp tool, parameterSave, python's `call_mcp` and `automation` `mcp` are all covered (scheduled
  MCP automations the user saved are not). `tools/mcp/guard.py` decides read or write from the tool's name, overruled by
  `change_set.read_only_tools` / `write_tools`; unknown means write. Code in `python`/`shell` that reaches a server by HTTP
  itself is outside this guard. Only the Settings page changes it, not the settings tool.
- `history`: lists, searches, and reads saved conversation JSON.
- `automation`: creates/updates scheduled reminder, LLM, Python, or MCP work.
- `settings`: lets an enabled automation-capable agent update application settings.
- `question`: requests clarification and ends the turn until the user responds.
- `approval`: Agent-mode manual approval; asks the user to approve or reject one action (with optional text),
  ends the turn, and the reply returns as an `approvalResponse` message. It reuses `question_pending`
  with `kind: "approval"` and emits the `approval_request` SSE event.
- `agent`: Agent-mode sub-agents (`spawn`, `send`, `status`, `wait`, `result`, `cancel`). Each sub-agent is a
  normal `graph.stream_turn` loop in its own thread with its own context, so several really run in parallel
  (limits in `agent/subagents.py`); they cannot spawn agents, ask questions or request approval. `wait=false`
  returns at once; blocking calls cap at 90s. `spawn` requires a stated `taskList` and a `taskId` per task
  (shown in the UI, statuses derived from the agents). Foreground agents (wait=true) die with the turn that
  created them, together with their child processes (`tools/procs.py` tracks python runs); background agents
  (wait=false, or a foreground wait that timed out) are deliberate: they survive the turn and the stop button
  and are recorded in `_background.json`. Deleting the conversation or stopping the server kills everything.
  When one finishes and nobody was waiting for it, `agent/wakeups.py` starts a server-side turn in that conversation
  with a `systemEvent:` message, so the agent is woken instead of polling. Transcripts live under
  `backend/runtime/conversations/<conversation>/subagents/`.
- `model`: lists/refreshes provider catalogs or switches the current conversation model,
  without exposing backend credentials.
- `plan`: updates/finalizes a session plan for review; explicit exports use `data/plans`.
- `todo` (Agent mode, not sub-agents): the visible checklist the prompt asks the model to keep so the user sees what it is
  doing; the model sends the whole list (pending/running/done, one running; `get` reads it back with started/finished times,
  `clear` or an empty list closes it), the graph keeps it in `state.todos` and emits `todos_updated`; the UI shows it above
  the composer, a finished list until the user's next message.
- `memory` (Agent mode, not sub-agents; writes only in turns the user started): core memory (a short text capped in code
  that goes into every new conversation's system prompt, versioned, restorable) and long-term memories (type
  long_term/short_term/experience, importance, confidence, status, event_time, edges forming a DAG). Both live in a
  LangGraph `SqliteStore` (`backend/runtime/user_data/memory.db`, `tools/memory/backend.py`); active long-term memories
  are indexed by RAG under virtual paths `backend/runtime/memory/structured/<id>.md` (a search that returns one counts as a
  use); after a turn `memory_auto` lets a helper model add memories the USER stated (`tools/memory/extract.py`) and every
  100 additions `maintain.py` expires, merges and reflects. Wake-ups and automations run with `memory_readonly`.
- `createTool`: manages user-level Python tools under `data/custom_tools`, exposed as
  `custom__name` functions in Agent mode.

Ask and Plan are read-only: keep `fileReader`, fileEditor list/read, and RAG search
available, but block RAG ingestion and execution tools. Plan additionally allows session
plan updates. Preserve `tools_announced` when rebuilding state: inject the textual
available list on the first turn and after tool request errors, not every turn. Native
OpenAI schemas still accompany every model request.

Tool availability is controlled by `ToolSettings`, not only prompts. A per-turn
`max_tool_rounds` of `0` disables calls, a positive value limits rounds, and `-1` is
unlimited. When a finite budget is exhausted, the backend makes a final no-tools model
request instead of ending with a graph recursion error.

File editor approval modes are `readOnly`, `manual`, `auto`, and `aiReview` (the composer's approval pill). `auto`
involves no model: everything runs directly. In `manual`, a mutating edit is not written: the turn pauses with an
`approval_request` (`source: "fileEditor"`, the exact edits in `pending_edits`, their diffs in `details`). The
pending edits are saved with the conversation state, and when the user approves, `agent/edit_approval.py` applies
the saved edits on the server (never the client's copy) and appends the results to the `approvalResponse` the model
reads, so the model does not redo them. Sub-agents cannot ask and keep the plain `approvalRequired` result.
`aiReview` sends high-risk requests to `agent/reviewer.py` (Python and custom tools, mutating file edits, MCP
`callTool`, mutating automation actions, settings updates, RAG ingest); the reviewer sees the current request, the
conversation's first and most recent earlier requests, the model's step and the call, and a failure denies.

## Security levels

The UI has a three-step slider (`PUT /api/security/level`, stored as `security.level` in the app settings, default L2):

- **L1**: read-only and harmless. Only the tools in `security.L1_TOOLS` exist (file reader limited to the agent's own data and
  uploads, RAG search, history, web search/fetch, model, plan, question, approval). No code runs, so no python, custom tools,
  MCP, automation, settings tool, file editor or sub-agents.
- **L2**: every tool, but anything that runs code (python, custom tools, stdio MCP servers, automation scripts) runs as the
  unprivileged OS user `agentcode` with a scrubbed environment. Needs Linux and a backend started as root (the Docker setup);
  elsewhere it refuses to run code instead of running it unrestricted, so native development on Windows or macOS
  needs the slider moved to L3. Secrets files are owner-only (`security.harden_permissions`),
  and the in-process file editor cannot write code, configuration or deployment files below L3.
- **L3**: everything runs as the backend itself; in Docker the container is the outer boundary.

The level is read when a tool runs (`executor.security_block`, `python.run`, `mcp.run_session`), so lowering it works mid-turn,
and for sub-agents, wake turns, automations and the bridge. Only `app_settings.set_security_level` changes it: the settings tool,
`PUT/PATCH /api/settings` and the client's chat state cannot. `agent/netguard.py` refuses every API request whose TCP connection
belongs to `agentcode`, so agent code cannot call the unauthenticated API (provider config, MCP servers, the level) through the
backend's privileges. Do not promise more than this: without an OS-level sandbox, free-form code is only as contained as its
user's file permissions.

## Models: sub-agents and thinking effort

- `settings.subagent_model` (chat option, UI: agents pill) is the default model of spawned sub-agents, `run_agent` and `ask_llm`;
  a task may name its own `model` in `agent spawn`. There is no automatic escalation: a failing agent can switch by itself.
- `reasoning_effort` / `subagent_reasoning_effort` (`default`, `off`, `low`, `medium`, `high`, `max`) is sent in the provider's own
  format (`llm.apply_reasoning`, picked by the provider's `reasoning` field or its base URL; `default` sends nothing) and is
  retried without the parameter when the provider answers 400.
- DeepSeek thinking mode answers 400 ("reasoning_content must be passed back") when an assistant tool-call message has none, which
  happens after switching model or effort in the middle of a turn. `llm.with_reasoning_content` gives those messages an empty one
  in the outgoing request only (stored history is untouched).

## Configuration and secrets

Use Python 3.11 or newer; the code uses `datetime.UTC` and `typing.NotRequired`.

1. Copy `backend/.env.example` to `backend/.env`.
2. Set `DEEPSEEK_API_KEY` or the environment variable named by the selected provider.
3. Keep secrets and private configuration out of tracked files. Local state is loaded
   from these ignored files:
   - `data/api_configs.json`
   - `data/api_configs.local.json`
   - `data/settings.json`
   - `data/settings.local.json`
   - `data/instruction.md`
   - `data/mcp/servers.json`
   - `data/mcp/servers.local.json`

The default provider/model is DeepSeek `deepseek-chat`. OpenAI, OpenRouter, Ollama, or
other OpenAI-compatible providers can be added through model configuration.

## Development commands

From the repository root:

```bash
# Install backend and test dependencies into a Python 3.11+ environment
python -m pip install -e './backend[dev]'

# Backend on the port expected by the default Vite proxy
AI_AGENT_BACKEND_PORT=8012 python backend/scripts/server.py

# CLI agent
python backend/scripts/simple_chat.py --loop

# Backend tests
python -m pytest backend/tests

# Move an old runtime folder (JSON conversations) to the database; the server also does this at startup
python backend/scripts/migrate_storage.py --dry-run

# Frontend
npm --prefix frontend ci
npm --prefix frontend run dev
npm --prefix frontend run build
```

On Windows, `./start_dev.ps1` starts the backend on port 8012 and the frontend on
5173. Running `backend/scripts/server.py` without `AI_AGENT_BACKEND_PORT` uses port
8010, which does not match the default Vite proxy; set the environment variable or
override `VITE_BACKEND_PROXY`.

On macOS, `./start_dev.sh` starts both services in the current terminal. It shuts down
both process groups when either service exits, the user presses `Ctrl+C`, or the shell
receives a terminal-close signal, so Python/npm child processes are not left running.
It prefers `.venv/bin/python` and supports an explicit `AI_AGENT_PYTHON` override.

## API groups

`backend/agent/server.py` is the source of truth. Major endpoint groups are:

- health/version/models/config/settings;
- streaming chat, pause/resume, and stop;
- instruction and saved conversations (list/read/rename/delete/compress/branch/plan);
- uploads and allowed artifact serving;
- system/user data listing, import, edit, and rename;
- `GET /api/prompts` (read-only catalog of every prompt and tool schema sent to a model, built by
  `agent/prompt_catalog.py`; shown under Data > Prompts). A new prompt string belongs in a named constant that the
  catalog imports, so the page always shows the text the code really uses;
- RAG reindex;
- automation definitions and run history;
- MCP list/test/upsert/import/delete.
- provider model refresh and user-created tool management;
- `/api/memory` (core memory, long-term memories), `/api/packages` (environments, libraries, mirror) and `/api/files`
  (the Files sidebar: a conversation's uploads and generated files, reading and saving a text file; downloads use
  `/api/artifact?path=...&download=true`);
- `GET /api/conversations/{id}/live` (SSE for sub-agent updates and wake turns) and `/subagents` endpoints.

When adding an API capability, update both the Pydantic request model/server route and
the matching frontend call. Preserve SSE event types already consumed by the UI:
`assistant_progress`, `tool_call`, `approval_required`, `approval_request`, `subagent_update`, `wake_started`, `wake_finished`, `ai_review`, `error`, `stopped`,
`settings_changed`, and final `assistant`.

## Change guidelines

- Read `data/skills/agent-backend/SKILL.md` before substantial graph/backend changes.
- Read `data/skills/agent-tools/SKILL.md` before changing tools, RAG, MCP, attachments,
  history, or user-managed data.
- Prompts are English only. How to use one tool belongs in that tool's description (`tools/request.py`); the tool
  rules in `prompts/tools.py` only cover choosing and combining tools, so nothing is written twice. The system prompt
  is fixed text first and the user's instruction last.
- Keep the fixed first system prompt stable for prompt-cache reuse. Put time, current
  tool availability, references, RAG hits, attachments, and the user message in the
  per-turn user content.
- Prompt cache: providers match the exact start of a request (tools, system prompt, then messages in order). Never
  rewrite earlier messages, never drop or reorder `tools` within a conversation (the tool budget uses
  `tool_choice: "none"` instead), and never inject the same text into every turn: results, the plan and context are
  injected once and then live in the history (`injected_results`, `plan_sent`). `backend/tests/test_prompt_cache.py`
  replays turns and checks the prefix. The final `assistant` event carries `usage` (prompt, cached, completion) which the
  UI shows as the cache-hit line.
- Keep files small and single-purpose. When a feature grows (RAG is the example), make it a package of modules that
  each do one job instead of one long file.
- Preserve bounded outputs, project-root checks, secret redaction, SSRF protection, and
  file approval semantics when changing tools.
- Storage: a record that is listed or searched goes in SQLite (`agent/db/`, new numbered migration in `schema.py`; never
  edit an old one); a file a tool produces for a conversation goes in its folder (`layout.subdir(owner, name)`, owner from
  `layout.current_owner()`), so deleting the conversation removes it. Long-term information (memory, knowledge) is never
  stored in the conversation folder or the database tables of conversations. Writes of settings/config/data files use
  `agent/atomic.py` (`write_text_atomic`), never a plain `write_text`.
- Treat `backend/runtime` and ignored local config as user-owned local state. Do not
  delete or commit them.
- Preserve unrelated dirty-worktree files. Inspect `git status` before editing.
- Add or update focused tests under `backend/tests` for backend behavior. The frontend
  currently has no automated test suite, so at minimum run its production build.

## Verification snapshot (2026-11-01)

- Backend suite: `python -m pytest backend/tests` passes except two plan-export tests that need a temporary directory
  inside the project (pre-existing, unrelated to storage).
- The memory events (`memory_changed`, `memory_used`) are shown above the Activity bar of a turn; `todos_updated` drives the
  checklist above the composer.
- Run in Docker (`docker-compose.local.yml`): SQLite WAL works on a Windows bind mount, the L2 user can write its run
  folder but cannot read `app.db` or `user_data/memory.db`, and old JSON conversations migrate at startup.
- `npm --prefix frontend run build` passes.
