# Storage

Everything the application keeps while it runs is under `backend/runtime/` (in Docker `/app/backend/runtime`, mounted
from `docker-data/runtime`). Two kinds of storage, chosen by what the data is:

| Data | Where | Why |
| --- | --- | --- |
| Conversations and their events, automations and their run records | SQLite, `backend/runtime/app.db` | Many small records that are listed, searched, paged and updated one at a time. |
| Files that belong to one conversation | `backend/runtime/conversations/<id>/` | Real files that tools and the browser open by path. Deleted with the conversation. |
| Knowledge, skills, instruction, plans, custom tools, Markdown memory files | Files under `data/` and `backend/runtime/user_data/` | Edited by hand and read by the RAG index. Deleting a conversation never touches them. |
| Settings, model/provider config, MCP servers | JSON files under `data/` | Contain secrets, versioned templates, edited by hand. |
| The agent's memory (core memory, long-term memories and their graph) | LangGraph `SqliteStore`, `backend/runtime/user_data/memory.db` (`tools/memory/`) | Long-lived, private, independent of conversations: deleting a conversation never touches it. |
| Caches and logs | `backend/runtime/rag_index/`, `logs/` | Disposable. Daily logs older than 30 days are deleted at startup (`AI_AGENT_LOG_DAYS`, `0` keeps all). |

## The database

`backend/agent/db/` is the only code that writes SQL.

- `connection.py`: one connection per thread, WAL journal, foreign keys on, a 30 s busy timeout. `transaction()` takes
  the write lock up front (`BEGIN IMMEDIATE`) so concurrent writers queue instead of failing; `reading()` gives a
  consistent snapshot. The file is mode `0600` so the unprivileged user that runs agent code at L2 cannot read it.
- `schema.py`: numbered migrations (`PRAGMA user_version`). Append a migration, never edit an old one.
- `conversations.py`: a conversation is one header row (title, times, summary, the chat `state` the next turn needs,
  parameters) plus numbered `events`. Saving a turn only appends events; paging is a range query; the history search is
  a substring query over `events.search_text`.
- `automations.py`: automation definitions (JSON document per id, ids look like `1718000000-daily.json`) and run
  records (the latest 500 per automation are kept).

`agent/session_store.py` is the facade the rest of the application uses (`save_turn`, `read_conversation_page`,
`branch_conversation`, `delete_conversation`, ...). It keeps the public API the JSON implementation had.

Set `AI_AGENT_DB` to put the database elsewhere. If the filesystem cannot do WAL (some network mounts), set
`AI_AGENT_DB_JOURNAL=delete`.

## The conversation folder

```text
backend/runtime/conversations/<id>/
  uploads/<upload_id>/<file>    files attached in this conversation
  parameters/                   values saved by parameterSave (a sub-agent's: parameters/agents/<scope>/)
  workspace/                    the python tool's persistent folder (a sub-agent's: workspace/agents/<scope>/)
  runs/run_*/                   artifacts of python calls
  mcp/run_*/                    images returned by MCP tools
  subagents/                    transcripts and registry of the sub-agents
backend/runtime/uploads/<upload_id>/<file>   uploads of no conversation (a document staged on the Data page)
```

`agent/layout.py` knows these paths. Uploads keep the URL `/api/uploads/<upload_id>/<file>`; the id is looked up in the
loose folder and in the conversation folders. A new chat that has not been saved yet gets its id from the browser when
the first file is attached, so the file already goes into the right folder. Tools run with an *owner*
(`layout.owner_scope`, set by `executor.tool_scope`): the conversation whose folder receives their files. A sub-agent's
owner is its parent conversation.

Deleting a conversation (`DELETE /api/conversations/<id>`) removes its rows, its folder and kills its sub-agents.
A branch gets its own copy of the attached files, so deleting either conversation never breaks the other. Folders of
conversations that were never saved (an abandoned chat with an upload) are removed at startup after 7 days.

## Migrating an old runtime folder

Older versions kept one JSON file per conversation and shared folders for uploads, python runs, parameters and
sub-agents. The server migrates such data itself when it starts (disable with `AI_AGENT_AUTO_MIGRATE=0`), so updating
a server needs no manual step. To see what would happen, or to run it by hand (stop the server first):

```bash
python backend/scripts/migrate_storage.py --dry-run
python backend/scripts/migrate_storage.py
# Docker:
docker compose exec backend python backend/scripts/migrate_storage.py --dry-run
```

What it does (`backend/agent/migrate/`):

1. Imports every `conversations/<id>.json` into the database and checks that it reads back identically.
2. Finds the files each conversation refers to by path or URL and moves them into its folder (a folder two
   conversations share, such as a branch's, is copied for all but one). The paths inside the imported conversation are
   rewritten to the new locations. Parameters, workspaces and sub-agent records are moved by the conversation id in
   their names.
3. Imports `automations/*.json` and `automation_runs/runs-*.jsonl`.
4. Moves the imported JSON files to `backend/runtime/legacy/` and writes `legacy/migration-<time>.json`, a list of every
   move.

It is idempotent and deletes nothing: run it again after a warning or an interruption and it continues where it
stopped. Anything it cannot place (an unreadable file, a folder no conversation refers to) is left where it is and
listed in the report; unreferenced uploads stay available as loose uploads.

## Adding storage

- A new kind of record that is listed or searched: a table in `db/schema.py` (new migration) and a repository module in
  `db/`.
- A file a tool produces for a conversation: put it in the conversation folder with `layout.subdir(owner, name)`, so it
  is deleted with the conversation.
- Long-term information (memory, knowledge): files under `data/`, never in the conversation folder.
