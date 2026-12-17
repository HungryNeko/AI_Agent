#!/bin/sh
# Server-side deploy for the AI agent (backend + frontend containers).
# The agent exposes no host port; the Lease-Management-System gateway proxies
# /ai-agent/ to it over the shared docker network.
set -eu

APP_DIR="${APP_DIR:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.yml}"
SHARED_NETWORK="${SHARED_NETWORK:-lease-ai-net}"

cd "$APP_DIR"

echo "App dir: $APP_DIR"
echo "Compose file: $COMPOSE_FILE"

if [ "${SKIP_GIT_UPDATE:-0}" = "1" ]; then
  echo "Code already supplied by deployment bundle; skipping GitHub fetch."
elif [ -d .git ]; then
  echo "Fetching latest code..."
  # The server reaches GitHub over a flaky link (TLS drops, timeouts), so retry.
  attempt=1
  until git -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1 -c http.lowSpeedTime=30 fetch --prune origin; do
    if [ "$attempt" -ge 6 ]; then
      echo "git fetch failed after $attempt attempts." >&2
      exit 1
    fi
    echo "git fetch failed (attempt $attempt/6), retrying..."
    attempt=$((attempt + 1))
    sleep $((attempt * 5))
  done
  current_branch="$(git rev-parse --abbrev-ref HEAD)"
  # Match the remote exactly. A fast-forward-only pull aborts whenever the remote history was
  # rewritten; runtime data lives in ignored paths (docker-data, .env) and is not touched.
  git reset --hard "origin/$current_branch"
else
  echo "No .git directory found, skip git pull."
fi

if ! docker network inspect "$SHARED_NETWORK" >/dev/null 2>&1; then
  echo "Creating shared docker network: $SHARED_NETWORK"
  docker network create "$SHARED_NETWORK"
fi

sh scripts/migrate_from_lease.sh

mkdir -p \
  "$APP_DIR/docker-data/local-data/mcp" \
  "$APP_DIR/docker-data/runtime" \
  "$APP_DIR/docker-data/search-control"

# The search container runs as its own user and reads its configuration straight from the checkout.
chmod -R a+rX "$APP_DIR/docker/searxng"

# Rescue files an older image kept only inside the container (they were lost on
# every rebuild). Runs before the rebuild; never overwrites existing data.
backend_container="$(docker compose -f "$COMPOSE_FILE" ps -q ai-agent-backend 2>/dev/null || true)"
if [ -n "$backend_container" ]; then
  for name in instruction.md custom_tools plans; do
    if [ ! -e "$APP_DIR/docker-data/local-data/$name" ]; then
      docker cp "$backend_container:/app/data/$name" "$APP_DIR/docker-data/local-data/$name" 2>/dev/null         && echo "Rescued $name from running container" || true
    fi
  done
fi

echo "Building and updating Docker containers..."
docker compose -f "$COMPOSE_FILE" up -d --build --remove-orphans ai-agent-backend ai-agent-frontend

# Search is an extra: if its image cannot be pulled, the agent is still deployed and searches elsewhere.
# Recreated each time, because a change to the mounted files alone would not restart it.
if ! timeout 600 docker compose -f "$COMPOSE_FILE" up -d --force-recreate ai-agent-search; then
  echo "WARNING: the SearXNG container did not start; web search uses the other providers." >&2
fi

echo "Deploy update complete."
