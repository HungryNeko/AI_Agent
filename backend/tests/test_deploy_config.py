from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def test_compose_keeps_agent_internal_on_shared_lease_network():
    compose = read("docker-compose.yml")

    assert "ai-agent-backend:" in compose
    assert "ai-agent-frontend:" in compose
    assert "ports:" not in compose
    assert "lease-ai-net:" in compose
    assert "external: true" in compose
    assert "LEASE_MCP_URL: ${LEASE_MCP_URL:-http://web:5000/mcp}" in compose
    assert "VITE_API_BASE: /ai-agent" in compose


def test_backend_entrypoint_defaults_to_lease_mcp():
    entrypoint = read("docker/backend-entrypoint.sh")

    assert '"url": os.environ.get("LEASE_MCP_URL", "http://web:5000/mcp")' in entrypoint
    assert "servers.local.json" in entrypoint


def test_backend_dockerfile_caches_dependency_install_layer():
    dockerfile = read("docker/backend.Dockerfile")

    pyproject_copy = dockerfile.index("COPY backend/pyproject.toml")
    dependency_install = dockerfile.index("pip', 'install'")
    backend_copy = dockerfile.index("COPY backend ./backend")

    assert pyproject_copy < dependency_install < backend_copy


def test_frontend_dockerfile_reuses_npm_downloads_and_retries_network():
    dockerfile = read("docker/frontend.Dockerfile")

    package_copy = dockerfile.index("COPY frontend/package*.json")
    dependency_install = dockerfile.index("npm ci")
    frontend_copy = dockerfile.index("COPY frontend ./")

    assert package_copy < dependency_install < frontend_copy
    assert "--mount=type=cache,target=/root/.npm" in dockerfile
    assert '--registry="${NPM_REGISTRY}"' in dockerfile
    assert "--fetch-retries=2" in dockerfile
    assert "npm run build -- --base=/ai-agent/" in dockerfile


def test_deploy_creates_shared_network_and_checks_gateway():
    update_script = read("scripts/update_server.sh")
    deploy_workflow = read(".github/workflows/deploy.yml")

    assert 'docker network create "$SHARED_NETWORK"' in update_script
    assert "sh scripts/migrate_from_lease.sh" in update_script
    assert 'docker compose -f "$COMPOSE_FILE" up -d --build' in update_script
    assert "Deploy update complete." in update_script
    # the server must match origin even after a history rewrite, so no fast-forward-only pull
    assert "git pull --ff-only" not in deploy_workflow + update_script
    assert 'git reset --hard "origin/$current_branch"' in update_script
    # Actions supplies code over SSH, so the server never needs GitHub during deployment.
    assert 'git bundle create "$RUNNER_TEMP/deploy.bundle" HEAD' in deploy_workflow
    assert "fetch-depth: 0" in deploy_workflow
    assert "git clone" not in deploy_workflow
    assert "fetch --prune origin" not in deploy_workflow
    assert "SKIP_GIT_UPDATE" in update_script
    # Manual server updates still retry, with a low-speed timeout.
    assert "http.lowSpeedTime=30 fetch --prune origin" in update_script
    # the verification script must not be fed through ssh stdin (commands inside would eat it)
    assert "base64 -d" in deploy_workflow
    assert "ai via gateway ready" in deploy_workflow


def test_search_service_is_isolated_and_optional_to_the_deployment():
    compose = read("docker-compose.yml")
    update_script = read("scripts/update_server.sh")
    service = compose.split("  ai-agent-search:\n", 1)[1].split("  ai-agent-frontend:\n", 1)[0]

    # it shares a network with the backend only, so it cannot reach the lease stack
    assert "- search-net" in service
    assert "lease-ai-net" not in service
    assert "ports:" not in service
    assert "supervisor.py" in service
    assert "/control:ro" in service
    # a search image that cannot be pulled must not stop the agent from being deployed
    assert "--remove-orphans ai-agent-backend ai-agent-frontend" in update_script
    assert "--force-recreate ai-agent-search; then" in update_script
