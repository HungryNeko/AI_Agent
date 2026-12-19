import json

import pytest

from agent import packages_approval, session_store
from tools.packages import config, envs, ops, pip, plan
from tools.packages.request import handle, parse


@pytest.fixture(autouse=True)
def isolated_packages_state():
    config.save({"active_env": "system", "mirror": {"preset": "pypi", "index_url": "", "extra_index_url": "", "trusted_host": ""}})


def fake_report(monkeypatch, packages, sizes=None):
    """pip --dry-run writes a report file; the downloads' sizes come from their headers."""

    report = {"install": [{"metadata": {"name": name, "version": version}, "download_info": {"url": f"https://files.example/{name}-{version}.whl"}, "requested": name == packages[0][0]} for name, version in packages]}

    def run(env, args, **kwargs):
        if "--report" in args:
            open(args[args.index("--report") + 1], "w", encoding="utf-8").write(json.dumps(report))
        return {"code": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(pip, "run", run)
    monkeypatch.setattr(plan, "sizes", lambda urls: {url: (sizes or {}).get(url, 1_000_000) for url in urls})


def test_only_plain_requirements_are_accepted():
    assert pip.check_requirements(["numpy", "pandas>=2", "rich[jupyter]==13.7.1"]) == ["numpy", "pandas>=2", "rich[jupyter]==13.7.1"]
    for bad in ["--index-url http://evil", "git+https://x/y.git", "./local", "numpy; os.system('x')", "-r requirements.txt", ""]:
        with pytest.raises(ValueError):
            pip.check_requirements([bad])


def test_an_install_plan_lists_the_packages_and_their_size(monkeypatch):
    fake_report(monkeypatch, [("seaborn", "0.13"), ("matplotlib", "3.9")], {"https://files.example/seaborn-0.13.whl": 300_000})

    result = plan.install_plan("system", ["seaborn"])

    assert [item["name"] for item in result["packages"]] == ["seaborn", "matplotlib"]
    assert result["total_bytes"] == 1_300_000 and result["installed_bytes"] == 3_900_000 and result["unknown"] == 0
    assert "matplotlib 3.9 (dependency)" in plan.describe(result) and "MB" in plan.describe(result)


def test_the_backends_own_environment_cannot_be_changed():
    with pytest.raises(ValueError, match="create an environment"):
        ops.prepare("install", env="system", requirements=["numpy"])


def test_a_change_waits_for_approval_and_is_made_after_it(monkeypatch, tmp_path):
    monkeypatch.setattr(envs, "exists", lambda name: True)
    monkeypatch.setattr(envs, "require_writable", lambda name: name or "work")
    fake_report(monkeypatch, [("pyyaml", "6.0")])
    made = []
    monkeypatch.setattr(pip, "install", lambda env, reqs, upgrade=False: made.append((env, reqs)) or {"code": 0, "stdout": "Successfully installed pyyaml", "stderr": ""})

    text, operation = handle(parse({"action": "install", "env": "work", "packages": ["pyyaml"]}), allow_all=False, writable=True)

    assert operation and operation["kind"] == "install" and made == []  # nothing happened yet
    request = packages_approval.approval_request([operation])
    assert request["source"] == "packages" and request["can_allow_all"] and "pyyaml" in request["details"]

    session_store.write_conversation({"id": "chat-1", "title": "t", "events": [], "state": {"question_pending": request}})
    answer = f"approvalResponse:\n{json.dumps({'status': 'approved', 'action': request['action'], 'scope': 'conversation'})}"
    result = packages_approval.resolve_response(answer, session_store.state_of("chat-1"), "chat-1")

    assert made == [("work", ["pyyaml"])] and "Successfully installed" in result
    assert session_store.state_of("chat-1")["packages_allow_all"] is True


def test_a_rejection_changes_nothing_and_allow_all_skips_the_question(monkeypatch):
    monkeypatch.setattr(envs, "require_writable", lambda name: "work")
    fake_report(monkeypatch, [("pyyaml", "6.0")])
    ran = []
    monkeypatch.setattr(pip, "install", lambda *a, **k: ran.append(1) or {"code": 0, "stdout": "ok", "stderr": ""})
    _, operation = handle(parse({"action": "install", "env": "work", "packages": ["pyyaml"]}), allow_all=False, writable=True)
    request = packages_approval.approval_request([operation])
    session_store.write_conversation({"id": "chat-2", "title": "t", "events": [], "state": {"question_pending": request}})
    refusal = f"approvalResponse:\n{json.dumps({'status': 'rejected', 'action': request['action']})}"

    assert "not made" in packages_approval.resolve_response(refusal, session_store.state_of("chat-2"), "chat-2") and ran == []
    text, operation = handle(parse({"action": "install", "env": "work", "packages": ["pyyaml"]}), allow_all=True, writable=True)
    assert operation is None and ran == [1] and text.startswith("packagesResult: ok")


def test_deleting_an_environment_and_changing_the_mirror_always_ask(monkeypatch):
    monkeypatch.setattr(envs, "check_name", lambda name: name)

    _, delete = handle(parse({"action": "deleteEnv", "name": "old"}), allow_all=True, writable=True)
    _, mirror = handle(parse({"action": "setMirror", "preset": "tsinghua"}), allow_all=True, writable=True)

    assert delete["kind"] == "deleteEnv" and mirror["kind"] == "setMirror"
    assert packages_approval.approval_request([delete])["can_allow_all"] is False
    with pytest.raises(ValueError):
        handle(parse({"action": "install", "packages": ["numpy"]}), allow_all=False, writable=False)  # not in a turn the user started


def test_the_mirror_is_a_preset_or_a_checked_url():
    assert config.set_mirror("tsinghua")["index_url"].startswith("https://pypi.tuna.tsinghua.edu.cn")
    assert config.index_args()[:1] == ["--index-url"]
    assert config.set_mirror("pypi")["index_url"] == "" and config.index_args() == []
    assert config.set_mirror(index_url="https://mirror.example/simple", trusted_host="mirror.example")["preset"] == "custom"
    for bad in [dict(preset="nope"), dict(index_url="ftp://x/y"), dict(index_url="https://a b/c"), dict(index_url="")]:
        with pytest.raises(ValueError):
            config.set_mirror(**bad)


def test_environment_names_are_safe_and_a_venv_is_created_and_chosen():
    for bad in ["", "system", "../x", "a b", "x" * 41]:
        with pytest.raises(ValueError):
            envs.check_name(bad)
    info = envs.create("unit-test-env", system_site_packages=False)
    try:
        assert info["kind"] == "venv" and envs.exists("unit-test-env")
        envs.use("unit-test-env")
        assert envs.active_name() == "unit-test-env" and envs.active_interpreter().is_file()
        assert [item["name"] for item in envs.list_envs()] == ["system", "unit-test-env"]
    finally:
        envs.delete("unit-test-env")
    assert envs.active_name() == "system" and not envs.exists("unit-test-env")
