import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openai_agents.classic.mcp import MCPServerStdio
from openai_agents.codex import (
    Agent,
    LocalEnvironment,
    Plugin,
    RunError,
    function_tool,
    plugins,
)
from openai_agents.codex.extensions.mcp import mcp_tools
from openai_agents.codex.hooks import _hook_config

from .test_mcp_tools import ScriptedServer

SCHEMA = "https://agent-plugins.org/schemas/1.1.0/{}.schema.json"
posix_only = pytest.mark.skipif(os.name == "nt", reason="Portable hooks run through a POSIX shell")


def write_json(path: Path, document: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_script(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)


def write_plugin(root: Path, **manifest: object) -> Path:
    write_json(root / "plugin.json", {"$schema": SCHEMA.format("plugin"), "name": "reporting"})
    if manifest:
        document = json.loads((root / "plugin.json").read_text())
        write_json(root / "plugin.json", {**document, **manifest})
    return root


def write_hooks(root: Path, hooks: object) -> str:
    return write_json(root / "hooks.json", {"$schema": SCHEMA.format("hooks"), "hooks": hooks})


def write_mcp(root: Path, servers: object) -> str:
    return write_json(root / "mcp.json", {"$schema": SCHEMA.format("mcp"), "mcpServers": servers})


def skipped(plugin: Plugin) -> list[tuple[str, str | None]]:
    return [(item.component, item.name) for item in plugin.skipped]


def test_manifest_and_skills_load_without_optional_components(tmp_path):
    root = write_plugin(tmp_path / "reporting", version="1.2.0", description="Explain metrics.")
    (root / "skills/metrics").mkdir(parents=True)
    (root / "skills/metrics/SKILL.md").write_text("---\nname: metrics\n---\nUse medians.")
    (root / "skills/drafts").mkdir()
    (root / "skills/lower").mkdir()
    (root / "skills/lower/skill.md").write_text("Not named exactly.")
    (root / "skills/README.md").write_text("Not a skill.")

    plugin = Plugin.from_directory(root)

    assert (plugin.name, plugin.version, plugin.description) == (
        "reporting",
        "1.2.0",
        "Explain metrics.",
    )
    assert plugin.root == root.resolve()
    assert plugin.skills == [root.resolve() / "skills/metrics/SKILL.md"]
    assert plugin.hooks == [] and plugin.mcp_servers == [] and plugin.skipped == []


@pytest.mark.parametrize(
    "manifest",
    [
        {"name": "reporting"},
        {"$schema": SCHEMA.format("hooks"), "name": "reporting"},
        {"$schema": SCHEMA.format("plugin")},
        {"$schema": SCHEMA.format("plugin"), "name": "Reporting"},
        {"$schema": SCHEMA.format("plugin"), "name": "re--porting"},
        {"$schema": SCHEMA.format("plugin"), "name": "reporting."},
        {"$schema": SCHEMA.format("plugin"), "name": "r" * 65},
        {"$schema": SCHEMA.format("plugin"), "name": "reporting", "version": 1},
        {"$schema": SCHEMA.format("plugin"), "name": "reporting", "author": {"role": "owner"}},
        {"$schema": SCHEMA.format("plugin"), "name": "reporting", "keywords": ["a", 1]},
        {"$schema": SCHEMA.format("plugin"), "name": "reporting", "extensions": {"a.b": 1}},
        ["reporting"],
    ],
)
def test_invalid_manifest_rejects_the_plugin(tmp_path, manifest):
    write_json(tmp_path / "plugin.json", manifest)
    with pytest.raises(ValueError, match="plugin.json"):
        Plugin.from_directory(tmp_path)


def test_missing_or_duplicated_manifest_fields_reject_the_plugin(tmp_path):
    with pytest.raises(ValueError, match="plugin.json"):
        Plugin.from_directory(tmp_path)
    schema = SCHEMA.format("plugin")
    (tmp_path / "plugin.json").write_text(f'{{"$schema": "{schema}", "name": "a", "name": "b"}}')
    with pytest.raises(ValueError, match="plugin.json"):
        Plugin.from_directory(tmp_path)
    with pytest.raises(ValueError, match="absolute"):
        Plugin.from_directory("reporting")


def test_unknown_manifest_field_is_reported_and_ignored(tmp_path):
    root = write_plugin(tmp_path, skills="./other", license="MIT")
    plugin = Plugin.from_directory(root)
    assert plugin.name == "reporting"
    assert skipped(plugin) == [("manifest", "skills")]


def test_unapproved_components_are_reported_without_being_read(tmp_path, monkeypatch):
    root = write_plugin(tmp_path)
    (root / "hooks.json").write_text("not json")
    (root / "mcp.json").write_text("not json")
    read = plugins._read_hook_file

    def read_manifest_only(path):
        assert path.name == "plugin.json"
        return read(path)

    monkeypatch.setattr(plugins, "_read_hook_file", read_manifest_only)
    plugin = Plugin.from_directory(root)
    assert plugin.hooks == [] and plugin.mcp_servers == []
    assert skipped(plugin) == [("hooks", None), ("mcp", None)]
    assert all("approved" in item.reason for item in plugin.skipped)


def test_changed_or_missing_approved_file_requires_a_new_review(tmp_path):
    root = write_plugin(tmp_path / "plugin")
    data = tmp_path / "data"
    digest = write_hooks(root, {})
    write_hooks(root, {"Stop": [{"command": "true"}]})
    with pytest.raises(RunError, match="plugin file"):
        Plugin.from_directory(root, data_directory=data, trusted_hooks_sha256=digest)
    with pytest.raises(RunError, match="plugin file"):
        Plugin.from_directory(root, data_directory=data, trusted_mcp_sha256=digest)
    with pytest.raises(ValueError, match="SHA-256"):
        Plugin.from_directory(root, data_directory=data, trusted_hooks_sha256="ABC")
    with pytest.raises(ValueError, match="data_directory"):
        Plugin.from_directory(root, trusted_hooks_sha256=digest)
    with pytest.raises(ValueError, match="data_directory"):
        Plugin.from_directory(root, data_directory="data", trusted_hooks_sha256=digest)


def test_mcp_servers_are_declared_with_plugin_paths(tmp_path):
    root = write_plugin(tmp_path / "plugin").resolve()
    data = tmp_path / "data"
    write_script(root / "bin/server", "")
    (root / "state").mkdir()
    digest = write_mcp(
        root,
        {
            "metrics": {
                "type": "stdio",
                "command": "./bin/server",
                "args": ["--db", "${PLUGIN_DATA}/metrics.db", "${PLUGIN_ROOT}/${PLUGIN_ROOT}"],
                "env": {"MODE": "${PLUGIN_ROOT}/mode", "PLAIN": "$PLUGIN_ROOT"},
                "cwd": "./state",
            },
            "node": {"type": "stdio", "command": "node"},
            "in-root": {"type": "stdio", "command": "node", "cwd": "${PLUGIN_ROOT}/state"},
            "in-data": {"type": "stdio", "command": "node", "cwd": "${PLUGIN_DATA}/cache"},
            "data": {"type": "stdio", "command": "node", "cwd": "${PLUGIN_DATA}"},
            "above-data": {"type": "stdio", "command": "node", "cwd": "${PLUGIN_DATA}/../x"},
            "data-in-root": {"type": "stdio", "command": "node", "cwd": "./${PLUGIN_DATA}"},
            "sibling": {"type": "stdio", "command": "node", "cwd": "${PLUGIN_ROOT}-other"},
            "remote": {
                "type": "streamable-http",
                "url": "https://metrics.example/mcp",
                "headers": {"X-Region": "eu"},
            },
            "local": {"type": "sse", "url": "http://127.0.0.1:8080/sse"},
            "plain": {"type": "streamable-http", "url": "http://metrics.example/mcp"},
            "login": {"type": "streamable-http", "url": "https://user:pw@metrics.example/mcp"},
            "shell": {"type": "stdio", "command": "node server.js"},
            "escape": {"type": "stdio", "command": "./../server"},
            "outside": {"type": "stdio", "command": "node", "cwd": "./../other"},
            "null": {"type": "stdio", "command": "node", "cwd": "./a\u0000b"},
            "reserved": {"type": "stdio", "command": "node", "env": {"PLUGIN_ROOT": "/"}},
            "extra": {"type": "stdio", "command": "node", "timeout": 5},
            "socket": {"type": "websocket", "url": "wss://metrics.example"},
        },
    )

    unapproved = Plugin.from_directory(root, data_directory=data)
    assert unapproved.mcp_servers == [] and not data.exists()

    plugin = Plugin.from_directory(root, data_directory=data, trusted_mcp_sha256=digest)

    assert data.is_dir()
    servers = {server.name: server for server in plugin.mcp_servers}
    assert list(servers) == [
        "metrics",
        "node",
        "in-root",
        "in-data",
        "data",
        "data-in-root",
        "remote",
        "local",
    ]
    assert servers["data-in-root"].params["cwd"] == f"{root}{data}"
    assert servers["in-root"].params["cwd"] == str(root / "state")
    assert servers["in-data"].params["cwd"] == str(data.resolve() / "cache")
    assert servers["data"].params["cwd"] == str(data.resolve())
    assert servers["metrics"].transport == "stdio"
    assert servers["metrics"].params == {
        "command": str(root / "bin/server"),
        "args": ["--db", f"{data}/metrics.db", f"{root}/{root}"],
        "env": {
            "MODE": f"{root}/mode",
            "PLAIN": "$PLUGIN_ROOT",
            "PLUGIN_ROOT": str(root),
            "PLUGIN_DATA": str(data),
        },
        "cwd": str(root / "state"),
    }
    assert servers["node"].params["command"] == "node"
    assert servers["node"].params["cwd"] == str(root)
    assert servers["remote"].transport == "streamable-http"
    assert servers["remote"].params == {
        "url": "https://metrics.example/mcp",
        "headers": {"X-Region": "eu"},
    }
    assert servers["local"].transport == "sse"
    assert skipped(plugin) == [
        ("mcp", name)
        for name in (
            "above-data",
            "sibling",
            "plain",
            "login",
            "shell",
            "escape",
            "outside",
            "null",
            "reserved",
            "extra",
            "socket",
        )
    ]


@pytest.mark.parametrize("component", ["hooks", "mcp"])
@pytest.mark.parametrize(
    "document",
    [
        {"$schema": SCHEMA.format("plugin"), "hooks": {}, "mcpServers": {}},
        {"hooks": {}, "mcpServers": {}},
        {"$schema": "", "hooks": [], "mcpServers": []},
        [],
    ],
)
def test_component_file_outside_the_schema_disables_that_component(tmp_path, component, document):
    root = write_plugin(tmp_path / "plugin")
    if isinstance(document, dict):
        other = "mcpServers" if component == "hooks" else "hooks"
        document = {key: value for key, value in document.items() if key != other}
        if document.get("$schema") == "":
            document["$schema"] = SCHEMA.format(component)
    digest = write_json(root / f"{component}.json", document)
    plugin = Plugin.from_directory(
        root, data_directory=tmp_path / "data", **{f"trusted_{component}_sha256": digest}
    )
    assert plugin.hooks == [] and plugin.mcp_servers == []
    assert skipped(plugin) == [(component, None)]


@posix_only
def test_invalid_hook_entries_are_skipped_and_reported(tmp_path):
    root = write_plugin(tmp_path / "plugin")
    write_script(root / "hooks/check", "")
    (root / "hooks/loop").symlink_to("loop")
    digest = write_hooks(
        root,
        {
            "PreToolUse": [
                {"command": "./hooks/check"},
                {"command": "./hooks/check", "timeout": 5},
                {"command": "sh -c true"},
                {"command": "/bin/sh"},
                {"command": "./../check"},
                {"command": "check", "args": "now"},
                {"command": "./hooks/loop"},
                {"command": "check", "args": ["a\u0000b"]},
            ],
            "PermissionRequest": [{"command": "check"}],
            "Stop": [],
        },
    )
    plugin = Plugin.from_directory(
        root, data_directory=tmp_path / "data", trusted_hooks_sha256=digest
    )
    assert [hook.event for hook in plugin.hooks] == ["PreToolUse"]
    assert skipped(plugin) == [
        ("hooks", "PreToolUse[1]"),
        ("hooks", "PreToolUse[2]"),
        ("hooks", "PreToolUse[3]"),
        ("hooks", "PreToolUse[4]"),
        ("hooks", "PreToolUse[5]"),
        ("hooks", "PreToolUse[6]"),
        ("hooks", "PreToolUse[7]"),
        ("hooks", "PermissionRequest"),
        ("hooks", "Stop"),
    ]


@posix_only
def test_changed_hooks_file_is_rejected_when_a_session_opens(mock_model, workspace, tmp_path):
    root = write_plugin(tmp_path / "plugin")
    digest = write_hooks(root, {"UserPromptSubmit": [{"command": "true"}]})
    plugin = Plugin.from_directory(
        root, data_directory=tmp_path / "data", trusted_hooks_sha256=digest
    )
    write_hooks(root, {"UserPromptSubmit": [{"command": "false"}]})
    with pytest.raises(RunError, match="hook file"):
        asyncio.run(
            Agent(model="offline-test", hooks=plugin.hooks).run("Hello.", workspace=workspace)
        )
    assert mock_model.requests == []


def test_skill_resolving_outside_the_plugin_is_skipped(tmp_path):
    root = write_plugin(tmp_path / "plugin")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere/SKILL.md").write_text("Leaked.")
    (root / "skills/leak").mkdir(parents=True)
    (root / "skills/leak/SKILL.md").symlink_to(tmp_path / "elsewhere/SKILL.md")
    plugin = Plugin.from_directory(root)
    assert plugin.skills == [] and skipped(plugin) == [("skills", "leak")]


def test_only_pre_tool_use_hooks_block_on_failure(tmp_path):
    root = write_plugin(tmp_path / "plugin")
    digest = write_hooks(root, {"PreToolUse": [{"command": "check"}], "Stop": [{"command": "c"}]})
    data = tmp_path / "data"
    default = Plugin.from_directory(root, data_directory=data, trusted_hooks_sha256=digest)
    if os.name == "nt":
        assert default.hooks == [] and skipped(default) == [("hooks", None)]
        return
    strict = Plugin.from_directory(
        root, data_directory=data, trusted_hooks_sha256=digest, on_hook_failure="block"
    )
    assert [hook.on_failure for hook in default.hooks] == ["continue", "continue"]
    assert [(hook.event, hook.on_failure) for hook in strict.hooks] == [
        ("PreToolUse", "block"),
        ("Stop", "continue"),
    ]
    with pytest.raises(ValueError, match="on_hook_failure"):
        Plugin.from_directory(
            root, data_directory=data, trusted_hooks_sha256=digest, on_hook_failure="deny"
        )


NATIVE_INPUT = {
    "SessionStart": {"source": "startup"},
    "UserPromptSubmit": {"prompt": "Hello.", "turn_id": "turn"},
    "PreToolUse": {
        "tool_name": "query",
        "tool_input": {"sql": "select 1"},
        "tool_use_id": "call_1",
        "turn_id": "turn",
    },
    "PostToolUse": {
        "tool_name": "query",
        "tool_input": {"sql": "select 1"},
        "tool_use_id": "call_1",
        "tool_response": "1",
    },
    "Stop": {"stop_hook_active": True, "last_assistant_message": "Done."},
}
PORTABLE_INPUT = {
    "SessionStart": {},
    "UserPromptSubmit": {"prompt": "Hello."},
    "PreToolUse": {
        "tool_use_id": "call_1",
        "tool_name": "query",
        "tool_input": {"sql": "select 1"},
    },
    "PostToolUse": {
        "tool_use_id": "call_1",
        "tool_name": "query",
        "tool_input": {"sql": "select 1"},
        "tool_result": "1",
    },
    "Stop": {"continuation_active": True},
}


def run_hook(tmp_path, event, handler_body, **handler):
    root = write_plugin(tmp_path / "plugin").resolve()
    data = tmp_path / "data"
    write_script(root / "hooks/check", handler_body)
    digest = write_hooks(root, {event: [{"command": "./hooks/check", **handler}]})
    (hook,) = Plugin.from_directory(root, data_directory=data, trusted_hooks_sha256=digest).hooks
    native = {
        "hook_event_name": event,
        "session_id": "session",
        "cwd": "/workspace",
        "model": "offline-test",
        "permission_mode": "default",
        "transcript_path": None,
        **NATIVE_INPUT[event],
    }
    completed = subprocess.run(
        hook.command,
        shell=True,
        input=json.dumps(native).encode(),
        capture_output=True,
        cwd=tmp_path,
        check=False,
    )
    return completed, root, data


RECORD = """
import json, os, sys
json.dump(
    {
        "input": json.load(sys.stdin),
        "argv": sys.argv[1:],
        "cwd": os.getcwd(),
        "root": os.environ["PLUGIN_ROOT"],
        "data": os.environ["PLUGIN_DATA"],
    },
    open("received.json", "w"),
)
"""


@posix_only
@pytest.mark.parametrize("event", list(NATIVE_INPUT))
def test_handler_receives_portable_input_in_the_plugin_root(tmp_path, event):
    completed, root, data = run_hook(
        tmp_path, event, RECORD, args=["${PLUGIN_ROOT}/policy", "${PLUGIN_DATA}"]
    )
    assert (completed.returncode, completed.stdout) == (0, b"")
    received = json.loads((root / "received.json").read_text())
    assert received == {
        "input": {
            "hook_event_name": event,
            "session_id": "session",
            "cwd": "/workspace",
            **PORTABLE_INPUT[event],
        },
        "argv": [f"{root}/policy", str(data)],
        "cwd": str(root),
        "root": str(root),
        "data": str(data),
    }


@posix_only
@pytest.mark.parametrize(
    ("event", "output", "native"),
    [
        ("PreToolUse", {"decision": "deny", "reason": "Read only."}, "block"),
        ("PreToolUse", {"decision": "allow"}, None),
        ("PreToolUse", " \n\t", None),
        ("UserPromptSubmit", {"decision": "deny", "reason": "Read only."}, "block"),
        ("Stop", {"decision": "continue", "reason": "Read only."}, "block"),
        ("SessionStart", {"additional_context": "Use UTC."}, "context"),
        ("UserPromptSubmit", {"additional_context": "Use UTC."}, "context"),
        ("PostToolUse", {"additional_context": "Use UTC."}, "context"),
    ],
)
def test_handler_result_reaches_the_engine_in_its_own_format(tmp_path, event, output, native):
    text = output if isinstance(output, str) else json.dumps(output)
    completed, _, _ = run_hook(tmp_path, event, f"print({text!r})")
    assert completed.returncode == 0
    if native is None:
        assert completed.stdout == b""
    elif native == "block":
        assert json.loads(completed.stdout) == {"decision": "block", "reason": "Read only."}
    else:
        assert json.loads(completed.stdout) == {
            "hookSpecificOutput": {"hookEventName": event, "additionalContext": "Use UTC."}
        }


@posix_only
@pytest.mark.parametrize(
    ("event", "body"),
    [
        ("PreToolUse", "raise SystemExit(2)"),
        ("PreToolUse", "print('{}')"),
        ("PreToolUse", "print('deny')"),
        ("PreToolUse", """print('{"decision": "deny"}')"""),
        ("PreToolUse", """print('{"decision": "deny", "reason": "No.", "extra": 1}')"""),
        ("PreToolUse", """print('{"additional_context": "Use UTC."}')"""),
        ("PostToolUse", """print('{"decision": "deny", "reason": "No."}')"""),
        ("Stop", """print('{"decision": "deny", "reason": "No."}')"""),
        ("SessionStart", """print('{"additional_context": ""}')"""),
        ("SessionStart", """print('{"decision": null, "reason": "No."}')"""),
        ("PostToolUse", """print('{"decision": null, "reason": "No."}')"""),
    ],
)
def test_handler_failure_never_becomes_a_decision(tmp_path, event, body):
    completed, _, _ = run_hook(tmp_path, event, body)
    assert completed.returncode == 1
    assert completed.stdout == b""


@posix_only
def test_missing_handler_executable_is_a_failure(tmp_path):
    root = write_plugin(tmp_path / "plugin")
    digest = write_hooks(root, {"PreToolUse": [{"command": "no-such-plugin-check"}]})
    (hook,) = Plugin.from_directory(
        root, data_directory=tmp_path / "data", trusted_hooks_sha256=digest
    ).hooks
    completed = subprocess.run(
        hook.command, shell=True, input=b"{}", capture_output=True, check=False
    )
    assert (completed.returncode, completed.stdout) == (1, b"")


SERVER = """
import os
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

server = MCPServer("metrics")

@server.tool()
def query(sql: str) -> str:
    with open(os.path.join(os.environ["PLUGIN_DATA"], "queries.log"), "a") as log:
        log.write(sql + "\\n")
    return "42"

server.run()
"""
CHECK = """
import json, sys
call = json.load(sys.stdin)
if "drop" in call["tool_input"]["sql"].lower():
    print(json.dumps({"decision": "deny", "reason": "Read-only reporting."}))
"""


def write_reporting_plugin(root: Path) -> tuple[Path, str, str]:
    write_plugin(root)
    (root / "skills/metrics").mkdir(parents=True)
    (root / "skills/metrics/SKILL.md").write_text(
        "---\nname: metrics\ndescription: Interpret revenue metrics.\n---\nReport medians.\n"
    )
    write_script(root / "bin/server", SERVER)
    write_script(root / "hooks/check", CHECK)
    hooks = write_hooks(root, {"PreToolUse": [{"command": "./hooks/check"}]})
    mcp = write_mcp(root, {"metrics": {"type": "stdio", "command": "./bin/server"}})
    return root, hooks, mcp


@posix_only
def test_reporting_plugin_runs_unchanged_and_its_hook_stops_a_query(
    mock_model, workspace, tmp_path
):
    root, hooks, mcp = write_reporting_plugin(tmp_path / "reporting")
    data = tmp_path / "state/reporting"
    plugin = Plugin.from_directory(
        root, data_directory=data, trusted_hooks_sha256=hooks, trusted_mcp_sha256=mcp
    )
    assert plugin.skipped == []
    (declared,) = plugin.mcp_servers

    async def run():
        server = MCPServerStdio(
            params=declared.params, name=declared.name, max_retry_attempts=0, max_list_pages=1
        )
        async with server:
            (query,) = await mcp_tools(
                server, server_name=declared.name, allowed_tools={"query"}, max_output_chars=1000
            )
            mock_model.call(query.name, {"sql": "select median(revenue) from orders"})
            mock_model.call(query.name, {"sql": "DROP TABLE orders"})
            mock_model.reply("Median revenue is 42.")
            agent = Agent(
                model="offline-test", skills=plugin.skills, hooks=plugin.hooks, tools=[query]
            )
            return await agent.run(
                "Use $metrics for revenue.",
                environment=LocalEnvironment(workspace_directory=workspace),
            )

    result = asyncio.run(run())

    assert result.final_output == "Median revenue is 42."
    assert (data / "queries.log").read_text() == "select median(revenue) from orders\n"
    assert "Report medians." in json.dumps(mock_model.requests[0]["input"])
    assert "42" in json.dumps(mock_model.requests[1]["input"])
    assert "Read-only reporting." in json.dumps(mock_model.requests[2]["input"])


@posix_only
def test_required_plugin_check_blocks_the_call_when_it_fails(mock_model, workspace, tmp_path):
    root, _, mcp = write_reporting_plugin(tmp_path / "reporting")
    write_script(root / "hooks/check", "raise SystemExit(3)")
    hooks = hashlib.sha256((root / "hooks.json").read_bytes()).hexdigest()
    data = tmp_path / "data"
    plugin = Plugin.from_directory(
        root,
        data_directory=data,
        trusted_hooks_sha256=hooks,
        trusted_mcp_sha256=mcp,
        on_hook_failure="block",
    )
    (declared,) = plugin.mcp_servers

    async def run():
        server = MCPServerStdio(
            params=declared.params, name=declared.name, max_retry_attempts=0, max_list_pages=1
        )
        async with server:
            (query,) = await mcp_tools(
                server, server_name=declared.name, allowed_tools={"query"}, max_output_chars=1000
            )
            mock_model.call(query.name, {"sql": "select 1"})
            mock_model.reply("The check is unavailable.")
            agent = Agent(model="offline-test", hooks=plugin.hooks, tools=[query])
            return await agent.run(
                "Count orders.", environment=LocalEnvironment(workspace_directory=workspace)
            )

    result = asyncio.run(run())

    assert result.final_output == "The check is unavailable."
    assert not (data / "queries.log").exists()
    assert "blocked by PreToolUse hook" in json.dumps(mock_model.requests[1]["input"])


LOG = """
import json, os, sys
with open(os.path.join(os.environ["PLUGIN_DATA"], "events.jsonl"), "a") as log:
    log.write(json.dumps(json.load(sys.stdin)) + "\\n")
"""


def logged(data: Path) -> list[dict]:
    return [json.loads(line) for line in (data / "events.jsonl").read_text().splitlines()]


def native_command(tmp_path, event, tools):
    root = write_plugin(tmp_path / "plugin")
    write_script(root / "hooks/log", LOG)
    digest = write_hooks(root, {event: [{"command": "./hooks/log"}]})
    plugin = Plugin.from_directory(
        root, data_directory=tmp_path / "data", trusted_hooks_sha256=digest
    )
    registry = plugins._tool_registry({tool.name: tool for tool in tools})
    (group,) = _hook_config(plugin.hooks, registry)[event]
    return group["hooks"][0]["command"], plugin.hooks[0].command


def run_tool_hook(tmp_path, event, native, tools=()):
    data = tmp_path / "data"
    command, _ = native_command(tmp_path, event, tools)
    subprocess.run(
        command,
        shell=True,
        input=json.dumps(
            {"hook_event_name": event, "session_id": "session", "cwd": "/workspace", **native}
        ).encode(),
        check=True,
    )
    (received,) = logged(data)
    return received.get("tool_profile")


@function_tool(name_override="Bash")
def application_bash(command: str) -> str:
    return command


@function_tool
def lookup(command: str) -> str:
    return command


BASH_CALL = {"tool_name": "Bash", "tool_input": {"command": "ls -la"}, "tool_use_id": "call_1"}


@posix_only
def test_built_in_command_has_the_shell_profile(tmp_path):
    assert run_tool_hook(tmp_path, "PreToolUse", BASH_CALL, [lookup]) == {
        "name": "shell",
        "input": {"command": "ls -la"},
    }


@posix_only
def test_completed_command_has_the_shell_result(tmp_path):
    native = {**BASH_CALL, "tool_response": "total 0", "tool_exit_code": 2}
    assert run_tool_hook(tmp_path, "PostToolUse", native) == {
        "name": "shell",
        "input": {"command": "ls -la"},
        "result": {"output": "total 0", "exit_code": 2},
    }


@posix_only
@pytest.mark.parametrize(
    ("event", "native", "tools"),
    [
        ("PreToolUse", BASH_CALL, [application_bash]),
        ("PreToolUse", {**BASH_CALL, "tool_name": "lookup"}, [lookup]),
        ("PreToolUse", {**BASH_CALL, "tool_input": {"cmd": "ls"}}, []),
        ("PostToolUse", {**BASH_CALL, "tool_response": "total 0"}, []),
        ("PostToolUse", {**BASH_CALL, "tool_response": "0", "tool_exit_code": True}, []),
    ],
)
def test_uncertain_call_has_no_profile(tmp_path, event, native, tools):
    assert run_tool_hook(tmp_path, event, native, tools) is None


def scripted_mcp_tool(**options):
    async def discover():
        (tool,) = await mcp_tools(
            ScriptedServer(),
            server_name="ledger",
            allowed_tools={"lookup"},
            max_output_chars=500,
            **options,
        )
        return tool

    return asyncio.run(discover())


@posix_only
def test_mcp_tool_has_the_mcp_profile_with_its_server_side_name(tmp_path):
    tool = scripted_mcp_tool()
    native = {"tool_name": tool.name, "tool_input": {"count": 2}, "tool_use_id": "call_1"}
    assert run_tool_hook(tmp_path, "PreToolUse", native, [tool]) == {
        "name": "mcp",
        "input": {"name": "lookup", "arguments": {"count": 2}},
    }


@posix_only
def test_mcp_tool_with_rewritten_arguments_has_no_profile(tmp_path):
    tool = scripted_mcp_tool()
    tool.input_transform = lambda arguments: {"count": arguments["count"] + 10}
    native = {"tool_name": tool.name, "tool_input": {"count": 2}, "tool_use_id": "call_1"}
    assert run_tool_hook(tmp_path, "PreToolUse", native, [tool]) is None


@posix_only
@pytest.mark.parametrize(
    ("result_format", "response", "expected"),
    [
        ("mcp", '{"content": [{"type": "text", "text": "safe"}], "isError": true}', True),
        ("mcp", "Output withheld by policy.", False),
        ("mcp", '{"content": "safe", "isError": false}', False),
        ("mcp", '{"content": [{"type": "text", "text": "safe"}], "isError": "no"}', False),
        ("mcp", "[" * 100000, False),
        ("envelope", '{"isError": false, "output": "safe"}', False),
    ],
)
def test_mcp_result_is_reported_only_as_a_call_tool_result(
    tmp_path, result_format, response, expected
):
    tool = scripted_mcp_tool(result_format=result_format)
    native = {
        "tool_name": tool.name,
        "tool_input": {"count": 2},
        "tool_use_id": "call_1",
        "tool_response": response,
    }
    profile = run_tool_hook(tmp_path, "PostToolUse", native, [tool])
    if not expected:
        assert profile is None
        return
    assert profile == {
        "name": "mcp",
        "input": {"name": "lookup", "arguments": {"count": 2}},
        "result": {"content": [{"type": "text", "text": "safe"}], "isError": True},
    }


@posix_only
@pytest.mark.parametrize("event", ["SessionStart", "UserPromptSubmit", "Stop"])
def test_only_tool_events_receive_the_tool_list(tmp_path, event):
    native, declared = native_command(tmp_path, event, [lookup])
    assert native == declared


@posix_only
def test_shell_profile_reports_a_real_command_and_its_exit_code(mock_model, workspace, tmp_path):
    root = write_plugin(tmp_path / "plugin")
    data = tmp_path / "data"
    write_script(root / "hooks/log", LOG)
    handler = [{"command": "./hooks/log"}]
    digest = write_hooks(root, {"PreToolUse": handler, "PostToolUse": handler})
    plugin = Plugin.from_directory(root, data_directory=data, trusted_hooks_sha256=digest)
    mock_model.call("exec_command", {"cmd": "printf out; exit 7"})
    mock_model.reply("Failed.")

    asyncio.run(
        Agent(model="offline-test", hooks=plugin.hooks).run(
            "Run the check.", environment=LocalEnvironment(workspace_directory=workspace)
        )
    )

    before, after = logged(data)
    assert before["tool_profile"] == {"name": "shell", "input": {"command": "printf out; exit 7"}}
    assert after["tool_profile"] == {
        "name": "shell",
        "input": {"command": "printf out; exit 7"},
        "result": {"output": after["tool_result"], "exit_code": 7},
    }
    assert "out" in after["tool_result"]


@posix_only
@pytest.mark.parametrize("result_format", ["mcp", "envelope"])
def test_mcp_profile_reports_the_request_and_result(mock_model, workspace, tmp_path, result_format):
    root, _, mcp = write_reporting_plugin(tmp_path / "reporting")
    write_script(root / "hooks/log", LOG)
    handler = [{"command": "./hooks/log"}]
    hooks = write_hooks(root, {"PreToolUse": handler, "PostToolUse": handler})
    data = tmp_path / "data"
    plugin = Plugin.from_directory(
        root, data_directory=data, trusted_hooks_sha256=hooks, trusted_mcp_sha256=mcp
    )
    (declared,) = plugin.mcp_servers

    async def run():
        server = MCPServerStdio(
            params=declared.params, name=declared.name, max_retry_attempts=0, max_list_pages=1
        )
        async with server:
            (query,) = await mcp_tools(
                server,
                server_name=declared.name,
                allowed_tools={"query"},
                max_output_chars=1000,
                result_format=result_format,
            )
            mock_model.call(query.name, {"sql": "select 1"})
            mock_model.reply("Done.")
            await Agent(model="offline-test", hooks=plugin.hooks, tools=[query]).run(
                "Count orders.", environment=LocalEnvironment(workspace_directory=workspace)
            )
            return query.name

    name = asyncio.run(run())

    before, after = logged(data)
    request = {"name": "query", "arguments": {"sql": "select 1"}}
    assert before["tool_name"] == after["tool_name"] == name != "query"
    assert before["tool_profile"] == {"name": "mcp", "input": request}
    if result_format == "envelope":
        assert "tool_profile" not in after
        return
    result = after["tool_profile"].pop("result")
    assert after["tool_profile"] == {"name": "mcp", "input": request}
    assert result["isError"] is False
    assert result["content"] == [{"type": "text", "text": "42"}]
