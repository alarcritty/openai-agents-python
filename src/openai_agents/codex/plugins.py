from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args
from urllib.parse import urlsplit

from openai_agents.codex.errors import RunError
from openai_agents.codex.hooks import Hook, _hook_object, _PluginHook, _read_hook_file
from openai_agents.codex.tool import FunctionTool, _MCPHandler

__all__ = ["Plugin", "PluginMCPServer", "SkippedPluginComponent"]

_SCHEMA = "https://agent-plugins.org/schemas/1.1.0/{}.schema.json"
_MANIFEST_STRINGS = (
    "version",
    "displayName",
    "description",
    "homepage",
    "repository",
    "license",
    "privacyPolicyUrl",
    "termsOfServiceUrl",
)
_MANIFEST_FIELDS = {"$schema", "name", "author", "keywords", "extensions", *_MANIFEST_STRINGS}
_PortableEvent = Literal["SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"]
_Transport = Literal["stdio", "streamable-http", "sse"]
_EVENTS: dict[str, _PortableEvent] = {event: event for event in get_args(_PortableEvent)}
_TRANSPORTS: dict[str, _Transport] = {kind: kind for kind in get_args(_Transport)}
_PLACEHOLDER = re.compile(r"\$\{(PLUGIN_ROOT|PLUGIN_DATA)\}")
_SHELL_TOOL = "Bash"
_ADAPTER = Path(__file__).with_name("_plugin_hook.py")


@dataclass(frozen=True, kw_only=True)
class PluginMCPServer:
    """One server from `mcp.json`. The application connects it and selects its tools."""

    name: str
    transport: _Transport
    params: dict[str, Any] = field(repr=False)
    """Arguments for the matching `openai_agents.classic.mcp` server class."""


@dataclass(frozen=True, kw_only=True)
class SkippedPluginComponent:
    """A part of the package that was left out."""

    component: Literal["manifest", "skills", "mcp", "hooks"]
    name: str | None
    """The field, skill, server, event or handler. `None` covers the whole component."""
    reason: str


@dataclass(frozen=True, kw_only=True)
class Plugin:
    """A local Agent Plugins 1.1 package.

    ```python
    from openai_agents.codex import Agent, Plugin

    plugin = Plugin.from_directory(
        "/opt/plugins/reporting",
        data_directory="/var/lib/myapp/reporting",
        trusted_hooks_sha256=reviewed_hooks_digest,
    )
    if plugin.skipped:
        raise SystemExit(plugin.skipped)
    agent = Agent(model="gpt-6.2-sol", skills=plugin.skills, hooks=plugin.hooks)
    ```
    """

    name: str
    root: Path
    version: str | None = None
    description: str | None = None
    skills: list[Path] = field(default_factory=list)
    """`SKILL.md` paths for `Agent.skills`."""
    hooks: list[Hook] = field(default_factory=list)
    """Approved portable handlers for `Agent.hooks`."""
    mcp_servers: list[PluginMCPServer] = field(default_factory=list)
    skipped: list[SkippedPluginComponent] = field(default_factory=list)

    @staticmethod
    def from_directory(
        path: str | os.PathLike[str],
        *,
        data_directory: str | os.PathLike[str] | None = None,
        trusted_hooks_sha256: str | None = None,
        trusted_mcp_sha256: str | None = None,
        on_hook_failure: Literal["continue", "block"] = "continue",
    ) -> Plugin:
        """Load an explicitly selected package directory.

        `plugin.json` must be valid or the call raises `ValueError`. Skills load
        from `skills/*/SKILL.md`. `hooks.json` and `mcp.json` are executable
        configuration. Each loads only with the SHA-256 hex digest of the bytes
        you reviewed, and is otherwise reported in `skipped` without being read.
        A missing or changed approved file raises `RunError`. Both need an
        absolute `data_directory`, which the SDK creates and passes as
        `PLUGIN_DATA`.

        Hooks follow the rules of `Hook.from_file`. They run on the selected
        executor through this Python interpreter, so use a local environment.
        A handler failure is not a denial unless `on_hook_failure="block"`,
        which applies to `PreToolUse`. Windows hosts skip hooks.

        Tool events carry a `tool_profile` only when the call is certain to
        match one. Built-in commands get `shell`, unless an application tool
        is named `Bash`, and after the call only when the exit code is known.
        Tools from `mcp_tools` get `mcp`, unless an `input_transform` changes
        their arguments, and after the call only with `result_format="mcp"`.
        Other calls have no profile.

        Nothing starts an MCP server. Pass `PluginMCPServer.params` to the
        matching server class and choose tools with `mcp_tools`.

        Invalid skills, servers, handlers and unknown manifest fields are left
        out and listed in `skipped`. Check it before relying on a required part.
        """
        root = Path(path)
        if not root.is_absolute():
            raise ValueError("Plugin path must be absolute")
        root = root.resolve()
        if on_hook_failure not in ("continue", "block"):
            raise ValueError("on_hook_failure must be 'continue' or 'block'")
        digests = {"hooks": trusted_hooks_sha256, "mcp": trusted_mcp_sha256}
        for digest in digests.values():
            if digest is not None and not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Trusted digests must be lowercase SHA-256 hex digests")
        data = None if data_directory is None else Path(data_directory)
        if any(digests.values()) and (data is None or not data.is_absolute()):
            raise ValueError("Approved hooks and MCP servers need an absolute data_directory")

        skipped: list[SkippedPluginComponent] = []
        manifest = _manifest(root, skipped)
        skills = _skills(root, skipped)
        hooks: list[Hook] = []
        servers: list[PluginMCPServer] = []
        for component, digest in digests.items():
            source = root / f"{component}.json"
            if digest is None or data is None:
                if os.path.lexists(source):
                    skipped.append(_skip(component, None, "The file is not approved"))
                continue
            document = _component(source, digest, component)
            data.mkdir(parents=True, exist_ok=True)
            if document is None:
                reason = f"{source.name} does not match the Agent Plugins 1.1.0 schema"
                skipped.append(_skip(component, None, reason))
            elif component == "hooks":
                hooks = _hooks(root, data, source, digest, document, on_hook_failure, skipped)
            else:
                servers = _mcp_servers(root, data, document, skipped)
        return Plugin(
            name=manifest["name"],
            root=root,
            version=manifest.get("version"),
            description=manifest.get("description"),
            skills=skills,
            hooks=hooks,
            mcp_servers=servers,
            skipped=skipped,
        )


def _skip(component: Any, name: str | None, reason: str) -> SkippedPluginComponent:
    return SkippedPluginComponent(component=component, name=name, reason=reason)


def _json(contents: bytes | None) -> Any:
    if contents is None:
        return None
    try:
        return json.loads(contents, object_pairs_hook=_hook_object)
    except (ValueError, RecursionError):
        return None


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, str) and "\0" not in item for item in value
    )


def _string_map(value: Any) -> bool:
    return isinstance(value, dict) and all(isinstance(item, str) for item in value.values())


def _extensions(value: Any) -> bool:
    return isinstance(value, dict) and all(isinstance(item, dict) for item in value.values())


def _inside(directory: Path, path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(directory.resolve())
    except (OSError, RuntimeError, ValueError):
        return False


def _manifest(root: Path, skipped: list[SkippedPluginComponent]) -> dict[str, Any]:
    document = _json(_read_hook_file(root / "plugin.json"))
    if not isinstance(document, dict):
        raise ValueError("Invalid plugin.json")
    for unknown in sorted(set(document) - _MANIFEST_FIELDS):
        skipped.append(_skip("manifest", unknown, "Unknown plugin.json field"))
    name = document.get("name")
    author = document.get("author", {})
    if (
        document.get("$schema") != _SCHEMA.format("plugin")
        or not isinstance(name, str)
        or not 1 <= len(name) <= 64
        or not re.match("[a-z0-9]", name)
        or re.search(r"[^a-z0-9.-]|[.-]$|--|\.\.", name)
        or not all(isinstance(document.get(key, ""), str) for key in _MANIFEST_STRINGS)
        or not _string_map(author)
        or set(author) - {"name", "email", "url"}
        or not _strings(document.get("keywords", []))
        or not _extensions(document.get("extensions", {}))
    ):
        raise ValueError("plugin.json does not match the Agent Plugins 1.1.0 schema")
    return document


def _skills(root: Path, skipped: list[SkippedPluginComponent]) -> list[Path]:
    directory = root / "skills"
    if not os.path.lexists(directory):
        return []
    if not directory.is_dir() or not _inside(root, directory):
        skipped.append(_skip("skills", None, "skills is not a directory in the plugin"))
        return []
    skills = []
    for child in sorted(directory.iterdir()):
        document = child / "SKILL.md"
        if not child.is_dir() or "SKILL.md" not in os.listdir(child):
            continue
        if document.is_file() and _inside(root, document):
            skills.append(document)
        else:
            skipped.append(_skip("skills", child.name, "SKILL.md is not a file in the plugin"))
    return skills


def _component(source: Path, digest: str, key: str) -> dict[str, Any] | None:
    contents = _read_hook_file(source)
    if contents is None or hashlib.sha256(contents).hexdigest() != digest:
        raise RunError(
            "An approved plugin file changed or is unavailable. "
            "Review the plugin and load it again.",
            code="session_bindings_required",
        )
    document = _json(contents)
    entries = "mcpServers" if key == "mcp" else "hooks"
    if (
        not isinstance(document, dict)
        or set(document) != {"$schema", entries}
        or document["$schema"] != _SCHEMA.format(key)
        or not isinstance(document[entries], dict)
    ):
        return None
    entries_value: dict[str, Any] = document[entries]
    return entries_value


def _executable(root: Path, token: Any) -> str | None:
    if not isinstance(token, str) or "\0" in token:
        return None
    if token.startswith("./"):
        path = root / token
        return str(path.resolve()) if _inside(root, path) else None
    if not token or any(c.isspace() or c in "/\\" for c in token):
        return None
    return token


def _expand(text: str, root: Path, data: Path) -> str:
    values = {"PLUGIN_ROOT": str(root), "PLUGIN_DATA": str(data)}
    return _PLACEHOLDER.sub(lambda match: values[match.group(1)], text)


def _hooks(
    root: Path,
    data: Path,
    source: Path,
    digest: str,
    events: dict[str, Any],
    on_failure: Literal["continue", "block"],
    skipped: list[SkippedPluginComponent],
) -> list[Hook]:
    if sys.platform == "win32":
        skipped.append(_skip("hooks", None, "Portable hooks need a POSIX shell"))
        return []
    hooks: list[Hook] = []
    for key, handlers in events.items():
        event = _EVENTS.get(key)
        if event is None or not isinstance(handlers, list) or not handlers:
            skipped.append(_skip("hooks", key, "Unsupported event or handler list"))
            continue
        for index, handler in enumerate(handlers):
            valid = isinstance(handler, dict) and not set(handler) - {
                "command",
                "args",
                "extensions",
            }
            command = _executable(root, handler.get("command")) if valid else None
            if (
                command is None
                or not _strings(handler.get("args", []))
                or not _extensions(handler.get("extensions", {}))
            ):
                skipped.append(_skip("hooks", f"{event}[{index}]", "Invalid handler"))
                continue
            handler_spec = {
                "event": event,
                "command": command,
                "args": [_expand(arg, root, data) for arg in handler.get("args", [])],
                "root": str(root),
                "data": str(data),
            }
            encoded = base64.b64encode(json.dumps(handler_spec).encode()).decode()
            hooks.append(
                _PluginHook(
                    event=event,
                    command=shlex.join([sys.executable, "-I", str(_ADAPTER), encoded]),
                    on_failure=on_failure if event == "PreToolUse" else "continue",
                    source=source,
                    trusted_sha256=digest,
                )
            )
    return hooks


def _tool_registry(functions: dict[str, FunctionTool]) -> dict[str, Any]:
    mcp = {}
    for name, tool in functions.items():
        binding = getattr(tool.handler, "__self__", None)
        if isinstance(binding, _MCPHandler) and tool.input_transform is None:
            mcp[name] = binding.tool
    return {"mcp": mcp, "shell": None if _SHELL_TOOL in functions else _SHELL_TOOL}


def _endpoint(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
        if parts.scheme not in ("http", "https") or not host or parts.fragment:
            return False
        if parts.username is not None or parts.password is not None:
            return False
        if parts.scheme == "https" or host == "localhost":
            return True
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _stdio(root: Path, data: Path, server: dict[str, Any]) -> dict[str, Any] | None:
    command = _executable(root, server.get("command"))
    args = server.get("args", [])
    env = server.get("env", {})
    cwd = server.get("cwd", "./")
    if (
        set(server) - {"type", "command", "args", "env", "cwd", "extensions"}
        or command is None
        or not _strings(args)
        or not _string_map(env)
        or {"PLUGIN_ROOT", "PLUGIN_DATA"} & set(env)
        or not isinstance(cwd, str)
        or not _extensions(server.get("extensions", {}))
    ):
        return None
    if cwd.startswith("./"):
        base, directory = root, root / _expand(cwd, root, data)
    elif re.match(r"\$\{PLUGIN_ROOT\}(/|$)", cwd):
        base, directory = root, Path(_expand(cwd, root, data))
    elif re.match(r"\$\{PLUGIN_DATA\}(/|$)", cwd):
        base, directory = data, Path(_expand(cwd, root, data))
    else:
        return None
    if not _inside(base, directory):
        return None
    return {
        "command": command,
        "args": [_expand(arg, root, data) for arg in args],
        "env": {
            **{key: _expand(value, root, data) for key, value in env.items()},
            "PLUGIN_ROOT": str(root),
            "PLUGIN_DATA": str(data),
        },
        "cwd": str(directory.resolve()),
    }


def _http(server: dict[str, Any]) -> dict[str, Any] | None:
    headers = server.get("headers", {})
    if (
        set(server) - {"type", "url", "headers", "extensions"}
        or not _endpoint(server.get("url"))
        or not _string_map(headers)
        or not _extensions(server.get("extensions", {}))
    ):
        return None
    return {"url": server["url"], "headers": dict(headers)}


def _mcp_servers(
    root: Path, data: Path, entries: dict[str, Any], skipped: list[SkippedPluginComponent]
) -> list[PluginMCPServer]:
    servers = []
    for name, server in entries.items():
        kind = server.get("type") if isinstance(server, dict) else None
        transport = _TRANSPORTS.get(kind) if isinstance(kind, str) else None
        params = None
        if transport == "stdio":
            params = _stdio(root, data, server)
        elif transport is not None:
            params = _http(server)
        if transport is None or params is None:
            skipped.append(_skip("mcp", name, "Invalid server"))
        else:
            servers.append(PluginMCPServer(name=name, transport=transport, params=params))
    return servers
