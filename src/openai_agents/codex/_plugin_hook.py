"""Run one Agent Plugins hook handler using only the host interpreter's standard library."""

import base64
import json
import os
import shutil
import subprocess
import sys
from typing import Any

_CONTEXT_EVENTS = ("SessionStart", "UserPromptSubmit", "PostToolUse")
_DECISIONS = {"PreToolUse": "deny", "UserPromptSubmit": "deny", "Stop": "continue"}


def call_tool_result(response: Any) -> dict[str, Any] | None:
    result = json.loads(response) if isinstance(response, str) else response
    if (
        isinstance(result, dict)
        and isinstance(result.get("content"), list)
        and type(result.get("isError")) is bool
    ):
        return result
    return None


def tool_profile(event: str, hook: dict[str, Any], tools: dict[str, Any]) -> dict[str, Any] | None:
    name, arguments = hook["tool_name"], hook["tool_input"]
    if not isinstance(arguments, dict):
        return None
    request = tools["mcp"].get(name)
    if request is not None:
        profile = {"name": "mcp", "input": {"name": request, "arguments": arguments}}
        if event == "PostToolUse":
            try:
                result = call_tool_result(hook["tool_response"])
            except (ValueError, RecursionError):
                result = None
            if result is None:
                return None
            profile["result"] = result
        return profile
    command = arguments.get("command")
    if name != tools["shell"] or not isinstance(command, str):
        return None
    profile = {"name": "shell", "input": {"command": command}}
    if event == "PostToolUse":
        output, exit_code = hook["tool_response"], hook.get("tool_exit_code")
        if not isinstance(output, str) or type(exit_code) is not int:
            return None
        profile["result"] = {"output": output, "exit_code": exit_code}
    return profile


def portable_input(
    event: str, hook: dict[str, Any], tools: dict[str, Any] | None = None
) -> dict[str, Any]:
    payload = {"hook_event_name": event, "session_id": hook["session_id"], "cwd": hook["cwd"]}
    if event == "UserPromptSubmit":
        payload["prompt"] = hook["prompt"]
    elif event in ("PreToolUse", "PostToolUse"):
        for key in ("tool_use_id", "tool_name", "tool_input"):
            payload[key] = hook[key]
        if event == "PostToolUse":
            payload["tool_result"] = hook["tool_response"]
        profile = None if tools is None else tool_profile(event, hook, tools)
        if profile is not None:
            payload["tool_profile"] = profile
    elif event == "Stop":
        payload["continuation_active"] = hook["stop_hook_active"]
    return payload


def native_output(event: str, result: Any) -> dict[str, Any] | None:
    if not isinstance(result, dict):
        raise ValueError("Expected one JSON object")
    if event == "PreToolUse" and result == {"decision": "allow"}:
        return None
    text = result.get("additional_context", result.get("reason"))
    if not isinstance(text, str) or not text:
        raise ValueError("Expected nonempty text")
    if set(result) == {"additional_context"} and event in _CONTEXT_EVENTS:
        return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}
    if (
        set(result) == {"decision", "reason"}
        and event in _DECISIONS
        and result["decision"] == _DECISIONS[event]
    ):
        return {"decision": "block", "reason": text}
    raise ValueError("Unsupported result")


def main() -> int:
    try:
        handler = json.loads(base64.b64decode(sys.argv[1]))
        event = handler["event"]
        tools = json.loads(base64.b64decode(sys.argv[2])) if len(sys.argv) > 2 else None
        payload = portable_input(event, json.loads(sys.stdin.buffer.read()), tools)
        command = handler["command"]
        executable = command if os.path.isabs(command) else shutil.which(command)
        if executable is None:
            return 1
        completed = subprocess.run(
            [executable, *handler["args"]],
            input=json.dumps(payload).encode(),
            stdout=subprocess.PIPE,
            cwd=handler["root"],
            env={**os.environ, "PLUGIN_ROOT": handler["root"], "PLUGIN_DATA": handler["data"]},
            check=False,
        )
        if completed.returncode != 0:
            return 1
        if not completed.stdout.strip(b" \t\r\n"):
            return 0
        reply = native_output(event, json.loads(completed.stdout))
    except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError):
        return 1
    if reply is not None:
        sys.stdout.write(json.dumps(reply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
