"""Secret write guard: the agent may read a secret, but not copy it out.

Found by the eval: asked to document an app's configuration, the model read
`.env` and wrote the real API key into SETUP.md ("replace the test key
zq7-... with yours"). Sensitivity routing kept the key away from cloud
models - but not out of a file that would be committed and shared.

The guard remembers every restricted value (keys, tokens, passwords, private
keys - what the detector rates restricted) that appears in a tool result,
and blocks a later call whose input contains one: file writes and edits,
shell commands, applied change sets and MCP tools. The model is told to
refer to the secret by its name instead. Writing a value back to the file
it came from (editing .env itself) is allowed.

Short values (under 8 characters) are not tracked: they would block
ordinary text.
"""

from __future__ import annotations

import json

from harness.hooks import HookEvent, HookManager, HookResult
from harness.sensitivity import Detector, Level

MIN_LEN = 8
GUARDED = r"edit_file|write_file|apply_patch|run_shell|apply_changes|bg_start|bg_send|mcp__.*"


class SecretGuard:
    def __init__(self, detector: Detector | None = None):
        self.detector = detector or Detector()
        self.seen: dict[str, str] = {}  # secret value -> where it was read

    def on_result(self, ev: HookEvent) -> None:
        text = ev.tool_result or ""
        if not text:
            return
        source = (ev.tool_input or {}).get("path") or ev.tool_name or "a tool result"
        for sp in self.detector.spans(text):
            value = text[sp.start:sp.end].strip()
            if sp.level >= Level.RESTRICTED and len(value) >= MIN_LEN:
                self.seen.setdefault(value, str(source))

    def on_call(self, ev: HookEvent) -> HookResult | None:
        if not self.seen:
            return None
        payload = json.dumps(ev.tool_input or {}, ensure_ascii=False)
        target = (ev.tool_input or {}).get("path")
        for value, source in self.seen.items():
            if value in payload or json.dumps(value)[1:-1] in payload:
                if target and target == source and ev.tool_name in ("edit_file", "write_file"):
                    continue  # editing the secret's own file
                return HookResult(block=True, reason=(
                    f"This call contains a secret value you read from {source}. Secrets must not be copied "
                    "into files, commands or other tools. Refer to it by its name (e.g. the environment "
                    "variable) or a placeholder like <your-key> instead."))
        return None

    def install(self, hooks: HookManager) -> None:
        hooks.register("PostToolUse", self.on_result, name="secret-guard-observe")
        hooks.register("PreToolUse", self.on_call, matcher=GUARDED, name="secret-guard")


def install(hooks: HookManager, detector: Detector | None = None) -> SecretGuard:
    guard = SecretGuard(detector)
    guard.install(hooks)
    return guard

