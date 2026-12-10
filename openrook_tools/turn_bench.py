"""Time a few chat turns of a living character, call by call, on a scratch copy.

The character's data folder and personality file are copied into a work folder
first, with a configuration that points at the copies; nothing is ever written
to the source folder, the source personality file or the source configuration.
The turns go through the same session manager, backend and deferred post-reply
work the app uses, as one conversation: the hot session of the person who
talks is removed from the copy first, so it starts fresh (what the character
remembers of them stays). After each reply the deferred work (the private
thought and whatever else runs after the reply) is drained before the next
message, as it is when a person takes a moment to answer.

For every turn it reports the wait before the reply was handed over, the time
of the work after it by purpose, and how long a person who answered at once
would have waited for that work: the next turn completes the private thought and
the lie capture first, and nothing else (development waits for a quiet moment).
For every model call it reports its purpose, the prompt's size, prompt, cached,
completion and reasoning tokens as the server reports them, its seconds, and how
many requests the transport made for it with the seconds of each. It also keeps
what the reading made of the message and what the decision granted, so two runs
can be compared.

    python3 -m openrook_tools.turn_bench --config runtime_config.yaml --data data \\
        --soul soul.yaml --work /tmp/bench [--messages messages.json] [--account web:ID] [--open]

The configuration's backend settings are used as they are. The report never
holds the API key, the owner token or any other configured secret.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Callable

DEFAULT_MESSAGES = Path(__file__).with_name("turn_bench_messages.json")
WORK_CONFIG = "runtime_config.yaml"
WORK_DATA = "data"
WORK_SOUL = "soul.yaml"
DRAIN_SECONDS = 900.0   # how long the deferred work after one reply may take before it is given up
# The work after a reply that the person's next turn completes before it starts.
NEXT_TURN_WAITS_FOR = ("private_thought", "lie_capture")
# Settings that would reach outside the scratch copy or start work of its own beside the turns.
QUIET = {"telegram_token": "", "console_enabled": False, "life_enabled": False, "proactive_enabled": False}


def prepare_workspace(config: str | Path, data: str | Path, soul: str | Path, work: str | Path, *,
                      owner_only: bool | None = None) -> Path:
    """Copy the data folder and personality file into ``work`` and write a configuration for the copies.

    ``work`` must not exist yet or be empty, and must lie outside the data folder.
    Returns the path of the written configuration.
    """
    import yaml

    config, data, soul, work = (Path(p).expanduser().resolve() for p in (config, data, soul, work))
    if not data.is_dir() or not soul.is_file() or not config.is_file():
        raise ValueError("the configuration, data folder and personality file must exist")
    if work == data or data in work.parents or work in data.parents:
        raise ValueError("the work folder must lie outside the data folder")
    if work.exists() and any(work.iterdir()):
        raise ValueError("the work folder must be new or empty")
    work.mkdir(parents=True, exist_ok=True)
    shutil.copytree(data, work / WORK_DATA, symlinks=True)
    shutil.copy2(soul, work / WORK_SOUL)
    with open(config, encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    if not isinstance(settings, dict):
        raise ValueError("the configuration is not a mapping")
    settings.update(QUIET, data_dir=str(work / WORK_DATA), soul_path=str(work / WORK_SOUL),
                    tools_workspace=str(work / WORK_DATA / "workspace"))
    if owner_only is not None:
        settings["owner_only"] = owner_only
    target = work / WORK_CONFIG
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        yaml.safe_dump(settings, handle, sort_keys=False, allow_unicode=True)
    return target


class CallLog:
    """Every model call of the run, in order, with the turn and stage it belongs to."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.turn = 0
        self.stage = "setup"
        self._lock = threading.Lock()

    def add(self, item: dict[str, Any]) -> None:
        with self._lock:
            self.calls.append({"turn": self.turn, "stage": self.stage, **item})

    def of(self, turn: int) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self.calls if item["turn"] == turn]


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def usage_facts(usage: Any) -> dict[str, int | None]:
    """Prompt, cached, completion and reasoning tokens from a chat-completions ``usage`` object."""
    usage = usage if isinstance(usage, dict) else {}
    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    completion_details = (usage.get("completion_tokens_details")
                          if isinstance(usage.get("completion_tokens_details"), dict) else {})
    cached = _count(prompt_details.get("cached_tokens"))
    if cached is None:
        cached = _count(usage.get("prompt_cache_hit_tokens"))
    return {"prompt_tokens": _count(usage.get("prompt_tokens")), "cached_tokens": cached,
            "completion_tokens": _count(usage.get("completion_tokens")),
            "reasoning_tokens": _count(completion_details.get("reasoning_tokens"))}


class RecordingBackend:
    """The configured backend, unchanged, with each call written to a :class:`CallLog`."""

    def __init__(self, inner: Any, log: CallLog) -> None:
        self._inner = inner
        self._log = log

    def generate(self, system_prompt: str, user_message: str, *, response_schema: dict | None = None) -> str:
        from core.inference import active_phase

        kwargs = {} if response_schema is None else {"response_schema": response_schema}
        phase = active_phase() or "unnamed"
        started = time.monotonic()
        status = "ok"
        try:
            return self._inner.generate(system_prompt, user_message, **kwargs)
        except Exception as error:
            status = type(error).__name__   # never the message: it can carry a URL or a key
            raise
        finally:
            seconds = time.monotonic() - started
            metadata = getattr(self._inner, "last_response_metadata", None)
            metadata = metadata if isinstance(metadata, dict) else {}
            requests = [item for item in metadata.get("transport_attempts") or [] if isinstance(item, dict)]
            self._log.add({
                "phase": phase, "seconds": round(seconds, 2), "status": status,
                "structured": response_schema is not None,
                "system_chars": len(system_prompt), "input_chars": len(user_message),
                "system_sha": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12],
                "finish_reason": metadata.get("finish_reason") if status == "ok" else None,
                "max_tokens": metadata.get("max_tokens"),
                # How many requests the transport made, and the seconds of each: counts and times only.
                "requests": len(requests),
                "request_seconds": [round(float(item.get("duration_ms") or 0) / 1000, 2) for item in requests],
                "idle_reset": bool(metadata.get("idle_session_reset")),
                **usage_facts(metadata.get("usage") if status == "ok" else None),
            })

    @property
    def last_response_metadata(self) -> dict[str, Any]:
        metadata = getattr(self._inner, "last_response_metadata", None)
        return metadata if isinstance(metadata, dict) else {}

    def accepts_response_schema(self) -> bool:
        from core.inference import accepts_response_schema

        return accepts_response_schema(self._inner)

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _reading_summary(debug: Any) -> dict[str, Any]:
    """What the reading made of the message and what the decision granted, for comparing runs."""
    if debug is None:
        return {}
    decision = getattr(debug, "turn_decision", None)
    granted = set(decision.grants) if decision is not None else set()
    frame = getattr(debug, "appraisal_frame", None)
    components = [
        {"id": c.id, "kind": c.kind, "description": c.description, "granted": c.id in granted,
         "value_effects": [list(effect) for effect in c.value_effects], "evidence_refs": list(c.evidence_refs)}
        for c in (frame.request_components if frame is not None else ())]
    selected = getattr(decision, "selected_intention", None)
    reading = dict(getattr(debug, "reading", {}) or {})
    return {
        "provenance": reading.get("provenance", ""),
        "attempts": [{key: item.get(key) for key in ("outcome", "finish_reason", "completion_tokens", "truncated",
                                                     "reason", "rejected")} for item in reading.get("attempts", [])],
        "components": components,
        "reply_length": getattr(frame, "reply_length", "") if frame is not None else "",
        "lasting": [list(item) for item in getattr(frame, "lasting", ())] if frame is not None else [],
        "topics": list(getattr(frame, "topics", ())) if frame is not None else [],
        "self_proposals": len(getattr(frame, "self_proposals", ())) if frame is not None else 0,
        "short_replies": bool(getattr(debug, "short_replies", False)),
        "selected_intention": {"kind": selected.kind, "id": selected.id} if selected is not None else None,
        "proposals": [p.id for p in decision.proposals] if decision is not None else [],
        "delivery_outcome": getattr(debug, "delivery_outcome", ""),
        "self_development": {key: value for key, value in (getattr(debug, "self_development", {}) or {}).items()
                             if key in ("status", "pending", "pending_turns")},
    }


async def _run(config_path: Path, messages: list[str], *, platform: str, account: str, chat_id: str,
               fresh: bool, backend_factory: Callable[[Any], Any] | None) -> dict[str, Any]:
    from pipeline.pending_thought import drain_pending_thoughts, schedule_session_thought
    from runtime.config import RuntimeConfig
    from runtime.llm.backend import create_llm_backend
    from runtime.people import session_key_for, person_for
    from runtime.sessions.manager import SessionManager
    from runtime.tools import create_tool_executor

    config = RuntimeConfig.from_yaml(str(config_path))
    work = config_path.parent.resolve()
    session_key = session_key_for(config, platform, account, chat_id)
    rel_key, _ = person_for(config, platform, account)
    if fresh:
        for path in (config.session_state_path(session_key), config.session_history_path(session_key),
                     config.user_state_path(rel_key)):
            resolved = Path(path).resolve()
            if work not in resolved.parents:
                raise ValueError("a session file lies outside the work folder")
            resolved.unlink(missing_ok=True)
    log = CallLog()
    make = backend_factory or create_llm_backend
    manager = SessionManager(config=config, backend_factory=lambda: RecordingBackend(make(config), log),
                             tool_executor_factory=lambda: create_tool_executor(config))
    turns: list[dict[str, Any]] = []
    try:
        for index, text in enumerate(messages, start=1):
            log.turn, log.stage = index, "before_reply"
            started = time.monotonic()
            reply, failure = "", ""
            try:
                reply = await manager.handle_message(platform, account, chat_id, text)
            except Exception as error:
                failure = str(getattr(error, "empty_kind", "") or type(error).__name__)
            wait = time.monotonic() - started
            log.stage = "after_reply"
            started = time.monotonic()
            await schedule_session_thought(manager, session_key)
            await drain_pending_thoughts(timeout=DRAIN_SECONDS)
            after = time.monotonic() - started
            session = manager.active_sessions.get(session_key)
            after_by_purpose = after_reply_times(log.of(index))
            turns.append({
                "turn": index, "message": text, "reply": reply, "failure": failure,
                "wait_seconds": round(wait, 2), "after_seconds": round(after, 2),
                "after_by_purpose": after_by_purpose,
                "fast_reply_waits_seconds": round(sum(after_by_purpose.get(purpose, 0.0)
                                                      for purpose in NEXT_TURN_WAITS_FOR), 2),
                **_reading_summary(getattr(session, "last_debug", None)),
                "calls": log.of(index),
            })
    finally:
        log.stage = "shutdown"
        await manager.shutdown()
    return {"messages": len(messages), "turns": turns, "summary": summarize(turns)}


def after_reply_times(calls: list[dict[str, Any]]) -> dict[str, float]:
    """Seconds of the model calls made after the reply, by purpose."""
    times: dict[str, float] = {}
    for call in calls:
        if call.get("stage") == "after_reply":
            times[call["phase"]] = round(times.get(call["phase"], 0.0) + call["seconds"], 2)
    return times


def summarize(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """The waits, and per purpose the calls made before and after the reply."""
    waits = [turn["wait_seconds"] for turn in turns]
    phases: dict[str, dict[str, Any]] = {}
    for turn in turns:
        for call in turn.get("calls", []):
            entry = phases.setdefault(f"{call['stage']}:{call['phase']}", {
                "calls": 0, "seconds": 0.0, "completion_tokens": 0, "prompt_tokens": 0, "cached_tokens": 0,
                "reasoning_tokens": 0})
            entry["calls"] += 1
            entry["seconds"] = round(entry["seconds"] + call["seconds"], 2)
            for key in ("completion_tokens", "prompt_tokens", "cached_tokens", "reasoning_tokens"):
                entry[key] += call.get(key) or 0
    return {"median_wait": round(statistics.median(waits), 2) if waits else None,
            "max_wait": max(waits) if waits else None, "waits": waits, "by_purpose": phases}


def run_bench(config_path: str | Path, messages: list[str] | None = None, *, platform: str = "web",
              account: str = "", chat_id: str = "default", fresh: bool = True,
              backend_factory: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """Send ``messages`` as one conversation through a session manager built from ``config_path``.

    ``config_path`` must be a configuration written by :func:`prepare_workspace`:
    the run writes only below the folder it is in. ``backend_factory`` stands in for
    the configured backend (tests); it is given the configuration.
    """
    config_path = Path(config_path).resolve()
    os.environ["OPENROOK_RUNTIME_CONFIG"] = str(config_path)   # the personality file is found through it
    if messages is None:
        messages = json.loads(DEFAULT_MESSAGES.read_text(encoding="utf-8"))
    return asyncio.run(_run(config_path, list(messages), platform=platform, account=account, chat_id=chat_id,
                            fresh=fresh, backend_factory=backend_factory))


def render(report: dict[str, Any]) -> str:
    """A plain table of the turns and their calls."""
    lines = ["| turn | wait s | after s | after by purpose s | a reply at once waits s | outcome | "
             "components (kind:granted) | reply_length | short |",
             "|---|---|---|---|---|---|---|---|---|"]
    for turn in report["turns"]:
        parts = " ".join(f"{c['kind']}:{'y' if c['granted'] else 'n'}" for c in turn.get("components", []))
        purposes = ", ".join(f"{name} {seconds}" for name, seconds in (turn.get("after_by_purpose") or {}).items())
        lines.append(f"| {turn['turn']} | {turn['wait_seconds']} | {turn['after_seconds']} | {purposes or '-'} | "
                     f"{turn.get('fast_reply_waits_seconds', '-')} | "
                     f"{turn.get('delivery_outcome') or turn.get('failure')} | {parts} | "
                     f"{turn.get('reply_length') or '-'} | {turn.get('short_replies')} |")
    lines += ["", "| turn | stage | purpose | prompt | cached | completion | reasoning | s | requests | input chars |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for turn in report["turns"]:
        for call in turn.get("calls", []):
            lines.append(f"| {turn['turn']} | {call['stage']} | {call['phase']} | {call.get('prompt_tokens')} | "
                         f"{call.get('cached_tokens')} | {call.get('completion_tokens')} | "
                         f"{call.get('reasoning_tokens')} | {call['seconds']} | "
                         f"{call.get('requests')} {call.get('request_seconds')} | "
                         f"{call['system_chars']}+{call['input_chars']} |")
    summary = report["summary"]
    lines += ["", f"median wait {summary['median_wait']} s, max wait {summary['max_wait']} s"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="source configuration (read only)")
    parser.add_argument("--data", required=True, help="source data folder (read only)")
    parser.add_argument("--soul", required=True, help="source personality file (read only)")
    parser.add_argument("--work", required=True, help="new or empty work folder for the copies")
    parser.add_argument("--messages", help="JSON list of messages (default: the six of the first trial)")
    parser.add_argument("--account", default="", help="platform:id to talk as (default: the configured owner)")
    parser.add_argument("--open", action="store_true", help="turn owner-only off in the copy")
    parser.add_argument("--out", help="where to write the JSON report (default: <work>/bench.json)")
    args = parser.parse_args(argv)
    config_path = prepare_workspace(args.config, args.data, args.soul, args.work,
                                    owner_only=False if args.open else None)
    platform, _, account = (args.account or "").partition(":")
    if not account:
        from runtime.config import RuntimeConfig

        owner = RuntimeConfig.from_yaml(str(config_path)).owner_key
        platform, _, account = owner.partition(":")
    messages = json.loads(Path(args.messages).read_text(encoding="utf-8")) if args.messages else None
    report = run_bench(config_path, messages, platform=platform or "web", account=account or "bench")
    out = Path(args.out) if args.out else Path(args.work) / "bench.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
