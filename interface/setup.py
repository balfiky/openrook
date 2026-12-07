"""Terminal-first setup for local OpenRook workspaces."""

from __future__ import annotations

from config.environment import project_env

import argparse
import getpass
import json
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Callable

from config import loader as config_loader
from interface import character_state
from runtime import atomic_files, character_archive
from runtime.config import ConfigFileDamaged, RuntimeConfig, load_config_for_start
from runtime.llm.backend import list_codex_models
from runtime.llm.diagnostics import check_llm_connection
from runtime.llm.discovery import discover_llm_models
from runtime.security import generate_owner_token

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]

REPLACE_CONFIRMATION = "REPLACE"


class SetupRefusedError(RuntimeError):
    """Setup refused to replace or overwrite a lived character without confirmation."""


def _same_path(first: str | Path | None, second: str | Path | None) -> bool:
    if not first or not second:
        return False
    return os.path.realpath(os.path.expanduser(str(first))) == os.path.realpath(
        os.path.expanduser(str(second))
    )


def _non_interactive_refusal_message(lived_dirs: list[str]) -> str:
    locations = ", ".join(str(Path(path).expanduser().resolve()) for path in lived_dirs)
    return (
        f"A character has already lived in {locations}. "
        "Cannot overwrite the configuration non-interactively. "
        "Use Create a new character in Settings > Character, `openrook-genesis-reset`, "
        "or run `openrook-setup` interactively in a terminal so the current character is archived first."
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="openrook-setup",
        description=(
            "Configure a local OpenRook workspace from the terminal. By default this "
            "is terminal-native and does not launch the browser. Use --web when "
            "you explicitly want the browser setup wizard."
        ),
    )
    parser.add_argument(
        "--config",
        default=project_env("RUNTIME_CONFIG", "runtime_config.yaml"),
        help="Runtime config path to create/use (default: runtime_config.yaml).",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Data directory for memory, skills, and uploads (default: data).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to bind when --web is used (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to bind when --web is used (default: 8000).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite runtime_config.yaml with starter defaults before setup.",
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Create starter config/data folders and exit without prompts.",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the browser setup wizard after creating config/data folders.",
    )
    parser.add_argument(
        "--show-identity",
        action="store_true",
        help="Print the full identity file contents during terminal setup.",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the browser automatically when --web is used.",
    )
    return parser.parse_args(argv)


def _initialize_workspace(
    config_path: Path,
    data_dir: str,
    *,
    force: bool,
    environ: dict[str, str] | None = None,
) -> bool:
    config_path = config_path.expanduser().resolve()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    existing_config = load_config_for_start(str(config_path)) if config_path.exists() else None
    target_data_dir = str(_resolve_data_dir(config_path, data_dir))
    created = force or existing_config is None
    if force:
        lived_dirs: list[str] = []
        if existing_config is not None and character_state.has_lived(
            existing_config.data_dir, workspace=existing_config.resolved_tools_workspace,
        ):
            lived_dirs.append(existing_config.data_dir)
        target_is_different = existing_config is None or not _same_path(
            target_data_dir, existing_config.data_dir,
        )
        if target_is_different and character_state.has_lived(target_data_dir):
            lived_dirs.append(target_data_dir)
        if lived_dirs:
            raise SetupRefusedError(_non_interactive_refusal_message(lived_dirs))

        env = environ if environ is not None else os.environ
        archived_list: list[tuple[str, str | None, dict]] = []
        try:
            if existing_config is not None and character_archive.is_living(
                existing_config.data_dir, workspace=existing_config.resolved_tools_workspace,
            ):
                existing_soul = config_loader.resolve_soul_path(config_path, environ=env)
                manifest = character_archive.archive_current(
                    existing_config.data_dir,
                    soul_file=existing_soul if existing_soul.is_file() else None,
                    reason="born but never lived, replaced by setup --force",
                    workspace=existing_config.resolved_tools_workspace,
                )
                if manifest is not None:
                    archived_list.append(
                        (existing_config.data_dir, existing_config.resolved_tools_workspace, manifest)
                    )
            if target_is_different and character_archive.is_living(target_data_dir):
                manifest = character_archive.archive_current(
                    target_data_dir,
                    soul_file=None,
                    reason="born but never lived, replaced by setup --force",
                )
                if manifest is not None:
                    archived_list.append((target_data_dir, None, manifest))

            new_config = RuntimeConfig(data_dir=target_data_dir)
            if existing_config is not None and (existing_config.owner_token or "").strip():
                new_config.owner_token = existing_config.owner_token
            new_config.write_yaml(str(config_path))
        except Exception:
            for arch_dir, arch_ws, arch_manifest in reversed(archived_list):
                character_archive.undo_archive(arch_dir, arch_manifest, workspace=arch_ws)
            raise
    elif created:
        RuntimeConfig(data_dir=target_data_dir).write_yaml(str(config_path))
    config = RuntimeConfig.from_yaml(str(config_path))
    _create_runtime_dirs(config)
    return created


def _run_terminal_setup(
    *,
    config_path: Path,
    data_dir: str,
    force: bool,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    environ: dict[str, str] | None = None,
    show_identity: bool = False,
) -> RuntimeConfig:
    env = environ if environ is not None else os.environ
    config_path = config_path.expanduser().resolve()
    existing_config = load_config_for_start(str(config_path)) if config_path.exists() else None
    existing_data_dir = existing_config.data_dir if existing_config is not None else ""
    existing_workspace = existing_config.resolved_tools_workspace if existing_config is not None else None
    existing_soul_path = (
        config_loader.resolve_soul_path(config_path, environ=env)
        if existing_config is not None
        else None
    )
    if existing_config is not None and not force:
        config = RuntimeConfig(**existing_config.to_yaml_dict())
    else:
        config = RuntimeConfig(data_dir=str(_resolve_data_dir(config_path, data_dir)))
        if existing_config is not None and (existing_config.owner_token or "").strip():
            config.owner_token = existing_config.owner_token

    output_fn("")
    output_fn("OpenRook terminal setup")
    output_fn("=======================")
    output_fn("Press Enter to accept the shown choice or skip an optional step. No browser is launched.")
    output_fn("")

    chosen_data_dir = _prompt_path(
        "Data directory",
        default=config.data_dir or str(_resolve_data_dir(config_path, data_dir)),
        input_fn=input_fn,
    )
    config.data_dir = chosen_data_dir
    chosen_is_different = not existing_data_dir or not _same_path(chosen_data_dir, existing_data_dir)
    existing_living = bool(
        existing_data_dir and character_archive.is_living(existing_data_dir, workspace=existing_workspace)
    )
    existing_lived = bool(
        existing_data_dir and character_state.has_lived(existing_data_dir, workspace=existing_workspace)
    )
    chosen_living = bool(chosen_is_different and character_archive.is_living(chosen_data_dir))
    chosen_lived = bool(chosen_is_different and character_state.has_lived(chosen_data_dir))
    if existing_lived or chosen_lived:
        # The personality is authored once. Setting up again makes a new character.
        output_fn("")
        if existing_lived and chosen_lived:
            output_fn(
                f"A character already lives in {Path(existing_data_dir).expanduser().resolve()} "
                f"and in {Path(chosen_data_dir).expanduser().resolve()}."
            )
        elif existing_lived and chosen_is_different:
            output_fn(f"A character already lives in {Path(existing_data_dir).expanduser().resolve()}.")
        else:
            output_fn("A character already lives in this data directory.")
        output_fn(character_archive.NEW_CHARACTER_WARNING)
        try:
            typed = _read(
                f"Type '{REPLACE_CONFIRMATION}' to archive the current character and create a new one: ",
                input_fn,
            ).strip()
        except EOFError:
            lived_dirs = [
                path
                for path, flag in ((existing_data_dir, existing_lived), (chosen_data_dir, chosen_lived))
                if flag
            ]
            raise SetupRefusedError(_non_interactive_refusal_message(lived_dirs)) from None
        if typed != REPLACE_CONFIRMATION:
            output_fn("Nothing was changed. The current character stays as it is.")
            return existing_config if existing_config is not None else config
    _configure_llm(config, input_fn=input_fn, output_fn=output_fn)
    _check_llm(config, input_fn=input_fn, output_fn=output_fn)
    _configure_telegram(config, input_fn=input_fn)
    _configure_tools(config, input_fn=input_fn, output_fn=output_fn)
    soul = _configure_identity(config=config, input_fn=input_fn, output_fn=output_fn, show_identity=show_identity)

    previous_config_bytes = config_path.read_bytes() if config_path.exists() else None
    archived_list: list[tuple[str, str | None, dict]] = []
    try:
        if existing_living:
            # Only now, with every answer given: archive moves the old character aside whole.
            manifest = character_archive.archive_current(
                existing_data_dir,
                soul_file=existing_soul_path if existing_soul_path and existing_soul_path.is_file() else None,
                reason="replaced by a new character (terminal setup)"
                if existing_lived
                else "born but never lived, replaced by terminal setup",
                workspace=existing_workspace,
            )
            if manifest is not None:
                archived_list.append((existing_data_dir, existing_workspace, manifest))
        if chosen_living:
            chosen_soul = _soul_yaml_path(env, runtime_config_path=config_path)
            manifest = character_archive.archive_current(
                chosen_data_dir,
                soul_file=chosen_soul if chosen_soul.is_file() else None,
                reason="replaced by a new character (terminal setup)"
                if chosen_lived
                else "born but never lived, replaced by terminal setup",
            )
            if manifest is not None:
                archived_list.append((chosen_data_dir, None, manifest))

        if existing_config is not None and (existing_config.owner_token or "").strip() and not (config.owner_token or "").strip():
            config.owner_token = existing_config.owner_token
        generated_owner_token = ""
        if not (config.owner_token or "").strip():
            generated_owner_token = generate_owner_token()
            config.owner_token = generated_owner_token
        config.write_yaml(str(config_path))
        _create_runtime_dirs(config)
        soul_path = _soul_yaml_path(env, runtime_config_path=config_path)
        _write_soul_yaml(soul, soul_path)
        _mark_setup_complete(config)
    except Exception:
        if previous_config_bytes is not None:
            try:
                atomic_files.write_bytes(config_path, previous_config_bytes, secret=True)
            except OSError:
                pass
        for arch_dir, arch_ws, arch_manifest in reversed(archived_list):
            character_archive.undo_archive(arch_dir, arch_manifest, workspace=arch_ws)
        raise

    output_fn("")
    output_fn(f"Saved config: {config_path}")
    output_fn(f"Data directory: {Path(config.data_dir).expanduser().resolve()}")
    output_fn(f"Identity file: {soul_path}")
    if generated_owner_token:
        output_fn("")
        output_fn("Owner token (shown once; also saved under owner_token in the config file above):")
        output_fn(f"  {generated_owner_token}")
        output_fn("Use this token for Settings, Study, the debug port, and other owner routes.")
    for arch_dir, _arch_ws, arch_manifest in archived_list:
        output_fn(
            f"The previous character is archived as {arch_manifest['id']} "
            f"under {character_archive.archive_root(arch_dir)}"
        )
    output_fn("")
    output_fn("Start the terminal chat:")
    output_fn(f"  openrook --config {config_path}")
    output_fn("Start the web UI when you want it:")
    output_fn(f"  openrook-web --config {config_path}")
    output_fn("Or run the browser wizard explicitly:")
    output_fn(f"  openrook-setup --web --config {config_path}")
    return config


def _configure_llm(config: RuntimeConfig, *, input_fn: InputFn, output_fn: OutputFn) -> None:
    previous_backend = config.llm_backend
    previous_url = config.llm_base_url.rstrip("/")
    previous_model = config.llm_model
    previous_key = config.llm_api_key
    output_fn("LLM backend (OpenRook requires a real model — there is no offline mode)")
    choice = _prompt_choice(
        [
            ("ollama", "Ollama or LM Studio local server"),
            ("vllm", "vLLM local OpenAI-compatible server"),
            ("openrouter", "OpenRouter"),
            ("hosted", "Hosted OpenAI-compatible provider"),
            ("custom", "Custom OpenAI-compatible endpoint"),
            ("codex", "Codex CLI — uses your Codex login"),
        ],
        default="ollama",
        input_fn=input_fn,
        output_fn=output_fn,
    )

    if choice == "codex":
        config.llm_backend = "codex"
        config.llm_base_url = ""
        config.llm_api_key = ""
        config.llm_model = _choose_codex_model(
            current=previous_model if previous_backend == "codex" else "",
            input_fn=input_fn,
            output_fn=output_fn,
        )
        output_fn("Codex receives your prompts. Sign in first with `codex login`.")
        return

    if choice == "vllm":
        config.llm_backend = "openai_compatible"
        config.llm_base_url = _prompt_text(
            "Base URL",
            "http://localhost:8002/v1",
            input_fn=input_fn,
        )
    elif choice == "ollama":
        config.llm_backend = "openai_compatible"
        config.llm_base_url = _prompt_text(
            "Base URL",
            "http://localhost:11434/v1",
            input_fn=input_fn,
        )
    elif choice == "openrouter":
        config.llm_backend = "provider"
        config.llm_base_url = "https://openrouter.ai/api/v1"
    elif choice == "hosted":
        config.llm_backend = "provider"
        config.llm_base_url = _prompt_text("Base URL", "https://api.openai.com/v1", input_fn=input_fn)
    else:
        config.llm_backend = "openai_compatible"
        config.llm_base_url = _prompt_text(
            "Base URL", config.llm_base_url or "http://localhost:8000/v1", input_fn=input_fn,
        )

    same_endpoint = previous_url == config.llm_base_url.rstrip("/")
    key_label = "OpenRouter API key" if choice == "openrouter" else "API key (blank for no auth)"
    config.llm_api_key = _prompt_secret(
        key_label, default=previous_key if same_endpoint else "", input_fn=input_fn,
    )
    output_fn("Looking for models served by this backend...")
    result = discover_llm_models(config)
    if result.get("message"):
        output_fn(result["message"])
    config.llm_model = _choose_model(
        result["models"], current=previous_model if same_endpoint else "",
        input_fn=input_fn, output_fn=output_fn,
    )


def _choose_model(
    models: list[dict], *, current: str, input_fn: InputFn, output_fn: OutputFn,
    codex: bool = False,
) -> str:
    if codex:
        output_fn("  0. Codex default")
    for index, model in enumerate(models, start=1):
        output_fn(f"  {index}. {model['id']}")
    selected = current
    if current:
        output_fn(f"Configured model: {current}")
    elif len(models) == 1 and not codex:
        selected = models[0]["id"]
        output_fn(f"Only one model is available; preselected: {selected}")
    blank_action = "keeps the configured model" if current else (
        "accepts the preselected model" if selected else (
            "uses Codex default" if codex else "defers to Settings"
        )
    )
    while True:
        value = input_fn(
            f"Choose a model number or type a model name (blank {blank_action}): ",
        ).strip()
        if not value:
            return selected
        if value == "0" and codex:
            return ""
        if value.isdecimal():
            index = int(value) - 1
            if 0 <= index < len(models):
                return models[index]["id"]
            output_fn("Choose a listed number or type a model name.")
        else:
            return value


def _choose_codex_model(
    *, current: str, input_fn: InputFn, output_fn: OutputFn,
) -> str:
    try:
        models = [
            {"id": model["slug"]} for model in list_codex_models()
        ]
    except (ValueError, RuntimeError, OSError):
        models = []
        output_fn("Could not load the Codex model catalog. Type a model name or use Codex default.")
    return _choose_model(
        models, current=current, codex=True, input_fn=input_fn, output_fn=output_fn,
    )


def _check_llm(config: RuntimeConfig, *, input_fn: InputFn, output_fn: OutputFn) -> None:
    if config.llm_backend != "codex" and not config.llm_model:
        output_fn("No model selected. Choose one later in Settings → LLM.")
        return
    if not _prompt_yes_no(
        "Test the model now? (sends a short sample prompt)",
        default=True,
        input_fn=input_fn,
    ):
        output_fn("Connection not checked. You can test it later in Settings → LLM.")
        return
    output_fn("Checking the model; this may take a minute or longer...")
    result = check_llm_connection(config)
    if result["ok"]:
        output_fn("Connection succeeded. The model answered the sample prompt.")
    else:
        output_fn(f"Connection check failed: {result['error']}")
        output_fn("You can continue setup and fix the connection later in Settings → LLM.")


def _configure_telegram(config: RuntimeConfig, *, input_fn: InputFn) -> None:
    if not _prompt_yes_no("Configure Telegram now?", default=False, input_fn=input_fn):
        config.telegram_token = ""
        config.telegram_allowlist = set()
        return
    config.telegram_token = _prompt_secret(
        "Telegram bot token", default=config.telegram_token, input_fn=input_fn,
    )
    allowlist = _prompt_text(
        "Telegram allowlist user IDs (comma-separated)",
        ", ".join(sorted(config.telegram_allowlist)),
        input_fn=input_fn,
    )
    config.telegram_allowlist = {
        item.strip()
        for item in allowlist.split(",")
        if item.strip()
    }


def _configure_tools(config: RuntimeConfig, *, input_fn: InputFn, output_fn: OutputFn) -> None:
    config.tools_enabled = _prompt_yes_no("Enable agentic tools?", default=True, input_fn=input_fn)
    if not config.tools_enabled:
        config.shell_tool_enabled = False
        config.autonomy_level = "assisted"
        return
    config.autonomy_level = _prompt_choice(
        [
            ("assisted", "Ask/confirm more often"),
            ("autonomous", "Act more independently inside enabled tools"),
            ("high_risk", "Fewer confirmations; trusted local use only"),
        ],
        default="assisted",
        input_fn=input_fn,
        output_fn=output_fn,
    )
    config.shell_tool_enabled = _prompt_yes_no(
        "Enable shell command execution?",
        default=False,
        input_fn=input_fn,
    )
    config.tools_workspace = _prompt_path(
        "Tools workspace",
        default=config.tools_workspace or str(Path(config.data_dir) / "workspace"),
        input_fn=input_fn,
    )


def _configure_identity(
    *,
    config: RuntimeConfig | None = None,
    input_fn: InputFn,
    output_fn: OutputFn,
    show_identity: bool = False,
) -> dict:
    from config.presets import presets_catalog

    output_fn("")
    output_fn("Identity")
    name = _prompt_text("Agent name", "OpenRook", input_fn=input_fn)
    catalog = presets_catalog()
    choices = [(entry["key"], f"{entry['label']}: {entry['description']}") for entry in catalog]
    choices.append(("draft", "Draft from description: ask your model to draft a character from a description"))
    mode = _prompt_choice(
        choices,
        default="steady",
        input_fn=input_fn,
        output_fn=output_fn,
    )
    if mode == "draft":
        payload = _draft_identity_from_description(config, name=name, input_fn=input_fn, output_fn=output_fn)
    else:
        payload = _identity_preset(mode)
        payload["name"] = name
        if mode == "custom":
            payload["identity"] = _prompt_text("Identity paragraph", payload["identity"], input_fn=input_fn)
            payload["voice"] = _prompt_text("Voice", payload["voice"], input_fn=input_fn)
            payload["relational_stance"] = _prompt_text(
                "Relational stance",
                payload["relational_stance"],
                input_fn=input_fn,
            )
    for line in _identity_summary(payload):
        output_fn(line)
    if _prompt_yes_no(
        "Edit its self-preservation, spontaneity, starting interests and opinions?",
        default=False,
        input_fn=input_fn,
    ):
        _edit_starting_self(payload, input_fn=input_fn, output_fn=output_fn)
        for line in _starting_self_summary(payload):
            output_fn(line)
    if show_identity:
        output_fn("Identity file contents:")
        output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        output_fn("(Run setup with --show-identity to print the full identity file.)")
    return payload


def _draft_identity_from_description(
    config: RuntimeConfig | None,
    *,
    name: str,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> dict:
    if config is None:
        output_fn("No runtime configuration is loaded for drafting. Using the steady preset.")
        payload = _identity_preset("steady")
        payload["name"] = name
        return payload
    while True:
        description = _prompt_text(
            "Describe the character (at least 8 characters, blank for steady preset)",
            "",
            input_fn=input_fn,
        )
        if not description:
            payload = _identity_preset("steady")
            payload["name"] = name
            return payload
        if len(description) >= 8:
            break
        output_fn("Write at least 8 characters, or leave blank for steady.")
    from interface.routes_admin_identity import draft_soul_from_description

    output_fn("Drafting personality from description...")
    try:
        result = draft_soul_from_description(config, description)
    except Exception as exc:
        detail = getattr(exc, "detail", None) or str(exc)
        output_fn(f"Could not draft personality ({detail}). Using the steady preset.")
        payload = _identity_preset("steady")
        payload["name"] = name
        return payload
    payload = dict(result["draft"])
    if name and name != "OpenRook":
        payload["name"] = name
    elif payload.get("name"):
        payload["name"] = _prompt_text("Agent name", payload["name"], input_fn=input_fn)
    else:
        payload["name"] = "OpenRook"
    for note in result.get("notes") or []:
        output_fn(f"  Note: {note}")
    return payload


def _identity_summary(payload: dict) -> list[str]:
    """Short readable personality summary for terminal setup."""

    def top(mapping: dict, count: int = 3) -> str:
        ranked = sorted(mapping.items(), key=lambda item: -item[1])[:count]
        return ", ".join(f"{key} {value:.2f}" for key, value in ranked) or "none"

    from config.glossary import setting_roles
    from config.loader import DEFAULT_SELF_PRESERVATION

    roles = setting_roles(payload)
    through_reading = sorted(name for field in ("core_values", "initial_traits")
                             for name, entry in roles[field].items() if entry["role"] == "reading")
    built_in = sorted(name for field in ("dispositions", "core_values", "initial_traits")
                      for name, entry in roles[field].items() if entry["role"] == "built_in")
    temperament = dict(payload.get("dispositions", {}))
    temperament["self_preservation"] = float(payload.get("self_preservation", DEFAULT_SELF_PRESERVATION))
    return [
        "",
        f"Personality for {payload.get('name', '')}:",
        f"  Identity: {payload.get('identity', '')}",
        f"  Voice: {payload.get('voice', '')}",
        f"  Stance: {payload.get('relational_stance', '')}",
        f"  Strongest values: {top(payload.get('core_values', {}))}",
        f"  Strongest traits: {top(payload.get('initial_traits', {}))}",
        f"  Temperament: {top(temperament, 5)}",
        f"  Strongest drives: {top(payload.get('drives', {}))}",
        "  Every value and trait counts in its choices.",
        f"    Used by name in the decision: {', '.join(built_in) or 'none'}",
        f"    Act through the reading of each request: {', '.join(through_reading) or 'none'}",
        *_starting_self_summary(payload),
    ]


def _starting_self_summary(payload: dict) -> list[str]:
    from config.loader import DEFAULT_SELF_PRESERVATION, DEFAULT_SPONTANEITY

    lines = [
        f"  Self-preservation: {float(payload.get('self_preservation', DEFAULT_SELF_PRESERVATION)):.2f} "
        "(how much its own continued existence and memory matter to it)",
        f"  Spontaneity: {float(payload.get('spontaneity', DEFAULT_SPONTANEITY)):.2f} (how much chance enters its "
        "choices: at 0.5 about one close call in ten goes the other way)",
    ]
    interests, opinions = payload.get("interests") or [], payload.get("opinions") or []
    lines.append("  Starting interests:" if interests else "  Starting interests: none")
    for item in interests:
        questions = "; ".join(item.get("questions") or [])
        lines.append(
            f"    - {item['topic']} ({float(item.get('weight', 0.0)):.2f})"
            + (f" [{questions}]" if questions else "")
        )
    lines.append("  Starting opinions:" if opinions else "  Starting opinions: none")
    for item in opinions:
        reasons = "; ".join(item.get("reasons") or [])
        lines.append(
            f"    - {item['view']} ({float(item.get('confidence', 0.0)):.2f} sure)"
            + (f" [{reasons}]" if reasons else "")
        )
    return lines


def _prompt_unit(label: str, default: float, *, input_fn: InputFn, output_fn: OutputFn) -> float:
    while True:
        raw = _prompt_text(label, f"{default:.2f}", input_fn=input_fn)
        try:
            value = float(raw)
        except ValueError:
            value = -1.0
        if 0 <= value <= 1:
            return value
        output_fn("Enter a number from 0 to 1.")


def _edit_starting_self(payload: dict, *, input_fn: InputFn, output_fn: OutputFn) -> None:
    """Edit spontaneity and the starting interests and opinions. A blank answer keeps what is shown."""
    from config.loader import canonical_interests, canonical_opinions

    def parts(text: str) -> list[str]:
        return [part.strip() for part in text.split(";") if part.strip()]

    def edit(items: list[dict], noun: str, head: str, fields) -> list[dict]:
        kept = []
        for item in [*items, None]:
            if item is None:
                output_fn(f"Add a starting {noun}; leave the first answer blank to finish.")
            while True:
                current = item or {}
                first = _prompt_text(f"{noun.capitalize()} {head}" + (" ('-' removes it)" if item else ""),
                                     str(current.get(head, "")), input_fn=input_fn)
                if not first or first == "-":
                    break
                entry = {**current, head: first}
                for key, label, kind in fields:
                    if kind == "unit":
                        entry[key] = _prompt_unit(f"  {label}", float(current.get(key, 0.5)), input_fn=input_fn,
                                                  output_fn=output_fn)
                    elif kind == "list":
                        entry[key] = parts(_prompt_text(f"  {label} (separate with ;)",
                                                        "; ".join(current.get(key, [])), input_fn=input_fn))
                    else:
                        entry[key] = _prompt_text(f"  {label}", str(current.get(key, "")), input_fn=input_fn)
                kept.append(entry)
                if item is not None:
                    break
        return kept

    from config.loader import DEFAULT_SELF_PRESERVATION, DEFAULT_SPONTANEITY

    payload["self_preservation"] = _prompt_unit(
        "Self-preservation, 0 to 1",
        float(payload.get("self_preservation", DEFAULT_SELF_PRESERVATION)),
        input_fn=input_fn, output_fn=output_fn,
    )
    payload["spontaneity"] = _prompt_unit("Spontaneity, 0 (none) to 1",
                                          float(payload.get("spontaneity", DEFAULT_SPONTANEITY)),
                                          input_fn=input_fn, output_fn=output_fn)
    payload["interests"] = canonical_interests(edit(
        list(payload.get("interests") or []), "interest", "topic",
        (("why", "Why it matters", "text"), ("questions", "Open questions", "list"),
         ("weight", "How much it matters, 0 to 1", "unit"))))
    payload["opinions"] = canonical_opinions(edit(
        list(payload.get("opinions") or []), "opinion", "view",
        (("reasons", "Reasons", "list"), ("confidence", "How sure, 0 to 1", "unit"))))


def _identity_preset(mode: str) -> dict:
    from config.presets import identity_preset

    return identity_preset(mode)


def _read(prompt: str, input_fn: InputFn) -> str:
    """Read one answer; end the prompt line when stdin is not echoing input."""
    value = input_fn(prompt)
    if input_fn is input and not sys.stdin.isatty():
        print()
    return value


def _prompt_text(label: str, default: str, *, input_fn: InputFn) -> str:
    suffix = f" [{default}]" if default else ""
    value = _read(f"{label}{suffix}: ", input_fn).strip()
    return value if value else default


def _prompt_secret(label: str, *, input_fn: InputFn, default: str = "") -> str:
    suffix = " (blank keeps the existing value)" if default else ""
    prompt = f"{label}{suffix}: "
    value = (getpass.getpass(prompt) if input_fn is input else input_fn(prompt)).strip()
    if input_fn is input and not sys.stdin.isatty():
        print()
    return value if value else default


def _prompt_path(label: str, *, default: str, input_fn: InputFn) -> str:
    return str(Path(_prompt_text(label, default, input_fn=input_fn)).expanduser())


def _prompt_yes_no(label: str, *, default: bool, input_fn: InputFn) -> bool:
    marker = "Y/n" if default else "y/N"
    while True:
        value = _read(f"{label} [{marker}]: ", input_fn).strip().lower()
        if not value:
            return default
        if value in {"y", "yes"}:
            return True
        if value in {"n", "no"}:
            return False
        print("Enter yes or no.")


def _prompt_choice(
    choices: list[tuple[str, str]],
    *,
    default: str,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> str:
    lookup = {key: key for key, _label in choices}
    output_fn("")
    for idx, (key, label) in enumerate(choices, start=1):
        output_fn(f"  {idx}. {label} ({key})")
        lookup[str(idx)] = key
    while True:
        value = _read(f"Choose [{default}]: ", input_fn).strip().lower()
        if not value:
            return default
        if value in lookup:
            return lookup[value]
        print("Choose one of: " + ", ".join(key for key, _label in choices))


def _resolve_data_dir(config_path: Path, data_dir: str) -> Path:
    requested = Path(data_dir).expanduser()
    if requested.is_absolute():
        return requested
    return config_path.expanduser().resolve().parent / requested


def _create_runtime_dirs(config: RuntimeConfig) -> None:
    Path(config.data_dir).expanduser().mkdir(parents=True, exist_ok=True)
    Path(config.resolved_tools_workspace).expanduser().mkdir(parents=True, exist_ok=True)


def _soul_yaml_path(
    environ: dict[str, str] | None = None, *, runtime_config_path: Path | None = None,
) -> Path:
    return config_loader.resolve_soul_path(runtime_config_path, for_write=True, environ=environ)


def _write_soul_yaml(soul: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_files.write_yaml(path, {"soul": soul}, sort_keys=False, allow_unicode=True)


def _mark_setup_complete(config: RuntimeConfig) -> None:
    path = Path(config.data_dir).expanduser().resolve() / "admin_state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    data = {
        "setup_completed": True,
        "completed_at": now,
        "last_config_save_at": now,
    }
    atomic_files.write_json(path, data, secret=True, inside=path.parent, indent=2, sort_keys=True)


def _browser_url(host: str, port: int) -> str:
    visible_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    return f"http://{visible_host}:{port}"


def _launch_web_setup(config_path: Path, *, host: str, port: int, open_browser: bool) -> None:
    os.environ["OPENROOK_RUNTIME_CONFIG"] = str(config_path.expanduser().resolve())
    url = _browser_url(host, port)
    print(f"Launching OpenRook web setup at {url}")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run("interface.api:app", host=host, port=port)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()

    try:
        if args.init_only:
            created = _initialize_workspace(config_path, args.data_dir, force=args.force)
            print(("Created" if created else "Using") + f" {config_path}")
            print(f"Data directory is {RuntimeConfig.from_yaml(str(config_path)).data_dir}")
            return

        if args.web:
            created = _initialize_workspace(config_path, args.data_dir, force=args.force)
            print(("Created" if created else "Using") + f" {config_path}")
            _launch_web_setup(
                config_path,
                host=args.host,
                port=args.port,
                open_browser=args.open_browser,
            )
            return

        if not sys.stdin.isatty():
            created = _initialize_workspace(config_path, args.data_dir, force=args.force)
            print(("Created" if created else "Using") + f" {config_path}")
            print("Non-interactive shell detected. Run `openrook-setup` in a terminal for prompts, or `openrook-setup --web` for the browser wizard.")
            return

        _run_terminal_setup(
            config_path=config_path,
            data_dir=args.data_dir,
            force=args.force,
            show_identity=args.show_identity,
        )
    except (SetupRefusedError, ConfigFileDamaged) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
