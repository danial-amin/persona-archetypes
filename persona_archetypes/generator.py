from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anthropic import Anthropic

from persona_archetypes.config import (
    Archetype,
    ArchetypeConfig,
    OutputFormat,
    PersonaParadigm,
    build_paradigm_system_prompt,
    load_archetype_config,
    load_paradigm_config,
    load_project_config,
    project_root,
    read_prompt,
    save_archetype_config,
)


@dataclass(frozen=True)
class AnthropicConfig:
    api_key: str
    model: str
    max_tokens: int


def load_env(root: Path | None = None) -> None:
    from dotenv import load_dotenv

    load_dotenv((root or project_root()) / ".env")


def load_anthropic_config(root: Path | None = None) -> AnthropicConfig:
    load_env(root)
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
    project = load_project_config(root)
    gen = project.generation
    model = os.getenv(gen.get("model_env", "ANTHROPIC_MODEL"), "claude-opus-4-7").strip()
    max_tokens = int(os.getenv(gen.get("max_tokens_env", "ANTHROPIC_MAX_TOKENS"), "4000"))
    return AnthropicConfig(api_key=api_key, model=model, max_tokens=max_tokens)


def _client(cfg: AnthropicConfig) -> Anthropic:
    return Anthropic(api_key=cfg.api_key)


def _extract_json_text(response: Any) -> str:
    for block in response.content:
        if block.type == "text":
            return block.text
    raise RuntimeError("Model did not return text output.")


def _archetype_user_message(
    *,
    appendix: dict[str, Any],
    archetype: Archetype,
    paradigm: PersonaParadigm,
    output_format: OutputFormat,
    num_personas: int,
) -> str:
    if paradigm == PersonaParadigm.PROTO:
        return (
            f"Generate exactly {num_personas} preliminary proto-persona(s) representing this archetype "
            f"for the product in the system prompt.\n\n"
            f"## Archetype\n```json\n{json.dumps(archetype.model_dump(), ensure_ascii=False, indent=2)}\n```\n"
        )

    parts = [
        f"Generate exactly {num_personas} persona(s) for the archetype below, grounded in the data appendix.",
        f"Output format for this run: {output_format.value}.",
        f"## Archetype\n```json\n{json.dumps(archetype.model_dump(), ensure_ascii=False, indent=2)}\n```",
        f"## Data appendix\n```json\n{json.dumps(appendix, ensure_ascii=False)}\n```",
    ]
    return "\n\n".join(parts)


def categorize_archetypes(
    *,
    cfg: AnthropicConfig,
    appendix: dict[str, Any],
    archetype_config: ArchetypeConfig,
    root: Path | None = None,
) -> list[Archetype]:
    root = root or project_root()
    project = load_project_config(root)
    cat = project.categorization
    min_a = int(cat.get("min_archetypes", 2))
    max_a = int(cat.get("max_archetypes", 8))

    system = read_prompt("system.txt", root)
    task = read_prompt("categorize.txt", root)
    task = task.replace("{min_archetypes}", str(min_a)).replace("{max_archetypes}", str(max_a))
    user_content = (
        f"## Taxonomy\n\n```json\n{json.dumps(archetype_config.taxonomy.model_dump(), ensure_ascii=False, indent=2)}\n```\n\n"
        f"## Data appendix\n\n```json\n{json.dumps(appendix, ensure_ascii=False)}\n```"
    )

    response = _client(cfg).messages.create(
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        system=system,
        messages=[{"role": "user", "content": f"{task}\n\n{user_content}"}],
    )
    parsed = json.loads(_extract_json_text(response))
    archetypes = [Archetype.model_validate(item) for item in parsed.get("archetypes", [])]
    if not archetypes:
        raise RuntimeError("Categorization returned no archetypes.")
    return archetypes


def generate_persona(
    *,
    cfg: AnthropicConfig,
    appendix: dict[str, Any],
    archetype: Archetype,
    paradigm: PersonaParadigm,
    output_format: OutputFormat,
    product: str,
    num_personas: int = 1,
    root: Path | None = None,
) -> dict[str, Any]:
    root = root or project_root()
    system = build_paradigm_system_prompt(
        paradigm,
        product=product,
        num_personas=num_personas,
        output_format=output_format,
        root=root,
    )
    user_content = _archetype_user_message(
        appendix=appendix,
        archetype=archetype,
        paradigm=paradigm,
        output_format=output_format,
        num_personas=num_personas,
    )

    response = _client(cfg).messages.create(
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_content}],
    )
    raw = _extract_json_text(response)

    if output_format == OutputFormat.STRUCTURED:
        parsed = json.loads(raw)
        parsed.setdefault("archetype_id", archetype.id)
        parsed.setdefault("paradigm", paradigm.value)
        parsed.setdefault("output_format", output_format.value)
        return parsed

    return {
        "archetype_id": archetype.id,
        "paradigm": paradigm.value,
        "output_format": output_format.value,
        "narrative": raw.strip(),
    }


def run_categorize_and_save(appendix: dict[str, Any], root: Path | None = None) -> ArchetypeConfig:
    import yaml

    root = root or project_root()
    cfg = load_anthropic_config(root)
    config = load_archetype_config(root)
    archetypes = categorize_archetypes(cfg=cfg, appendix=appendix, archetype_config=config, root=root)
    config.archetypes = archetypes
    save_archetype_config(config, root)
    export_path = root / "archetypes" / "latest.yaml"
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_path.write_text(
        yaml.safe_dump(config.model_dump(exclude_none=True), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return config
