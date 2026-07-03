from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class PersonaParadigm(str, Enum):
    """Persona paradigms from personas-paradigm."""

    GOAL_DRIVEN = "goal-driven"
    ENGAGING = "engaging"
    ROLE_BASED = "role-based"
    EXTREME = "extreme"
    PROTO = "proto"


class OutputFormat(str, Enum):
    NARRATIVE = "narrative"
    STRUCTURED = "structured"


ALL_PARADIGMS = list(PersonaParadigm)

PARADIGM_PROMPT_FILES: dict[PersonaParadigm, str] = {
    PersonaParadigm.GOAL_DRIVEN: "goal-driven.txt",
    PersonaParadigm.ENGAGING: "engaging.txt",
    PersonaParadigm.ROLE_BASED: "role-based.txt",
    PersonaParadigm.EXTREME: "extreme.txt",
    PersonaParadigm.PROTO: "proto.txt",
}


class ParadigmConfig(BaseModel):
    default: PersonaParadigm = PersonaParadigm.ENGAGING
    enabled: list[PersonaParadigm] = Field(default_factory=lambda: [PersonaParadigm.ENGAGING])
    output_formats: list[OutputFormat] = Field(
        default_factory=lambda: [OutputFormat.NARRATIVE, OutputFormat.STRUCTURED]
    )
    product: str = "the product or service domain for this study"


class TaxonomyDimension(BaseModel):
    id: str
    label: str
    description: str = ""
    values: list[str] = Field(default_factory=list)


class Taxonomy(BaseModel):
    description: str = ""
    dimensions: list[TaxonomyDimension] = Field(default_factory=list)


class EvidenceRef(BaseModel):
    source_file: str
    row_id: str


class Archetype(BaseModel):
    id: str
    label: str
    dimensions: dict[str, str] = Field(default_factory=dict)
    summary: str = ""
    evidence: list[EvidenceRef] = Field(default_factory=list)


class ArchetypeConfig(BaseModel):
    taxonomy: Taxonomy
    archetypes: list[Archetype] = Field(default_factory=list)


class ProjectConfig(BaseModel):
    name: str = "persona-archetypes"
    description: str = ""
    data: dict[str, str] = Field(default_factory=dict)
    outputs_dir: str = "outputs"
    generation: dict[str, Any] = Field(default_factory=dict)
    categorization: dict[str, Any] = Field(default_factory=dict)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_project_config(root: Path | None = None) -> ProjectConfig:
    root = root or project_root()
    return ProjectConfig.model_validate(load_yaml(root / "config" / "project.yaml"))


def load_archetype_config(root: Path | None = None) -> ArchetypeConfig:
    root = root or project_root()
    return ArchetypeConfig.model_validate(load_yaml(root / "config" / "archetypes.yaml"))


def save_archetype_config(config: ArchetypeConfig, root: Path | None = None) -> Path:
    root = root or project_root()
    path = root / "config" / "archetypes.yaml"
    path.write_text(
        yaml.safe_dump(config.model_dump(exclude_none=True), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def load_paradigm_config(root: Path | None = None) -> ParadigmConfig:
    root = root or project_root()
    data = load_yaml(root / "config" / "paradigms.yaml")
    enabled = [PersonaParadigm(v) for v in data.get("enabled", ["engaging"])]
    default = PersonaParadigm(data.get("default", enabled[0].value if enabled else "engaging"))
    output_formats = [OutputFormat(v) for v in data.get("output_formats", ["narrative"])]
    return ParadigmConfig(
        default=default,
        enabled=enabled,
        output_formats=output_formats,
        product=data.get("product", ParadigmConfig.model_fields["product"].default),
    )


def paradigm_prompt(paradigm: PersonaParadigm, root: Path | None = None) -> str:
    root = root or project_root()
    filename = PARADIGM_PROMPT_FILES[paradigm]
    path = root / "prompts" / "paradigms" / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing paradigm prompt: {path}")
    return path.read_text(encoding="utf-8").strip()


def structured_output_suffix(num_personas: int, root: Path | None = None) -> str:
    root = root or project_root()
    text = (root / "prompts" / "structured-output-instructions.txt").read_text(encoding="utf-8")
    return text.replace("[NUM_PERSONAS]", str(num_personas)).strip()


def read_prompt(name: str, root: Path | None = None) -> str:
    root = root or project_root()
    return (root / "prompts" / name).read_text(encoding="utf-8").strip()


def inject_persona_count(text: str, n: int) -> str:
    replacements = [
        ("From that data, create an appropriate number of personas", f"From that data, create exactly {n} persona(s)"),
        ("Create an appropriate number of personas", f"Create exactly {n} persona(s)"),
        ("create an appropriate number of personas", f"create exactly {n} persona(s)"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def build_paradigm_system_prompt(
    paradigm: PersonaParadigm,
    *,
    product: str,
    num_personas: int,
    output_format: OutputFormat,
    root: Path | None = None,
) -> str:
    root = root or project_root()
    text = paradigm_prompt(paradigm, root).replace("[PRODUCT]", product)
    text = inject_persona_count(text, num_personas)
    if output_format == OutputFormat.STRUCTURED:
        text = text + "\n\n" + structured_output_suffix(num_personas, root)
    return text
