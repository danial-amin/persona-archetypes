from __future__ import annotations

import argparse
import json
from pathlib import Path

from persona_archetypes.config import (
    ALL_PARADIGMS,
    OutputFormat,
    PersonaParadigm,
    load_archetype_config,
    load_paradigm_config,
    load_project_config,
    project_root,
)
from persona_archetypes.data_appendix import build_data_appendix
from persona_archetypes.generator import generate_persona, load_anthropic_config, run_categorize_and_save


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _load_appendix(root: Path) -> dict:
    project = load_project_config(root)
    appendix_path = _resolve(root, project.data.get("appendix_file", "data/processed/data_appendix.json"))
    if not appendix_path.exists():
        raise FileNotFoundError(
            f"No data appendix at {appendix_path}. Run: python -m persona_archetypes prepare --data data/raw/*"
        )
    return json.loads(appendix_path.read_text(encoding="utf-8"))


def _write_output(path: Path, payload: dict | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload + ("\n" if not payload.endswith("\n") else ""), encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def cmd_status(_: argparse.Namespace) -> int:
    root = project_root()
    archetypes = load_archetype_config(root)
    paradigms = load_paradigm_config(root)
    print("Taxonomy dimensions:")
    for dim in archetypes.taxonomy.dimensions:
        print(f"  - {dim.id}: {dim.label}")
    if not archetypes.taxonomy.dimensions:
        print("  (none — edit config/archetypes.yaml)")
    print(f"\nArchetypes defined: {len(archetypes.archetypes)}")
    for arch in archetypes.archetypes:
        print(f"  - {arch.id}: {arch.label}")
    print(f"\nEnabled paradigms (from personas-paradigm): {', '.join(p.value for p in paradigms.enabled)}")
    print(f"Output formats: {', '.join(f.value for f in paradigms.output_formats)}")
    print(f"Default paradigm: {paradigms.default.value}")
    print(f"Product context: {paradigms.product}")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    root = project_root()
    project = load_project_config(root)
    paths = [Path(p) for p in args.data]
    appendix = build_data_appendix(paths)
    out = _resolve(root, project.data.get("appendix_file", "data/processed/data_appendix.json"))
    _write_output(out, appendix)
    print(f"Prepared {appendix['total_rows']} rows from {len(paths)} file(s)")
    return 0


def cmd_categorize(args: argparse.Namespace) -> int:
    root = project_root()
    if args.data:
        cmd_prepare(argparse.Namespace(data=args.data))
    appendix = _load_appendix(root)
    config = run_categorize_and_save(appendix, root)
    print(f"Categorized {len(config.archetypes)} archetype(s) → config/archetypes.yaml")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    root = project_root()
    project = load_project_config(root)
    cfg = load_anthropic_config(root)
    appendix = _load_appendix(root)
    archetype_config = load_archetype_config(root)
    paradigm_config = load_paradigm_config(root)
    outputs_dir = _resolve(root, project.outputs_dir)
    num_personas = int(project.generation.get("personas_per_archetype", 1))

    if not archetype_config.archetypes:
        raise SystemExit("No archetypes defined. Run categorize or edit config/archetypes.yaml.")

    archetypes = archetype_config.archetypes
    if args.archetype:
        archetypes = [a for a in archetypes if a.id == args.archetype]
        if not archetypes:
            raise SystemExit(f"Unknown archetype: {args.archetype}")

    if args.all:
        paradigms = paradigm_config.enabled
        formats = paradigm_config.output_formats
    else:
        paradigms = [PersonaParadigm(args.paradigm)] if args.paradigm else [paradigm_config.default]
        formats = [OutputFormat(args.format)] if args.format else paradigm_config.output_formats

    for archetype in archetypes:
        for paradigm in paradigms:
            for output_format in formats:
                result = generate_persona(
                    cfg=cfg,
                    appendix=appendix,
                    archetype=archetype,
                    paradigm=paradigm,
                    output_format=output_format,
                    product=paradigm_config.product,
                    num_personas=num_personas,
                    root=root,
                )
                ext = "json" if output_format == OutputFormat.STRUCTURED else "txt"
                out = outputs_dir / paradigm.value / output_format.value / f"{archetype.id}.{ext}"
                if output_format == OutputFormat.STRUCTURED:
                    _write_output(out, result)
                else:
                    _write_output(out, result["narrative"])
    return 0


def cmd_paradigms(_: argparse.Namespace) -> int:
    for paradigm in ALL_PARADIGMS:
        print(paradigm.value)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Data → archetypes → personas (personas-paradigm methodologies)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="Show taxonomy, archetypes, paradigms, and formats.")
    status.set_defaults(func=cmd_status)

    prepare = sub.add_parser("prepare", help="Build data appendix from raw files.")
    prepare.add_argument("--data", nargs="+", required=True)
    prepare.set_defaults(func=cmd_prepare)

    categorize = sub.add_parser("categorize", help="Discover archetypes from data.")
    categorize.add_argument("--data", nargs="*")
    categorize.set_defaults(func=cmd_categorize)

    generate = sub.add_parser("generate", help="Generate persona(s) per archetype × paradigm × format.")
    generate.add_argument("--archetype")
    generate.add_argument("--paradigm", choices=[p.value for p in ALL_PARADIGMS])
    generate.add_argument("--format", choices=[f.value for f in OutputFormat], dest="format")
    generate.add_argument("--all", action="store_true")
    generate.set_defaults(func=cmd_generate)

    paradigms = sub.add_parser("paradigms", help="List persona paradigms.")
    paradigms.set_defaults(func=cmd_paradigms)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
