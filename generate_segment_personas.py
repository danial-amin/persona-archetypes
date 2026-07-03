#!/usr/bin/env python3
"""
Generate narrative personas for each archetype segment (Options A/B/C × REC/ADM).

Uses the engaging paradigm prompt (personas-paradigm) in narrative output mode,
grounded in survey rows assigned to each archetype from archetype_segmentation.py.

Run from project root:
    python generate_segment_personas.py
    python generate_segment_personas.py --paradigm engaging --model claude-sonnet-4-6
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from persona_archetypes.config import (
    OutputFormat,
    PersonaParadigm,
    Archetype,
    EvidenceRef,
    load_paradigm_config,
    project_root,
)
from persona_archetypes.generator import generate_persona, load_anthropic_config

SEGMENTED_DATA = project_root() / "output" / "archetype_segmented_data.csv"
OUTPUT_BASE = project_root() / "output" / "personas"

OPTIONS = ["A", "B", "C"]
SCENARIOS = {
    "REC": {
        "archetype_col_template": "archetype_{option}_REC",
        "product": (
            "AI recommendation systems in the low-risk REC scenario — systems that suggest "
            "content, products, or actions to end users where developers must balance accuracy "
            "and fairness in design choices."
        ),
        "design_col": "acc_fair_rec_group",
        "dissonance_col": "rec_dissonance_binary",
        "compensatory_col": "rec_compensatory_binary",
    },
    "ADM": {
        "archetype_col_template": "archetype_{option}_ADM",
        "product": (
            "AI automated decision-making systems in the high-risk ADM scenario — systems that "
            "make consequential decisions about people where developers must balance accuracy "
            "and fairness in design choices."
        ),
        "design_col": "acc_fair_adm_group",
        "dissonance_col": "adm_dissonance_binary",
        "compensatory_col": "adm_compensatory_binary",
    },
}

OPTION_MODERATORS = {
    "A": ("eth_org_level", "Ethical AI culture", "eth_org"),
    "B": ("tech_sol_level", "Techno-solutionism", "tech_sol"),
    "C": ("uncertainty_mindset_level", "Uncertainty mindset", "UM"),
}

APPENDIX_COLS = [
    "participant_id",
    "Gender",
    "Age",
    "EDU",
    "COM_AI",
    "FAT_TR",
    "S_MoralD",
    "eth_org",
    "tech_sol",
    "UM",
    "ALL_ACC",
    "acc_fair_rec_group",
    "acc_fair_adm_group",
    "rec_dissonance_binary",
    "adm_dissonance_binary",
    "rec_compensatory_binary",
    "adm_compensatory_binary",
    "rec_design_choice",
    "adm_design_choice",
    "Classical Machine Learning",
    "Generative AI",
    "Robotics",
    "Computer Vision",
]

MAX_SAMPLE_ROWS = 25


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_")


def _available_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in APPENDIX_COLS if c in df.columns]


def _segment_summary(segment: pd.DataFrame, scenario_key: str) -> dict[str, Any]:
    scenario = SCENARIOS[scenario_key]
    design_col = scenario["design_col"]
    diss_col = scenario["dissonance_col"]
    comp_col = scenario["compensatory_col"]

    summary: dict[str, Any] = {"n": int(len(segment))}
    for col in ["S_MoralD", "eth_org", "tech_sol", "UM", "ALL_ACC", "COM_AI", "FAT_TR"]:
        if col in segment.columns:
            summary[f"mean_{col}"] = round(float(segment[col].mean(skipna=True)), 3)

    if design_col in segment.columns:
        summary["prop_fairness_choice"] = round(float((segment[design_col] == 1).mean()), 3)
        summary["prop_accuracy_choice"] = round(float((segment[design_col] == 0).mean()), 3)
    if diss_col in segment.columns:
        summary["prop_dissonance"] = round(float(segment[diss_col].mean(skipna=True)), 3)
    if comp_col in segment.columns:
        summary["prop_compensatory_action"] = round(float(segment[comp_col].mean(skipna=True)), 3)

    if "Gender" in segment.columns:
        summary["gender_counts"] = segment["Gender"].value_counts(dropna=False).to_dict()
    if "Age" in segment.columns:
        summary["age_mean"] = round(float(segment["Age"].mean(skipna=True)), 1)

    return summary


def build_segment_appendix(
    segment: pd.DataFrame,
    *,
    option: str,
    scenario_key: str,
    archetype_label: str,
) -> dict[str, Any]:
    """Build a compact data appendix for one archetype segment."""
    mod_level_col, mod_label, mod_score_col = OPTION_MODERATORS[option]
    scenario = SCENARIOS[scenario_key]
    cols = _available_cols(segment)

    sample = segment[cols].head(MAX_SAMPLE_ROWS)
    rows = []
    for _, row in sample.iterrows():
        rows.append({k: (None if pd.isna(v) else v) for k, v in row.items()})

    return {
        "segment": {
            "option": option,
            "scenario": scenario_key,
            "archetype_label": archetype_label,
            "moderator_dimension": mod_label,
            "design_choice_variable": scenario["design_col"],
        },
        "summary_statistics": _segment_summary(segment, scenario_key),
        "participant_sample": rows,
        "sample_note": (
            f"Showing up to {MAX_SAMPLE_ROWS} of {len(segment)} participants in this archetype. "
            "Synthesize one representative persona grounded in these patterns."
        ),
    }


def archetype_from_segment(
    *,
    option: str,
    scenario_key: str,
    label: str,
    segment: pd.DataFrame,
) -> Archetype:
    mod_level_col, mod_label, mod_score_col = OPTION_MODERATORS[option]
    scenario = SCENARIOS[scenario_key]
    summary_stats = _segment_summary(segment, scenario_key)

    level_vals = segment[mod_level_col].dropna().unique().tolist() if mod_level_col in segment.columns else []
    design_vals = segment[scenario["design_col"]].dropna().unique().tolist()

    summary = (
        f"{label} (Option {option}, {scenario_key}): n={len(segment)}. "
        f"{mod_label} level(s): {level_vals}. "
        f"Design choices in segment: {design_vals}. "
        f"Dissonance rate: {summary_stats.get('prop_dissonance', 'n/a')}. "
        f"Compensatory action rate: {summary_stats.get('prop_compensatory_action', 'n/a')}."
    )

    evidence = [
        EvidenceRef(source_file="archetype_segmented_data.csv", row_id=str(pid))
        for pid in segment["participant_id"].dropna().astype(str).head(50)
    ]

    dimensions = {
        "option": option,
        "scenario": scenario_key,
        "moderator": mod_label,
    }
    if level_vals:
        dimensions["moderator_level"] = str(level_vals[0]) if len(level_vals) == 1 else str(level_vals)

    return Archetype(
        id=f"option_{option.lower()}_{scenario_key.lower()}_{_slug(label)}",
        label=label,
        dimensions=dimensions,
        summary=summary,
        evidence=evidence,
    )


def iter_segments(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Yield all option × scenario × archetype segments."""
    jobs: list[dict[str, Any]] = []
    for option in OPTIONS:
        for scenario_key, scenario in SCENARIOS.items():
            col = scenario["archetype_col_template"].format(option=option)
            if col not in df.columns:
                continue
            for label in sorted(df[col].dropna().unique()):
                mask = df[col] == label
                segment = df[mask].copy()
                if segment.empty:
                    continue
                jobs.append(
                    {
                        "option": option,
                        "scenario": scenario_key,
                        "archetype_label": label,
                        "column": col,
                        "segment": segment,
                    }
                )
    return jobs


def run_generation(
    *,
    paradigm: PersonaParadigm = PersonaParadigm.ENGAGING,
    output_format: OutputFormat = OutputFormat.NARRATIVE,
    segmented_path: Path = SEGMENTED_DATA,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    if not segmented_path.exists():
        raise FileNotFoundError(
            f"Missing {segmented_path}. Run: python archetype_segmentation.py"
        )

    df = pd.read_csv(segmented_path)
    jobs = iter_segments(df)
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_BASE / "generation_manifest.jsonl"
    results: list[dict[str, Any]] = []

    print(f"Paradigm: {paradigm.value} | Format: {output_format.value}")
    print(f"Segments to generate: {len(jobs)}")

    if dry_run:
        for job in jobs:
            label = job["archetype_label"]
            option = job["option"]
            scenario_key = job["scenario"]
            out_path = (
                OUTPUT_BASE / paradigm.value / output_format.value
                / f"option_{option}" / scenario_key / f"{_slug(label)}.txt"
            )
            results.append(
                {
                    "option": option,
                    "scenario": scenario_key,
                    "archetype_label": label,
                    "n": len(job["segment"]),
                    "out_path": str(out_path),
                    "dry_run": True,
                }
            )
            print(f"  Option {option} {scenario_key}: {label} (n={len(job['segment'])})")
        print(f"\nDry run complete. {len(results)} segments.")
        return results

    cfg = load_anthropic_config()
    print(f"Model: {cfg.model}")

    for i, job in enumerate(jobs, start=1):
        option = job["option"]
        scenario_key = job["scenario"]
        label = job["archetype_label"]
        segment = job["segment"]
        product = SCENARIOS[scenario_key]["product"]

        archetype = archetype_from_segment(
            option=option,
            scenario_key=scenario_key,
            label=label,
            segment=segment,
        )
        appendix = build_segment_appendix(
            segment,
            option=option,
            scenario_key=scenario_key,
            archetype_label=label,
        )

        out_dir = OUTPUT_BASE / paradigm.value / output_format.value / f"option_{option}" / scenario_key
        out_path = out_dir / f"{_slug(label)}.txt"
        meta_path = out_dir / f"{_slug(label)}.meta.json"

        print(f"[{i}/{len(jobs)}] Option {option} {scenario_key}: {label} (n={len(segment)})")

        result = generate_persona(
            cfg=cfg,
            appendix=appendix,
            archetype=archetype,
            paradigm=paradigm,
            output_format=output_format,
            product=product,
            num_personas=1,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        narrative = result.get("narrative", "")
        out_path.write_text(narrative + "\n", encoding="utf-8")

        meta = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": cfg.model,
            "paradigm": paradigm.value,
            "output_format": output_format.value,
            "option": option,
            "scenario": scenario_key,
            "archetype_label": label,
            "archetype_id": archetype.id,
            "n_segment": len(segment),
            "product": product,
            "summary_statistics": appendix["summary_statistics"],
            "out_path": str(out_path),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, ensure_ascii=False) + "\n")

        results.append(meta)
        print(f"  → {out_path}")

    print(f"\nDone. {len(results)} persona(s) written under {OUTPUT_BASE}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate narrative personas per archetype segment.")
    parser.add_argument(
        "--paradigm",
        default="engaging",
        choices=[p.value for p in PersonaParadigm],
        help="Persona paradigm prompt (default: engaging for narrative sketches).",
    )
    parser.add_argument(
        "--format",
        default="narrative",
        choices=[f.value for f in OutputFormat],
        dest="output_format",
    )
    parser.add_argument("--data", default=str(SEGMENTED_DATA), help="Path to segmented CSV.")
    parser.add_argument("--dry-run", action="store_true", help="List segments without calling the LLM.")
    args = parser.parse_args()

    run_generation(
        paradigm=PersonaParadigm(args.paradigm),
        output_format=OutputFormat(args.output_format),
        segmented_path=Path(args.data),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
