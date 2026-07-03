from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


ID_CANDIDATES = (
    "transcript_id",
    "id",
    "ID",
    "uuid",
    "response_id",
    "respondent_id",
    "participant_id",
    "interview_id",
)


@dataclass(frozen=True)
class AppendixSource:
    source_file: str
    rows: list[dict[str, Any]]
    id_column: str | None


def _infer_id_column(columns: list[str]) -> str | None:
    colset = {c.strip(): c for c in columns}
    for cand in ID_CANDIDATES:
        if cand in colset:
            return colset[cand]
    lower = {c.lower(): c for c in columns}
    for cand in ID_CANDIDATES:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _stable_row_id(idx: int) -> str:
    return f"row_{idx:06d}"


def _normalize_cell(value: Any, max_len: int = 500) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, (dict, list)):
        return value
    text = " ".join(str(value).split())
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


def read_csv_as_appendix(path: Path, *, id_column: str | None = None) -> AppendixSource:
    df = pd.read_csv(path)
    id_col = id_column
    if id_col is None:
        id_col = _infer_id_column([str(c) for c in df.columns])
    else:
        lower = {str(c).lower(): str(c) for c in df.columns}
        id_col = lower.get(id_col.lower(), id_col)

    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        row_dict: dict[str, Any] = {}
        row_id = None
        if id_col is not None:
            raw = row.get(id_col)
            if raw is not None and not (isinstance(raw, float) and pd.isna(raw)):
                row_id = str(raw).strip()
        if not row_id:
            row_id = _stable_row_id(int(idx))
        row_dict["row_id"] = row_id
        for col in df.columns:
            if id_col is not None and str(col) == id_col:
                continue
            row_dict[str(col)] = _normalize_cell(row[col])
        rows.append(row_dict)

    return AppendixSource(source_file=path.name, rows=rows, id_column=id_col)


def read_text_as_appendix(path: Path) -> AppendixSource:
    text = path.read_text(encoding="utf-8").strip()
    return AppendixSource(
        source_file=path.name,
        rows=[{"row_id": "doc_001", "content": text}],
        id_column="row_id",
    )


def build_data_appendix(paths: list[Path]) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(str(path))
        suffix = path.suffix.lower()
        if suffix == ".csv":
            source = read_csv_as_appendix(path)
        elif suffix in {".txt", ".md"}:
            source = read_text_as_appendix(path)
        else:
            raise ValueError(f"Unsupported file type: {path.name} (use .csv, .txt, or .md)")
        sources.append(
            {
                "source_file": source.source_file,
                "id_column": source.id_column,
                "row_count": len(source.rows),
                "rows": source.rows,
            }
        )
    return {"sources": sources, "total_rows": sum(s["row_count"] for s in sources)}
