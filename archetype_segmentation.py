#!/usr/bin/env python3
"""
Archetype-based segmentation of AI developer survey data.

Segments participants into archetypes (Options A/B/C × REC/ADM scenarios) using
design-choice variables and moderator composites, then exports summary tables,
statistical tests, logistic models, and figures.

Run from project root:
    python archetype_segmentation.py
    python archetype_segmentation.py --split-method tertile
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.formula.api import logit

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "Data April 28.2026.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"

SPLIT_METHOD = "median"  # or "tertile"

ATTENTION_COLS = ["ATTCHK1_1", "ATTCHK1_4", "ATTCHK1_5", "ATTCHK1_6", "ATTCHK1_7", "ATTCHK1_8"]
OTHER_ATTENTION_COLS = [c for c in ATTENTION_COLS if c != "ATTCHK1_7"]

REQUIRED_COLUMNS = [
    "ID_1",
    *ATTENTION_COLS,
    "acc_fair_rec_group",
    "acc_fair_adm_group",
    "eth_org",
    "tech_sol",
    "UM",
    "dis_rec_acc",
    "dis_rec_fair",
    "CompensatoryREC",
    "di_adm_acc",
    "di_adm_fair",
    "CompensatoryADM",
    "S_MoralD",
    "ALL_ACC",
]

OPTIONAL_CONTROL_COLUMNS = ["Gender", "Age", "EDU", "COM_AI", "FAT_TR"]

CONTINUOUS_OUTCOMES = ["S_MoralD", "eth_org", "tech_sol", "UM", "ALL_ACC"]

OPTIONS = {
    "A": {
        "moderator_col": "eth_org",
        "level_col": "eth_org_level",
        "high_label": "High",
        "low_label": "Low",
        "rec_archetype_col": "archetype_A_REC",
        "adm_archetype_col": "archetype_A_ADM",
        "reference": "Aligned Technical Optimizer",
        "labels": {
            (0, "High"): "Solo Technical Optimizer",
            (1, "High"): "Aligned Ethicist",
            (0, "Low"): "Aligned Technical Optimizer",
            (1, "Low"): "Solo Ethicist",
        },
    },
    "B": {
        "moderator_col": "tech_sol",
        "level_col": "tech_sol_level",
        "high_label": "High",
        "low_label": "Low",
        "rec_archetype_col": "archetype_B_REC",
        "adm_archetype_col": "archetype_B_ADM",
        "reference": "Tech-Skeptical Optimizer",
        "labels": {
            (0, "High"): "Tech-Confident Optimizer",
            (1, "High"): "Tech-Confident Ethicist",
            (0, "Low"): "Tech-Skeptical Optimizer",
            (1, "Low"): "Tech-Skeptical Ethicist",
        },
    },
    "C": {
        "moderator_col": "UM",
        "level_col": "uncertainty_mindset_level",
        "high_label": "Enabling",
        "low_label": "Disabling",
        "rec_archetype_col": "archetype_C_REC",
        "adm_archetype_col": "archetype_C_ADM",
        "reference": "Rigid Technical Optimizer",
        "labels": {
            (0, "Enabling"): "Curious Technical Optimizer",
            (1, "Enabling"): "Curious Ethicist",
            (0, "Disabling"): "Rigid Technical Optimizer",
            (1, "Disabling"): "Rigid Ethicist",
        },
    },
}

SCENARIOS = {
    "REC": {
        "design_col": "acc_fair_rec_group",
        "design_label_col": "rec_design_choice",
        "archetype_suffix": "_REC",
        "dissonance_col": "rec_dissonance_binary",
        "compensatory_col": "rec_compensatory_binary",
        "choice_label_col": "rec_choice_label",
    },
    "ADM": {
        "design_col": "acc_fair_adm_group",
        "design_label_col": "adm_design_choice",
        "archetype_suffix": "_ADM",
        "dissonance_col": "adm_dissonance_binary",
        "compensatory_col": "adm_compensatory_binary",
        "choice_label_col": "adm_choice_label",
    },
}


# ---------------------------------------------------------------------------
# Data loading and cleaning
# ---------------------------------------------------------------------------


def validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    """Raise a clear error if required columns are missing."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load survey CSV preserving original column names."""
    df = pd.read_csv(path)
    validate_columns(df, REQUIRED_COLUMNS)
    df = df.copy()
    df["participant_id"] = df["ID_1"]
    return df


def _is_empty_or_zero(value: Any) -> bool:
    if pd.isna(value):
        return True
    if value == 0 or value == "0":
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def apply_attention_filter(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (full_data, clean_data_attention_passed).

    Strict rule: ATTCHK1_7 == 1 and all other ATTCHK1_* columns are empty/0.
    """
    full_data = df.copy()
    passed = df["ATTCHK1_7"] == 1
    others_clear = pd.Series(True, index=df.index)
    for col in OTHER_ATTENTION_COLS:
        others_clear &= df[col].apply(_is_empty_or_zero)
    clean = df[passed & others_clear].copy()
    return full_data, clean


def make_high_low_group(
    series: pd.Series,
    *,
    split_method: str = "median",
    high_label: str = "High",
    low_label: str = "Low",
) -> pd.Series:
    """
    Create high/low (or enabling/disabling) groups.

    median: >= median -> high_label, < median -> low_label
    tertile: top tertile -> high_label, bottom tertile -> low_label, middle -> NaN
    """
    valid = series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype=object)

    if split_method == "median":
        cutoff = valid.median()
        return series.apply(
            lambda x: np.nan
            if pd.isna(x)
            else (high_label if x >= cutoff else low_label)
        )

    if split_method == "tertile":
        q33, q67 = valid.quantile([1 / 3, 2 / 3])

        def _assign(x: Any) -> Any:
            if pd.isna(x):
                return np.nan
            if x <= q33:
                return low_label
            if x >= q67:
                return high_label
            return np.nan

        return series.apply(_assign)

    raise ValueError(f"Unknown split_method: {split_method}")


def create_design_choice_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map acc_fair_*_group codes to Accuracy/Fairness labels."""
    out = df.copy()
    out["rec_design_choice"] = out["acc_fair_rec_group"].map({0: "Accuracy", 1: "Fairness"})
    out["adm_design_choice"] = out["acc_fair_adm_group"].map({0: "Accuracy", 1: "Fairness"})
    out["rec_choice_label"] = out["acc_fair_rec_group"]
    out["adm_choice_label"] = out["acc_fair_adm_group"]
    return out


def create_unified_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Create scenario-specific dissonance and compensatory outcome variables."""
    out = df.copy()

    out["rec_dissonance_binary"] = np.where(
        out["acc_fair_rec_group"] == 0,
        out["dis_rec_acc"],
        np.where(out["acc_fair_rec_group"] == 1, out["dis_rec_fair"], np.nan),
    )
    out["adm_dissonance_binary"] = np.where(
        out["acc_fair_adm_group"] == 0,
        out["di_adm_acc"],
        np.where(out["acc_fair_adm_group"] == 1, out["di_adm_fair"], np.nan),
    )
    out["rec_compensatory_binary"] = out["CompensatoryREC"]
    out["adm_compensatory_binary"] = out["CompensatoryADM"]
    return out


def _assign_archetype_row(
    design_choice: Any,
    moderator_level: Any,
    label_map: dict[tuple[int, str], str],
) -> Any:
    if pd.isna(design_choice) or pd.isna(moderator_level):
        return np.nan
    try:
        key = (int(design_choice), str(moderator_level))
    except (ValueError, TypeError):
        return np.nan
    return label_map.get(key, np.nan)


def assign_archetypes(df: pd.DataFrame, *, split_method: str = "median") -> pd.DataFrame:
    """Assign Option A/B/C archetypes for REC and ADM scenarios."""
    out = df.copy()

    out["eth_org_level"] = make_high_low_group(
        out["eth_org"], split_method=split_method, high_label="High", low_label="Low"
    )
    out["tech_sol_level"] = make_high_low_group(
        out["tech_sol"], split_method=split_method, high_label="High", low_label="Low"
    )
    out["uncertainty_mindset_level"] = make_high_low_group(
        out["UM"],
        split_method=split_method,
        high_label="Enabling",
        low_label="Disabling",
    )

    for opt_key, opt in OPTIONS.items():
        for scenario_key, scenario in SCENARIOS.items():
            col_name = f"archetype_{opt_key}_{scenario_key}"
            out[col_name] = [
                _assign_archetype_row(dc, ml, opt["labels"])
                for dc, ml in zip(out[scenario["design_col"]], out[opt["level_col"]])
            ]

    return out


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def summarize_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Frequency counts and percentages by option and scenario."""
    rows: list[dict[str, Any]] = []
    for opt_key in OPTIONS:
        for scenario_key, scenario in SCENARIOS.items():
            col = f"archetype_{opt_key}_{scenario_key}"
            subset = df[col].dropna()
            total = len(subset)
            for archetype, count in subset.value_counts().items():
                rows.append(
                    {
                        "option": opt_key,
                        "scenario": scenario_key,
                        "archetype": archetype,
                        "n": int(count),
                        "percent": round(100 * count / total, 2) if total else np.nan,
                        "denominator_n": total,
                    }
                )
    return pd.DataFrame(rows)


def _safe_mean(series: pd.Series) -> float:
    val = series.mean(skipna=True)
    return float(val) if pd.notna(val) else np.nan


def _safe_prop(series: pd.Series) -> float:
    subset = series.dropna()
    if subset.empty:
        return np.nan
    return float(subset.mean())


def summarize_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Outcome summaries by archetype, option, and scenario."""
    rows: list[dict[str, Any]] = []
    for opt_key in OPTIONS:
        for scenario_key, scenario in SCENARIOS.items():
            arch_col = f"archetype_{opt_key}_{scenario_key}"
            diss_col = scenario["dissonance_col"]
            comp_col = scenario["compensatory_col"]
            choice_col = scenario["design_col"]

            work = df[[arch_col, diss_col, comp_col, choice_col, *CONTINUOUS_OUTCOMES]].copy()
            for archetype, group in work.groupby(arch_col, dropna=True):
                rows.append(
                    {
                        "option": opt_key,
                        "scenario": scenario_key,
                        "archetype": archetype,
                        "n": int(group[arch_col].notna().sum()),
                        "mean_S_MoralD": _safe_mean(group["S_MoralD"]),
                        "mean_eth_org": _safe_mean(group["eth_org"]),
                        "mean_tech_sol": _safe_mean(group["tech_sol"]),
                        "mean_UM": _safe_mean(group["UM"]),
                        "mean_ALL_ACC": _safe_mean(group["ALL_ACC"]),
                        "prop_dissonance": _safe_prop(group[diss_col]),
                        "prop_compensatory": _safe_prop(group[comp_col]),
                        "prop_fairness_choice": _safe_prop(group[choice_col] == 1),
                        "prop_accuracy_choice": _safe_prop(group[choice_col] == 0),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------


def _cramers_v(table: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    r, k = table.shape
    if n == 0 or min(r, k) < 2:
        return np.nan
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def _run_categorical_test(
    df: pd.DataFrame,
    archetype_col: str,
    outcome_col: str,
) -> dict[str, Any]:
    """Chi-square (or Fisher for 2x2 with small expected counts)."""
    subset = df[[archetype_col, outcome_col]].dropna()
    result: dict[str, Any] = {
        "archetype_col": archetype_col,
        "outcome_col": outcome_col,
        "n": len(subset),
        "test": None,
        "statistic": np.nan,
        "p_value": np.nan,
        "effect_size": np.nan,
        "notes": "",
    }
    if subset.empty or subset[outcome_col].nunique() < 2 or subset[archetype_col].nunique() < 2:
        result["notes"] = "Insufficient variation for test."
        return result

    table = pd.crosstab(subset[archetype_col], subset[outcome_col])
    expected = stats.chi2_contingency(table)[3]
    low_expected = (expected < 5).sum()
    weak_assumptions = low_expected > 0

    if table.shape == (2, 2) and weak_assumptions:
        try:
            oddsratio, p_value = stats.fisher_exact(table.values)
            result.update(
                {
                    "test": "fisher_exact",
                    "statistic": oddsratio,
                    "p_value": p_value,
                    "effect_size": np.nan,
                    "notes": "Chi-square expected counts < 5; used Fisher's exact test.",
                }
            )
            return result
        except Exception as exc:
            result["notes"] = f"Fisher exact failed: {exc}"

    chi2, p_value, dof, _ = stats.chi2_contingency(table)
    notes = []
    if weak_assumptions:
        notes.append("Some expected cell counts < 5; chi-square assumptions may be weak.")
    result.update(
        {
            "test": "chi_square",
            "statistic": chi2,
            "p_value": p_value,
            "effect_size": _cramers_v(table.values),
            "notes": " ".join(notes),
        }
    )
    return result


def _epsilon_squared(kruskal_h: float, n: int) -> float:
    if n <= 0:
        return np.nan
    return float((kruskal_h - 1) / (n - 1)) if n > 1 else np.nan


def run_chi_square_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Archetype × dissonance and archetype × compensatory tests per option/scenario."""
    rows: list[dict[str, Any]] = []
    for opt_key in OPTIONS:
        for scenario_key, scenario in SCENARIOS.items():
            arch_col = f"archetype_{opt_key}_{scenario_key}"
            for outcome_col, outcome_name in [
                (scenario["dissonance_col"], "dissonance"),
                (scenario["compensatory_col"], "compensatory"),
            ]:
                test = _run_categorical_test(df, arch_col, outcome_col)
                rows.append(
                    {
                        "option": opt_key,
                        "scenario": scenario_key,
                        "outcome": outcome_name,
                        **test,
                    }
                )
    return pd.DataFrame(rows)


def run_kruskal_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Kruskal-Wallis comparisons of continuous variables across archetypes."""
    rows: list[dict[str, Any]] = []
    for opt_key in OPTIONS:
        for scenario_key in SCENARIOS:
            arch_col = f"archetype_{opt_key}_{scenario_key}"
            for var in CONTINUOUS_OUTCOMES:
                subset = df[[arch_col, var]].dropna()
                groups = [
                    group[var].values
                    for _, group in subset.groupby(arch_col)
                    if len(group) >= 1
                ]
                if len(groups) < 2:
                    rows.append(
                        {
                            "option": opt_key,
                            "scenario": scenario_key,
                            "variable": var,
                            "n": len(subset),
                            "test": "kruskal_wallis",
                            "statistic": np.nan,
                            "p_value": np.nan,
                            "effect_size_epsilon_sq": np.nan,
                            "notes": "Fewer than two archetype groups with data.",
                        }
                    )
                    continue
                h_stat, p_value = stats.kruskal(*groups)
                rows.append(
                    {
                        "option": opt_key,
                        "scenario": scenario_key,
                        "variable": var,
                        "n": len(subset),
                        "test": "kruskal_wallis",
                        "statistic": h_stat,
                        "p_value": p_value,
                        "effect_size_epsilon_sq": _epsilon_squared(h_stat, len(subset)),
                        "notes": "",
                    }
                )
    return pd.DataFrame(rows)


def run_logistic_models(df: pd.DataFrame) -> pd.DataFrame:
    """Logistic regression for dissonance and compensatory outcomes by archetype."""
    controls = [c for c in OPTIONAL_CONTROL_COLUMNS if c in df.columns]
    rows: list[dict[str, Any]] = []

    for opt_key, opt in OPTIONS.items():
        for scenario_key, scenario in SCENARIOS.items():
            arch_col = f"archetype_{opt_key}_{scenario_key}"
            reference = opt["reference"]
            for outcome_col, outcome_name in [
                (scenario["dissonance_col"], "dissonance"),
                (scenario["compensatory_col"], "compensatory"),
            ]:
                model_cols = [outcome_col, arch_col, *controls]
                model_df = df[model_cols].dropna()
                base_row = {
                    "option": opt_key,
                    "scenario": scenario_key,
                    "outcome": outcome_name,
                    "outcome_col": outcome_col,
                    "archetype_col": arch_col,
                    "reference_category": reference,
                    "n": len(model_df),
                    "converged": False,
                    "warning": "",
                }
                if model_df.empty or model_df[outcome_col].nunique() < 2:
                    rows.append({**base_row, "warning": "Insufficient data or no outcome variation."})
                    continue
                if model_df[arch_col].nunique() < 2:
                    rows.append({**base_row, "warning": "Only one archetype level present."})
                    continue

                rhs = [f"C({arch_col}, Treatment(reference='{reference}'))"]
                rhs.extend(controls)
                formula = f"{outcome_col} ~ " + " + ".join(rhs)

                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        fit = logit(formula, data=model_df).fit(disp=0, maxiter=200)
                    warn_text = "; ".join(str(w.message) for w in caught) if caught else ""
                    params = fit.params
                    pvalues = fit.pvalues
                    for term in params.index:
                        if term == "Intercept":
                            continue
                        rows.append(
                            {
                                **base_row,
                                "term": term,
                                "coef": params[term],
                                "p_value": pvalues[term],
                                "converged": bool(fit.mle_retvals.get("converged", True)),
                                "warning": warn_text,
                            }
                        )
                except Exception as exc:
                    rows.append({**base_row, "warning": f"Model failed: {exc}"})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _slug(text: str) -> str:
    return text.lower().replace(" ", "_").replace("-", "_")


def _make_quadrant_plot(
    df: pd.DataFrame,
    *,
    option_key: str,
    scenario_key: str,
    split_method: str,
    suffix: str,
) -> None:
    """Scatter/quadrant plot for one option-scenario archetype segmentation."""
    option = OPTIONS[option_key]
    scenario = SCENARIOS[scenario_key]
    arch_col = f"archetype_{option_key}_{scenario_key}"
    moderator_col = option["moderator_col"]
    design_col = scenario["design_col"]

    plot_df = df[[arch_col, moderator_col, design_col]].dropna().copy()
    if plot_df.empty:
        return

    # Add horizontal jitter so the two design-choice columns are readable.
    rng = np.random.default_rng(42)
    plot_df["design_jitter"] = plot_df[design_col].astype(float) + rng.uniform(-0.08, 0.08, len(plot_df))

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=plot_df,
        x="design_jitter",
        y=moderator_col,
        hue=arch_col,
        alpha=0.75,
        s=55,
        ax=ax,
    )

    ax.set_xlim(-0.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Accuracy", "Fairness"])
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)

    valid = plot_df[moderator_col].dropna()
    if split_method == "median":
        cutoff = valid.median()
        ax.axhline(cutoff, color="black", linestyle="--", linewidth=1)
    elif split_method == "tertile":
        q33, q67 = valid.quantile([1 / 3, 2 / 3])
        ax.axhline(q33, color="black", linestyle="--", linewidth=1)
        ax.axhline(q67, color="black", linestyle="--", linewidth=1)

    title_label = f"Option {option_key} — {scenario_key}: Archetype quadrant view"
    ax.set_title(title_label)
    ax.set_xlabel("Design choice")
    ax.set_ylabel(moderator_col)
    ax.legend(title="Archetype", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    plt.tight_layout()
    fig.savefig(
        FIGURES_DIR / f"quadrant_option{option_key}_{scenario_key.lower()}{suffix}.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def make_plots(df: pd.DataFrame, *, suffix: str = "") -> None:
    """Bar plots for archetype distributions and outcome proportions."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    split_method = "tertile" if "tertile" in suffix else "median"

    for opt_key in OPTIONS:
        for scenario_key in SCENARIOS:
            arch_col = f"archetype_{opt_key}_{scenario_key}"
            title_base = f"Option {opt_key} — {scenario_key}"
            counts = df[arch_col].value_counts().sort_index()
            if counts.empty:
                continue

            fig, ax = plt.subplots(figsize=(10, 5))
            counts.plot(kind="bar", ax=ax, color="steelblue")
            ax.set_title(f"{title_base}: Archetype distribution")
            ax.set_xlabel("Archetype")
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=45)
            plt.tight_layout()
            fig.savefig(
                FIGURES_DIR / f"archetype_distribution_option{opt_key}_{scenario_key.lower()}{suffix}.png",
                dpi=150,
            )
            plt.close(fig)

            for outcome_col, outcome_name in [
                (SCENARIOS[scenario_key]["dissonance_col"], "dissonance"),
                (SCENARIOS[scenario_key]["compensatory_col"], "compensatory"),
            ]:
                plot_df = df[[arch_col, outcome_col]].dropna()
                if plot_df.empty:
                    continue
                props = plot_df.groupby(arch_col)[outcome_col].mean().sort_index()
                fig, ax = plt.subplots(figsize=(10, 5))
                props.plot(kind="bar", ax=ax, color="darkorange")
                ax.set_ylim(0, 1)
                ax.set_title(f"{title_base}: {outcome_name.title()} proportion by archetype")
                ax.set_xlabel("Archetype")
                ax.set_ylabel(f"Proportion with {outcome_name}")
                ax.tick_params(axis="x", rotation=45)
                plt.tight_layout()
                fig.savefig(
                    FIGURES_DIR
                    / f"{outcome_name}_by_archetype_option{opt_key}_{scenario_key.lower()}{suffix}.png",
                    dpi=150,
                )
                plt.close(fig)

            _make_quadrant_plot(
                df,
                option_key=opt_key,
                scenario_key=scenario_key,
                split_method=split_method,
                suffix=suffix,
            )


# ---------------------------------------------------------------------------
# Output persistence
# ---------------------------------------------------------------------------


def save_outputs(
    df: pd.DataFrame,
    counts: pd.DataFrame,
    outcomes: pd.DataFrame,
    tests_cat: pd.DataFrame,
    tests_kw: pd.DataFrame,
    logistic: pd.DataFrame,
    *,
    suffix: str = "",
) -> dict[str, Path]:
    """Write CSV outputs and return paths."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "segmented_data": OUTPUT_DIR / f"archetype_segmented_data{suffix}.csv",
        "counts": OUTPUT_DIR / f"archetype_counts{suffix}.csv",
        "outcome_summary": OUTPUT_DIR / f"archetype_outcome_summary{suffix}.csv",
        "tests_chi_square": OUTPUT_DIR / f"archetype_tests_chi_square{suffix}.csv",
        "tests_kruskal": OUTPUT_DIR / f"archetype_tests_kruskal{suffix}.csv",
        "logistic_models": OUTPUT_DIR / f"archetype_logistic_models{suffix}.csv",
    }
    df.to_csv(paths["segmented_data"], index=False)
    counts.to_csv(paths["counts"], index=False)
    outcomes.to_csv(paths["outcome_summary"], index=False)
    tests_cat.to_csv(paths["tests_chi_square"], index=False)
    tests_kw.to_csv(paths["tests_kruskal"], index=False)
    logistic.to_csv(paths["logistic_models"], index=False)

    combined_tests = pd.concat(
        [
            tests_cat.assign(test_family="chi_square_or_fisher"),
            tests_kw.assign(test_family="kruskal_wallis"),
        ],
        ignore_index=True,
        sort=False,
    )
    combined_path = OUTPUT_DIR / f"archetype_tests{suffix}.csv"
    combined_tests.to_csv(combined_path, index=False)
    paths["tests_combined"] = combined_path
    return paths


def print_summary(
    n_loaded: int,
    n_clean: int,
    counts: pd.DataFrame,
    paths: dict[str, Path],
) -> None:
    """Print concise run summary to stdout."""
    print("=" * 60)
    print("Archetype segmentation summary")
    print("=" * 60)
    print(f"Rows loaded: {n_loaded}")
    print(f"Rows after attention filter: {n_clean}")
    print("\nArchetype counts by option/scenario:")
    for _, row in counts.sort_values(["option", "scenario", "archetype"]).iterrows():
        print(
            f"  Option {row['option']} {row['scenario']}: "
            f"{row['archetype']} — n={row['n']} ({row['percent']}%)"
        )
    print("\nSaved outputs:")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print(f"  figures: {FIGURES_DIR}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    df_clean: pd.DataFrame,
    *,
    split_method: str = "median",
    suffix: str = "",
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Execute segmentation, summaries, tests, models, and plots."""
    work = create_design_choice_labels(df_clean)
    work = create_unified_outcomes(work)
    work = assign_archetypes(work, split_method=split_method)

    counts = summarize_counts(work)
    outcomes = summarize_outcomes(work)
    tests_cat = run_chi_square_tests(work)
    tests_kw = run_kruskal_tests(work)
    logistic = run_logistic_models(work)
    paths = save_outputs(work, counts, outcomes, tests_cat, tests_kw, logistic, suffix=suffix)
    make_plots(work, suffix=suffix)
    return work, paths


def main(split_method: str = SPLIT_METHOD, run_tertile_sensitivity: bool = True) -> None:
    """Main entry point."""
    full_data, clean_data = apply_attention_filter(load_data())

    full_path = OUTPUT_DIR / "full_data.csv"
    clean_path = OUTPUT_DIR / "clean_data_attention_passed.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    full_data.to_csv(full_path, index=False)
    clean_data.to_csv(clean_path, index=False)

    suffix = ""
    if split_method == "tertile":
        suffix = "_tertile_sensitivity"

    segmented, paths = run_pipeline(clean_data, split_method=split_method, suffix=suffix)
    counts = pd.read_csv(paths["counts"])
    print_summary(len(full_data), len(clean_data), counts, paths)

    if run_tertile_sensitivity and split_method == "median":
        print("\nRunning tertile sensitivity analysis...")
        _, tertile_paths = run_pipeline(
            clean_data,
            split_method="tertile",
            suffix="_tertile_sensitivity",
        )
        print("Tertile sensitivity outputs:")
        for name, path in tertile_paths.items():
            print(f"  {name}: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Archetype segmentation for AI developer survey.")
    parser.add_argument(
        "--split-method",
        choices=["median", "tertile"],
        default=SPLIT_METHOD,
        help="Grouping method for moderator variables (default: median).",
    )
    parser.add_argument(
        "--no-tertile-sensitivity",
        action="store_true",
        help="Skip automatic tertile sensitivity run when using median split.",
    )
    args = parser.parse_args()
    main(
        split_method=args.split_method,
        run_tertile_sensitivity=not args.no_tertile_sensitivity,
    )
