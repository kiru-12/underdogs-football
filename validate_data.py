"""
validate_data.py — Data quality validation for all collected datasets.

Checks all CSV and JSON files under data/raw/ for:
  - Missing values  (% per column; columns >20% missing flagged HIGH RISK)
  - Duplicate rows
  - Incorrect / unexpected data types
  - Out-of-range values (e.g. possession > 100%, age < 15 or > 50)
  - JSON structural integrity

Outputs
-------
  - Printed report to stdout
  - data/processed/data_quality_report.txt

Run
---
    python validate_data.py

Exit codes
----------
  0  All checks passed (no HIGH RISK columns found)
  1  At least one HIGH RISK issue detected
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import PATHS

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

MISSING_HIGH_RISK_THRESHOLD = 0.20   # >20% missing → HIGH RISK

# Numeric column value-range rules
# Format:  column_name: (min_allowed, max_allowed)
# Applied to any DataFrame that contains the column, regardless of source file.
RANGE_RULES: dict[str, tuple[float, float]] = {
    "possession_pct":          (0.0,   100.0),
    "possession":              (0.0,   100.0),
    "shots_on_target_pct":     (0.0,   100.0),
    "clean_sheets_pct":        (0.0,   100.0),
    "high_press_pct":          (0.0,   100.0),
    "xg":                      (0.0,   200.0),
    "xga":                     (0.0,   200.0),
    "xg_per90":                (0.0,     6.0),
    "xga_per90":               (0.0,     6.0),
    "ppda":                    (1.0,    50.0),
    "avg_age":                 (15.0,   45.0),
    "captain_age":             (15.0,   45.0),
    "manager_tenure_months":   (0.0,   300.0),
    "squad_size":              (11.0,   40.0),
    "foreign_players":         (0.0,    40.0),
    "squad_market_value_eur":  (0.0,   5e9),
    "avg_player_value_eur":    (0.0,   2e8),
    "pre_season_odds":         (1.0,  10000.0),
    "wage_bill_rank":          (1.0,    30.0),
}

# Expected dtypes for key columns (checked where present)
# Format:  column_name: expected_pandas_dtype_kind  ("i"=int, "f"=float, "O"=object/str, "b"=bool)
DTYPE_EXPECTATIONS: dict[str, str] = {
    "squad_market_value_eur": "f",
    "avg_player_value_eur":   "f",
    "pre_season_odds":        "f",
    "manager_tenure_months":  "f",
    "squad_size":             "f",
    "avg_age":                "f",
    "foreign_players":        "f",
    "xg":                     "f",
    "xga":                    "f",
    "possession_pct":         "f",
    "possession":             "f",
    "underdog_label":         "b",
    "historic_first_time":    "b",
    "rival_top_team_underperformed": "b",
}


# ─────────────────────────────────────────────────────────────────────────────
# Report accumulator
# ─────────────────────────────────────────────────────────────────────────────

class Report:
    """Accumulates formatted report lines and tracks HIGH RISK flags."""

    def __init__(self) -> None:
        self._lines: list[str] = []
        self.high_risk_count = 0

    def line(self, text: str = "") -> None:
        self._lines.append(text)

    def header(self, title: str) -> None:
        self._lines.append("")
        self._lines.append("─" * 65)
        self._lines.append(title)
        self._lines.append("─" * 65)

    def ok(self, msg: str) -> None:
        self._lines.append(f"  ✓  {msg}")

    def warn(self, msg: str) -> None:
        self._lines.append(f"  ⚠  {msg}")

    def risk(self, msg: str) -> None:
        self._lines.append(f"  ✗  [HIGH RISK] {msg}")
        self.high_risk_count += 1

    def text(self) -> str:
        return "\n".join(self._lines)

    def print(self) -> None:
        print(self.text())


# ─────────────────────────────────────────────────────────────────────────────
# CSV / DataFrame checks
# ─────────────────────────────────────────────────────────────────────────────

def check_dataframe(df: pd.DataFrame, source: str, report: Report) -> None:
    """Run all quality checks on a single DataFrame.

    Parameters
    ----------
    df:
        DataFrame loaded from a CSV or constructed from JSON.
    source:
        File name or identifier used in report messages.
    report:
        Report accumulator to write findings into.
    """
    report.header(f"File: {source}  ({len(df)} rows × {len(df.columns)} cols)")

    if df.empty:
        report.warn("DataFrame is empty — no checks performed.")
        return

    _check_missing(df, source, report)
    _check_duplicates(df, source, report)
    _check_dtypes(df, source, report)
    _check_ranges(df, source, report)


def _check_missing(df: pd.DataFrame, source: str, report: Report) -> None:
    """Report missing value percentages per column."""
    n = len(df)
    missing = df.isnull().sum()
    any_missing = False

    for col, count in missing.items():
        if count == 0:
            continue
        any_missing = True
        pct = count / n
        msg = f"{col}: {count}/{n} missing ({pct:.1%})"
        if pct > MISSING_HIGH_RISK_THRESHOLD:
            report.risk(f"Missing > 20%  — {msg}")
        else:
            report.warn(f"Missing values — {msg}")

    if not any_missing:
        report.ok("No missing values.")


def _check_duplicates(df: pd.DataFrame, source: str, report: Report) -> None:
    """Report duplicate rows."""
    n_dup = df.duplicated().sum()
    if n_dup == 0:
        report.ok("No duplicate rows.")
    else:
        report.risk(f"{n_dup} duplicate row(s) found.")


def _check_dtypes(df: pd.DataFrame, source: str, report: Report) -> None:
    """Check that columns with expected dtype kinds are correctly typed."""
    issues: list[str] = []
    for col, expected_kind in DTYPE_EXPECTATIONS.items():
        if col not in df.columns:
            continue
        actual_kind = df[col].dtype.kind
        # Allow int (i/u) where float (f) expected — common after to_numeric
        compatible = (
            actual_kind == expected_kind
            or (expected_kind == "f" and actual_kind in ("i", "u"))
            or (expected_kind == "b" and actual_kind in ("b", "O"))
        )
        if not compatible:
            issues.append(
                f"{col}: expected kind='{expected_kind}', got dtype='{df[col].dtype}'"
            )

    if not issues:
        report.ok("All checked column dtypes are valid.")
    else:
        for issue in issues:
            report.warn(f"Dtype mismatch — {issue}")


def _check_ranges(df: pd.DataFrame, source: str, report: Report) -> None:
    """Check numeric columns for out-of-range values."""
    violations: list[str] = []

    for col, (lo, hi) in RANGE_RULES.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue

        out = series[(series < lo) | (series > hi)]
        if not out.empty:
            violations.append(
                f"{col}: {len(out)} value(s) outside [{lo}, {hi}] "
                f"— min={series.min():.3g}, max={series.max():.3g}"
            )

    if not violations:
        report.ok("All range checks passed.")
    else:
        for v in violations:
            report.risk(f"Out-of-range — {v}")


# ─────────────────────────────────────────────────────────────────────────────
# JSON checks
# ─────────────────────────────────────────────────────────────────────────────

def check_json_file(path: Path, report: Report) -> None:
    """Validate a single JSON file for structural integrity.

    Checks:
      - File is valid JSON (parseable)
      - If it contains a list, each element has consistent keys
      - If it contains a dict, reports top-level keys and value types
      - Checks for null values in expected numeric fields

    Parameters
    ----------
    path:
        Absolute path to the JSON file.
    report:
        Report accumulator.
    """
    report.header(f"File: {path.name}")

    try:
        with path.open(encoding="utf-8") as f:
            data: Any = json.load(f)
    except json.JSONDecodeError as exc:
        report.risk(f"Invalid JSON — {exc}")
        return

    if isinstance(data, list):
        report.ok(f"Valid JSON array — {len(data)} element(s).")
        if data:
            _check_json_list(data, report)
    elif isinstance(data, dict):
        report.ok(f"Valid JSON object — {len(data)} top-level key(s).")
        _check_json_dict(data, report)
    else:
        report.warn(f"Unexpected JSON root type: {type(data).__name__}")


def _check_json_list(records: list[dict], report: Report) -> None:
    """Check a JSON array of objects for key consistency and null values."""
    if not isinstance(records[0], dict):
        report.warn("Array elements are not objects — skipping key checks.")
        return

    all_keys = set(records[0].keys())
    inconsistent = [
        i for i, rec in enumerate(records)
        if isinstance(rec, dict) and set(rec.keys()) != all_keys
    ]
    if inconsistent:
        report.warn(
            f"Key inconsistency in {len(inconsistent)} record(s) "
            f"(indices: {inconsistent[:5]}{'…' if len(inconsistent) > 5 else ''})"
        )
    else:
        report.ok(f"All {len(records)} records share the same key set.")

    # Count None / null values per key
    null_counts: dict[str, int] = {}
    for rec in records:
        if isinstance(rec, dict):
            for k, v in rec.items():
                if v is None:
                    null_counts[k] = null_counts.get(k, 0) + 1
    for k, count in null_counts.items():
        pct = count / len(records)
        msg = f"{k}: {count}/{len(records)} null ({pct:.1%})"
        if pct > MISSING_HIGH_RISK_THRESHOLD:
            report.risk(f"High null rate in JSON array — {msg}")
        else:
            report.warn(f"Null values in JSON — {msg}")


def _check_json_dict(data: dict, report: Report) -> None:
    """Check a JSON object for None values in expected numeric fields."""
    numeric_keys = {
        "squad_market_value_eur", "avg_player_value_eur", "squad_size",
        "avg_age", "foreign_players",
    }
    for key in numeric_keys:
        if key in data and data[key] is None:
            report.warn(f"Null value for numeric field: {key}")


# ─────────────────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────────────────

def run_validation(raw_dir: Path, output_path: Path) -> int:
    """Run all data quality checks and write the report.

    Parameters
    ----------
    raw_dir:
        Directory containing raw data files (CSV + JSON).
    output_path:
        Path where the text report is written.

    Returns
    -------
    int — number of HIGH RISK issues found.
    """
    report = Report()

    report.line("=" * 65)
    report.line("DATA QUALITY REPORT — Underdog Football Project")
    report.line(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.line(f"Raw data directory: {raw_dir}")
    report.line("=" * 65)

    # ── Discover files ────────────────────────────────────────────────────
    csv_files = sorted(raw_dir.rglob("*.csv"))
    json_files = sorted(
        p for p in raw_dir.rglob("*.json")
        if ".ipynb_checkpoints" not in str(p)
    )

    if not csv_files and not json_files:
        report.line()
        report.warn(
            "No CSV or JSON files found in data/raw/. "
            "Run the scraper and build_manual_case_studies.py first."
        )
    else:
        report.line()
        report.line(
            f"Found {len(csv_files)} CSV file(s) and {len(json_files)} JSON file(s)."
        )

    # ── CSV files ─────────────────────────────────────────────────────────
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            report.header(f"File: {csv_path.name}")
            report.risk(f"Could not load CSV — {exc}")
            continue
        check_dataframe(df, csv_path.name, report)

    # ── JSON files ────────────────────────────────────────────────────────
    for json_path in json_files:
        check_json_file(json_path, report)

    # ── Summary ───────────────────────────────────────────────────────────
    report.line()
    report.line("=" * 65)
    report.line("SUMMARY")
    report.line("=" * 65)
    report.line(f"  CSV files checked  : {len(csv_files)}")
    report.line(f"  JSON files checked : {len(json_files)}")
    report.line(f"  HIGH RISK issues   : {report.high_risk_count}")
    if report.high_risk_count == 0:
        report.line("  Status             : ✓ PASS — no high-risk issues detected")
    else:
        report.line(
            f"  Status             : ✗ FAIL — {report.high_risk_count} issue(s) require attention"
        )
    report.line("=" * 65)

    # ── Print & save ──────────────────────────────────────────────────────
    report.print()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.text(), encoding="utf-8")
    print(f"\nReport saved to: {output_path}")

    return report.high_risk_count


if __name__ == "__main__":
    raw_dir = PATHS["raw"]
    output_path = PATHS["processed"] / "data_quality_report.txt"

    n_issues = run_validation(raw_dir, output_path)
    sys.exit(1 if n_issues > 0 else 0)
