"""
feature_importance.py — XGBoost classification + SHAP explainability.

Pipeline
--------
  1. Load data/processed/features.csv
  2. Target: underdog_label (1 = underdog success, 0 = normal).
     NOTE: if all labels are identical (current dataset is all underdogs),
     a proxy binary target is derived from pre_season_odds — teams with
     odds > median are labelled 1 (extreme underdog), others 0 (moderate).
  3. Impute missing values with column medians; apply MinMaxScaler.
  4. 80/20 stratified train/test split.
  5. Train XGBoostClassifier (n_estimators=100, max_depth=4, lr=0.1).
  6. Evaluate: classification report + ROC-AUC.
  7. SHAP feature importance:
       - Summary bar chart  (mean |SHAP| per feature)
       - Beeswarm plot
       - Waterfall chart for Leicester City (top underdog)
  8. Save all plots to outputs/plots/
  9. Save trained model to data/models/xgboost_model.pkl

Run
---
    python feature_importance.py

Outputs
-------
    outputs/plots/shap_summary_bar.png
    outputs/plots/shap_beeswarm.png
    outputs/plots/shap_waterfall_leicester.png
    data/models/xgboost_model.pkl
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — must be before pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import PATHS

# ── Paths ─────────────────────────────────────────────────────────────────────
FEATURES_CSV = PATHS["processed"] / "features.csv"
MODEL_PKL    = PATHS["models"]    / "xgboost_model.pkl"
PLOTS_DIR    = ROOT / "outputs" / "plots"

# Non-feature columns (identifiers, free-text, raw metadata)
NON_FEATURE_COLS = {
    "team", "season", "competition", "league_or_tournament", "final_achievement",
    "manager_name", "dominant_formation", "playing_style",
    "key_player_1", "key_player_2", "rival_top_team_underperformed",
    "historic_first_time", "underdog_label",
    "pre_season_odds", "squad_market_value_eur", "wage_bill_rank",
    "manager_tenure_months",
}

XGBOOST_PARAMS = dict(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    verbosity=0,
)


# ── Target construction ───────────────────────────────────────────────────────

def build_target(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Return a binary (int) target Series and a description string.

    Priority
    --------
    1. ``underdog_label`` column — used directly if it contains both 0 and 1.
    2. Proxy via ``pre_season_odds``: teams above the median odds are labelled
       1 (extreme underdog), the rest 0 (moderate underdog).
    3. Proxy via ``squad_value_vs_league_avg`` < median → 1 (resource underdog).
    """
    if "underdog_label" in df.columns:
        y = df["underdog_label"].map({True: 1, False: 0, 1: 1, 0: 0})
        if y.nunique(dropna=False) >= 2:
            return y.fillna(0).astype(int), "underdog_label (original binary)"

    # Proxy 1: pre_season_odds
    if "pre_season_odds" in df.columns and df["pre_season_odds"].notna().sum() >= 4:
        odds      = pd.to_numeric(df["pre_season_odds"], errors="coerce")
        threshold = odds.median()
        y_proxy   = (odds > threshold).fillna(False).astype(int)
        return y_proxy, (
            f"proxy — pre_season_odds > median ({threshold:.0f})  "
            f"[1 = extreme underdog, 0 = moderate underdog]"
        )

    # Proxy 2: squad_value_vs_league_avg
    if "squad_value_vs_league_avg" in df.columns:
        ratio     = pd.to_numeric(df["squad_value_vs_league_avg"], errors="coerce")
        threshold = ratio.median()
        y_proxy   = (ratio < threshold).fillna(False).astype(int)
        return y_proxy, (
            f"proxy — squad_value_vs_league_avg < median ({threshold:.3f})  "
            f"[1 = resource underdog, 0 = moderate]"
        )

    raise ValueError(
        "Cannot build a binary target: underdog_label is single-class and no "
        "proxy column (pre_season_odds / squad_value_vs_league_avg) is available."
    )


# ── Feature selection & preprocessing ────────────────────────────────────────

def select_features(df: pd.DataFrame) -> list[str]:
    """Return numeric feature columns, excluding identifiers/target."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in NON_FEATURE_COLS and df[c].notna().sum() > 0]


def preprocess(X: pd.DataFrame) -> tuple[np.ndarray, SimpleImputer, MinMaxScaler]:
    """Median-impute then MinMax-scale; return array + fitted transformers."""
    imputer = SimpleImputer(strategy="median")
    scaler  = MinMaxScaler()
    return scaler.fit_transform(imputer.fit_transform(X)), imputer, scaler


# ── Train / evaluate ──────────────────────────────────────────────────────────

def train_and_evaluate(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
) -> XGBClassifier:
    """Fit XGBoost, print classification report and ROC-AUC, return model."""
    n_neg     = int((y_train == 0).sum())
    n_pos     = int((y_train == 1).sum())
    scale_pos = n_neg / n_pos if n_pos > 0 else 1.0

    model = XGBClassifier(**XGBOOST_PARAMS, scale_pos_weight=scale_pos)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 55)
    print("XGBOOST EVALUATION")
    print("=" * 55)
    print(classification_report(y_test, y_pred, zero_division=0))

    if len(set(y_test)) >= 2:
        print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    else:
        print("ROC-AUC: N/A (only one class present in the test split)")

    return model


# ── SHAP plots ────────────────────────────────────────────────────────────────

def _save_current_figure(path: Path, title: str) -> None:
    """Add title, tighten layout, save and close the current matplotlib figure."""
    fig = plt.gcf()
    fig.suptitle(title, fontsize=11, y=1.01)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_shap(
    model:         XGBClassifier,
    X_all:         np.ndarray,
    feature_names: list[str],
    df_meta:       pd.DataFrame,
) -> None:
    """Compute SHAP values and save bar, beeswarm, and Leicester waterfall plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    X_df        = pd.DataFrame(X_all, columns=feature_names)
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer(X_df)           # shap.Explanation object

    # ── 1. Summary bar chart (mean |SHAP value| per feature) ─────────────
    shap.plots.bar(shap_values, max_display=len(feature_names), show=False)
    bar_path = PLOTS_DIR / "shap_summary_bar.png"
    _save_current_figure(bar_path, "SHAP Feature Importance (mean |SHAP value|)")
    print(f"Saved SHAP bar chart   → {bar_path}")

    # ── 2. Beeswarm plot ──────────────────────────────────────────────────
    shap.plots.beeswarm(shap_values, max_display=len(feature_names), show=False)
    bee_path = PLOTS_DIR / "shap_beeswarm.png"
    _save_current_figure(bee_path, "SHAP Beeswarm — Feature Impact Distribution")
    print(f"Saved SHAP beeswarm    → {bee_path}")

    # ── 3. Waterfall chart for Leicester City ─────────────────────────────
    leicester_mask = df_meta["team"].str.contains("Leicester", case=False, na=False)
    if leicester_mask.any():
        pos = int(leicester_mask[leicester_mask].index[0])
        shap.plots.waterfall(shap_values[pos], max_display=len(feature_names), show=False)
        wf_path = PLOTS_DIR / "shap_waterfall_leicester.png"
        _save_current_figure(wf_path, "SHAP Waterfall — Leicester City 2015-16")
        print(f"Saved SHAP waterfall   → {wf_path}")
    else:
        print("Leicester City not found in dataset — skipping waterfall plot.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # 1. Load features
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"{FEATURES_CSV} not found.  Run 'python build_features.py' first."
        )
    df = pd.read_csv(FEATURES_CSV)
    print(f"Loaded features: {df.shape[0]} rows × {df.shape[1]} columns")

    # 2. Build binary target
    y, target_desc = build_target(df)
    print(f"\nTarget : {target_desc}")
    print(f"Classes: {y.value_counts().sort_index().to_dict()}")

    # 3. Select numeric feature columns
    feature_cols = select_features(df)
    if not feature_cols:
        raise ValueError(
            "No usable numeric feature columns found.  "
            "Run build_features.py to populate the feature matrix."
        )
    print(f"\nFeature columns ({len(feature_cols)}): {feature_cols}")
    X = df[feature_cols]

    # 4. Preprocess (impute + scale)
    X_sc, imputer, scaler = preprocess(X)

    # 5. 80 / 20 train-test split
    n = X_sc.shape[0]
    if n >= 4:
        stratify = y if y.nunique() >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sc, y.values,
            test_size=max(0.2, 2 / n),   # guarantee ≥2 test rows
            stratify=stratify,
            random_state=42,
        )
    else:
        X_tr, X_te, y_tr, y_te = X_sc, X_sc, y.values, y.values
        print("WARNING: dataset too small for a proper split — using train = test.")

    print(f"\nTrain: {len(X_tr)} rows  |  Test: {len(X_te)} rows")

    # 6. Train & evaluate
    model = train_and_evaluate(X_tr, X_te, y_tr, y_te)

    # 7. SHAP on the full dataset
    run_shap(model, X_sc, feature_cols, df.reset_index(drop=True))

    # 8. Save model artefact
    PATHS["models"].mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "imputer": imputer, "scaler": scaler, "feature_cols": feature_cols},
        MODEL_PKL,
    )
    print(f"\nSaved XGBoost model    → {MODEL_PKL}")
    print("\nDone.")


if __name__ == "__main__":
    main()
