"""
clustering.py — K-Means clustering on football underdog data.

Pipeline
--------
  1. Load data/processed/features.csv
  2. Select numeric feature columns; drop identifiers
  3. Impute missing values with column medians
  4. Elbow method (k = 2–8) to find optimal k
  5. Train final K-Means with best k
  6. Assign cluster labels back to the DataFrame
  7. Print team-to-cluster assignments
  8. Plot a radar chart of average feature profile per cluster
  9. Save cluster_results.csv and kmeans_model.pkl

Run
---
    python clustering.py

Outputs
-------
    data/processed/cluster_results.csv
    data/models/kmeans_model.pkl
    outputs/plots/elbow_curve.png
    outputs/plots/cluster_radar.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import PATHS

# ── Paths ─────────────────────────────────────────────────────────────────────
FEATURES_CSV  = PATHS["processed"] / "features.csv"
RESULTS_CSV   = PATHS["processed"] / "cluster_results.csv"
MODEL_PKL     = PATHS["models"]    / "kmeans_model.pkl"
PLOTS_DIR     = ROOT / "outputs" / "plots"

# Columns that identify a row but are not features to cluster on
ID_COLS = {
    "team", "season", "competition", "league_or_tournament", "final_achievement",
    "pre_season_odds", "squad_market_value_eur", "wage_bill_rank",
    "manager_name", "dominant_formation", "playing_style",
    "key_player_1", "key_player_2", "rival_top_team_underperformed",
    "historic_first_time", "underdog_label", "manager_tenure_months",
}


def select_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return numeric feature columns that have at least some non-null values.

    We exclude the raw identifier and pass-through columns, keeping only the
    engineered feature dimensions.
    """
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric if c not in ID_COLS]

    # Retain only columns with ≥ 1 non-null value
    feature_cols = [c for c in feature_cols if df[c].notna().sum() > 0]

    if not feature_cols:
        raise ValueError(
            "No numeric feature columns found in features.csv.  "
            "Run build_features.py (and optionally the scrapers) first."
        )
    return df[feature_cols].copy(), feature_cols


def impute_and_scale(X: pd.DataFrame) -> np.ndarray:
    """Impute missing values with column medians, then MinMax-scale to [0, 1]."""
    imputer = SimpleImputer(strategy="median")
    scaler  = MinMaxScaler()
    X_imp   = imputer.fit_transform(X)
    X_sc    = scaler.fit_transform(X_imp)
    return X_sc


def elbow_analysis(X_sc: np.ndarray, k_range: range, random_state: int = 42) -> int:
    """Run the elbow method and return the optimal k.

    The optimal k is chosen as the point of maximum curvature (second
    derivative) in the inertia curve.  With very small datasets this often
    yields k = 2 or k = 3.

    Parameters
    ----------
    X_sc:
        Scaled feature matrix.
    k_range:
        Range of k values to test (default 2–8).
    random_state:
        Seed for reproducibility.

    Returns
    -------
    int — chosen optimal k.
    """
    inertias: list[float] = []
    k_vals = list(k_range)
    n_samples = X_sc.shape[0]

    # K-Means requires k < n_samples
    k_vals = [k for k in k_vals if k < n_samples]
    if not k_vals:
        raise ValueError(
            f"Dataset has only {n_samples} rows — no valid k in {list(k_range)}."
        )

    for k in k_vals:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(X_sc)
        inertias.append(km.inertia_)

    # ── Plot elbow curve ────────────────────────────────────────────────────
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k_vals, inertias, marker="o", color="steelblue", linewidth=2)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.set_title("K-Means Elbow Curve — Underdog Football Teams")
    ax.set_xticks(k_vals)
    ax.grid(axis="y", alpha=0.3)

    # Choose optimal k via maximum second-difference (curvature) of the inertia
    if len(k_vals) >= 3:
        diffs  = np.diff(inertias)
        diffs2 = np.diff(diffs)
        # The elbow is where inertia drops slowest (max second derivative index)
        elbow_idx = int(np.argmax(diffs2)) + 1   # +1 because of double diff offset
        best_k = k_vals[elbow_idx]
    else:
        best_k = k_vals[0]

    ax.axvline(x=best_k, color="tomato", linestyle="--", label=f"Chosen k = {best_k}")
    ax.legend()
    fig.tight_layout()
    elbow_path = PLOTS_DIR / "elbow_curve.png"
    fig.savefig(elbow_path, dpi=150)
    plt.close(fig)
    print(f"Saved elbow curve → {elbow_path}")
    print(f"Optimal k selected: {best_k}")
    return best_k


def train_kmeans(X_sc: np.ndarray, k: int, random_state: int = 42) -> KMeans:
    """Train the final K-Means model."""
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    km.fit(X_sc)
    return km


def print_cluster_assignments(df: pd.DataFrame, labels: np.ndarray) -> None:
    """Print which teams belong to which cluster."""
    print()
    print("=" * 55)
    print("CLUSTER ASSIGNMENTS")
    print("=" * 55)
    df_labeled = df[["team", "season"]].copy()
    df_labeled["cluster"] = labels
    for cluster_id in sorted(df_labeled["cluster"].unique()):
        members = df_labeled[df_labeled["cluster"] == cluster_id]
        print(f"\n  Cluster {cluster_id}:")
        for _, row in members.iterrows():
            print(f"    {row['team']:<22} ({row['season']})")
    print()


def plot_cluster_radar(
    df: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str],
    X_sc: np.ndarray,
) -> None:
    """Plot a radar chart of average feature profile per cluster.

    Uses the top 5 features by variance across clusters to keep the chart
    legible.  Each axis is already in [0, 1] from MinMaxScaler.
    """
    n_clusters = len(set(labels))

    # Build per-cluster means on the scaled matrix
    cluster_means: dict[int, np.ndarray] = {}
    for cid in range(n_clusters):
        mask = labels == cid
        cluster_means[cid] = X_sc[mask].mean(axis=0)

    # Select top features by inter-cluster variance
    means_matrix = np.vstack(list(cluster_means.values()))  # (n_clusters, n_features)
    inter_var = means_matrix.var(axis=0)
    top_n = min(8, len(feature_cols))
    top_idx = np.argsort(inter_var)[::-1][:top_n]
    top_labels = [feature_cols[i] for i in top_idx]
    # Shorten long names for display
    axis_labels = [l.replace("_", "\n") for l in top_labels]

    # Radar chart angles
    angles = np.linspace(0, 2 * np.pi, top_n, endpoint=False).tolist()
    angles += angles[:1]   # close the polygon

    colors = ["steelblue", "tomato", "mediumseagreen", "darkorange", "purple",
              "saddlebrown", "teal", "orchid"]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for cid, means in cluster_means.items():
        values = [means[i] for i in top_idx]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, color=colors[cid % len(colors)],
                label=f"Cluster {cid}")
        ax.fill(angles, values, alpha=0.10, color=colors[cid % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axis_labels, size=8)
    ax.set_ylim(0, 1)
    ax.set_title("Average Feature Profile per Cluster", pad=20, fontsize=12)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    fig.tight_layout()

    radar_path = PLOTS_DIR / "cluster_radar.png"
    fig.savefig(radar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved radar chart    → {radar_path}")


def main() -> None:
    # ── Load data ─────────────────────────────────────────────────────────
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"{FEATURES_CSV} not found.  Run 'python build_features.py' first."
        )
    df = pd.read_csv(FEATURES_CSV)
    print(f"Loaded features: {df.shape[0]} rows × {df.shape[1]} columns")

    # ── Select and prepare feature matrix ─────────────────────────────────
    X_raw, feature_cols = select_feature_matrix(df)
    print(f"Feature columns used: {feature_cols}")
    X_sc = impute_and_scale(X_raw)

    # ── Elbow analysis ────────────────────────────────────────────────────
    best_k = elbow_analysis(X_sc, k_range=range(2, 9))

    # ── Train final model ─────────────────────────────────────────────────
    km_model = train_kmeans(X_sc, best_k)
    labels   = km_model.labels_

    # ── Attach labels to DataFrame ─────────────────────────────────────────
    df["cluster"] = labels

    # ── Print assignments ─────────────────────────────────────────────────
    print_cluster_assignments(df, labels)

    # ── Radar chart ───────────────────────────────────────────────────────
    plot_cluster_radar(df, labels, feature_cols, X_sc)

    # ── Save results ──────────────────────────────────────────────────────
    PATHS["processed"].mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"Saved cluster results → {RESULTS_CSV}")

    PATHS["models"].mkdir(parents=True, exist_ok=True)
    joblib.dump(km_model, MODEL_PKL)
    print(f"Saved K-Means model  → {MODEL_PKL}")

    print("\nDone.")


if __name__ == "__main__":
    main()
