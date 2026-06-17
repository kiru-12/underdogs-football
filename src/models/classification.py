"""
classification.py — Train and evaluate a binary classifier to identify
teams that "exceeded expectations".

Label definition
----------------
  1 = underdog success (one of the 9 case studies or a comparable historical upset)
  0 = baseline team-season (finished roughly as expected by pre-competition metrics)

The positive class is deliberately small; we compensate with:
  - class_weight="balanced" in sklearn estimators
  - scale_pos_weight in XGBoost
  - Stratified K-Fold cross-validation
  - PR-AUC as the primary evaluation metric (better than ROC-AUC for imbalanced data)

Usage
-----
    clf = UnderdogClassifier()
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)
    report = clf.evaluate(X_test, y_test)
    clf.save()
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import ALL_FEATURE_COLS, MODEL_PARAMS, PATHS

logger = logging.getLogger(__name__)


class UnderdogClassifier:
    """XGBoost binary classifier with optional Random Forest baseline."""

    def __init__(
        self,
        feature_cols: Optional[list[str]] = None,
        model: str = "xgboost",
    ) -> None:
        self.feature_cols = feature_cols or ALL_FEATURE_COLS
        self.model_type = model
        self._is_fitted = False

        xgb_params = MODEL_PARAMS["classification"]["xgboost"].copy()
        rf_params = MODEL_PARAMS["classification"]["random_forest"].copy()
        cv_params = MODEL_PARAMS["classification"]["cross_validation"]

        estimator: XGBClassifier | RandomForestClassifier
        if model == "xgboost":
            estimator = XGBClassifier(**xgb_params)
        elif model == "random_forest":
            estimator = RandomForestClassifier(**rf_params, class_weight="balanced")
        else:
            raise ValueError(f"Unknown model type: {model!r}")

        self.pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ])

        self._cv = StratifiedKFold(**cv_params)
        self.cv_results_: Optional[dict] = None
        self.feature_importances_: Optional[pd.Series] = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "UnderdogClassifier":
        """Fit the pipeline on training data.

        Parameters
        ----------
        X:
            Feature DataFrame (must contain self.feature_cols).
        y:
            Binary label series (1 = underdog success, 0 = baseline).
        """
        X_feat = X[self.feature_cols]
        self.pipeline.fit(X_feat, y)
        self._is_fitted = True

        # Store feature importances from the underlying estimator
        clf = self.pipeline.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            self.feature_importances_ = pd.Series(
                clf.feature_importances_, index=self.feature_cols
            ).sort_values(ascending=False)

        logger.info("Classifier fitted on %d samples.", len(y))
        return self

    def cross_validate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Run stratified K-Fold cross-validation and return metric summary."""
        X_feat = X[self.feature_cols]
        results = cross_validate(
            self.pipeline,
            X_feat,
            y,
            cv=self._cv,
            scoring=["roc_auc", "average_precision", "f1"],
            return_train_score=True,
        )
        self.cv_results_ = {k: float(np.mean(v)) for k, v in results.items()}
        logger.info(
            "CV results — ROC-AUC: %.3f | PR-AUC: %.3f | F1: %.3f",
            self.cv_results_["test_roc_auc"],
            self.cv_results_["test_average_precision"],
            self.cv_results_["test_f1"],
        )
        return self.cv_results_

    # ------------------------------------------------------------------
    # Predict & evaluate
    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.pipeline.predict(X[self.feature_cols])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.pipeline.predict_proba(X[self.feature_cols])

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Return a dictionary of evaluation metrics on a test set."""
        self._check_fitted()
        preds = self.predict(X)
        probas = self.predict_proba(X)[:, 1]
        report = classification_report(y, preds, output_dict=True)
        return {
            "classification_report": report,
            "roc_auc": roc_auc_score(y, probas),
            "pr_auc": average_precision_score(y, probas),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None) -> Path:
        out = path or (PATHS["models"] / f"classifier_{self.model_type}.joblib")
        joblib.dump(self, out)
        logger.info("Classifier saved to %s", out)
        return out

    @classmethod
    def load(cls, path: Path) -> "UnderdogClassifier":
        return joblib.load(path)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before using this classifier.")
