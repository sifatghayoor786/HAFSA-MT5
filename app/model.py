from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss, precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from app.features import feature_columns
from app.types import ModelMetrics

log = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    features: list[str]
    models: dict[str, object]
    model_weights: dict[str, float]
    metrics: ModelMetrics
    trained_rows: int


class AdaptiveModel:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.bundles: dict[tuple[str, str], ModelBundle] = {}

    def _path(self, symbol: str, timeframe: str) -> Path:
        clean = "".join(ch for ch in symbol if ch.isalnum() or ch in "-_")
        return self.model_dir / f"{clean}_{timeframe}.joblib"

    def load(self, symbol: str, timeframe: str) -> ModelBundle | None:
        key = (symbol, timeframe)
        if key in self.bundles:
            return self.bundles[key]
        path = self._path(symbol, timeframe)
        if not path.exists():
            return None
        try:
            bundle = joblib.load(path)
            self.bundles[key] = bundle
            return bundle
        except Exception:
            log.exception("Could not load model %s", path)
            return None

    def train(self, symbol: str, timeframe: str, frame: pd.DataFrame, min_rows: int = 900) -> ModelBundle:
        cols = feature_columns(frame)
        clean = frame.dropna(subset=["target"]).copy()
        if len(clean) < min_rows:
            raise ValueError(f"Need {min_rows} training rows, found {len(clean)}")

        # Chronological split prevents future rows from leaking into validation.
        split = int(len(clean) * 0.80)
        train, valid = clean.iloc[:split], clean.iloc[split:]
        x_train, y_train = train[cols], train["target"].astype(int)
        x_valid, y_valid = valid[cols], valid["target"].astype(int)

        models: dict[str, object] = {
            "hgb": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingClassifier(
                    learning_rate=0.045,
                    max_iter=100,
                    max_leaf_nodes=21,
                    l2_regularization=0.8,
                    min_samples_leaf=35,
                    random_state=42,
                )),
            ]),
            "rf": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(
                    n_estimators=120,
                    max_depth=10,
                    min_samples_leaf=18,
                    max_features=0.55,
                    class_weight="balanced_subsample",
                    n_jobs=1,
                    random_state=43,
                )),
            ]),
            "linear": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", RobustScaler()),
                ("model", LogisticRegression(
                    max_iter=500,
                    C=0.35,
                    class_weight="balanced",
                    random_state=44,
                )),
            ]),
        }

        probs: dict[str, np.ndarray] = {}
        quality: dict[str, float] = {}
        for name, model in models.items():
            model.fit(x_train, y_train)
            p = self._aligned_proba(model, x_valid)
            probs[name] = p
            pred = np.argmax(p, axis=1)
            bal = balanced_accuracy_score(y_valid, pred)
            ll = log_loss(y_valid, p, labels=[0, 1, 2])
            quality[name] = max(0.05, bal / max(ll, 0.15))

        weights_arr = np.array(list(quality.values()), dtype=float)
        weights_arr /= weights_arr.sum()
        model_weights = dict(zip(quality.keys(), weights_arr.tolist()))
        ensemble = sum(probs[name] * model_weights[name] for name in models)
        pred = np.argmax(ensemble, axis=1)
        bal = float(balanced_accuracy_score(y_valid, pred))
        ll = float(log_loss(y_valid, ensemble, labels=[0, 1, 2]))
        up_precision = float(precision_score(y_valid, pred, labels=[2], average="micro", zero_division=0))
        down_precision = float(precision_score(y_valid, pred, labels=[0], average="micro", zero_division=0))
        version_raw = f"{symbol}|{timeframe}|{len(clean)}|{datetime.now(timezone.utc).isoformat()}"
        version = hashlib.sha1(version_raw.encode()).hexdigest()[:12]
        metrics = ModelMetrics(symbol, timeframe, len(clean), bal, ll, up_precision, down_precision, datetime.now(timezone.utc), version)

        # Refit on all known historical rows after validation metrics are frozen.
        for model in models.values():
            model.fit(clean[cols], clean["target"].astype(int))

        bundle = ModelBundle(cols, models, model_weights, metrics, len(clean))
        self.bundles[(symbol, timeframe)] = bundle
        joblib.dump(bundle, self._path(symbol, timeframe))
        log.info("Trained %s %s model=%s balanced_accuracy=%.3f log_loss=%.3f", symbol, timeframe, version, bal, ll)
        return bundle

    @staticmethod
    def _aligned_proba(model: object, x: pd.DataFrame) -> np.ndarray:
        raw = model.predict_proba(x)
        classes = model.classes_ if hasattr(model, "classes_") else model.named_steps["model"].classes_
        out = np.zeros((len(x), 3), dtype=float)
        for idx, cls in enumerate(classes):
            out[:, int(cls)] = raw[:, idx]
        out += 1e-9
        out /= out.sum(axis=1, keepdims=True)
        return out

    def predict(self, bundle: ModelBundle, row: pd.DataFrame) -> tuple[np.ndarray, dict[str, list[float]]]:
        per_model: dict[str, list[float]] = {}
        ensemble = np.zeros(3, dtype=float)
        x = row[bundle.features]
        for name, model in bundle.models.items():
            p = self._aligned_proba(model, x)[0]
            per_model[name] = p.tolist()
            ensemble += p * bundle.model_weights[name]
        ensemble /= ensemble.sum()
        return ensemble, per_model
