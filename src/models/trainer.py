"""
Model trainer: XGBoost + isotonic calibration + Platt scaling.
Trains daily, evaluates on hold-out set, persists best model.
"""

import os
import json
import logging
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

try:
    import mlflow
    import mlflow.tracking
    import mlflow.sklearn
    _MLFLOW_AVAILABLE = True
except ImportError:
    _MLFLOW_AVAILABLE = False

import psycopg2
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score, log_loss, roc_auc_score,
    brier_score_loss, precision_recall_fscore_support
)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False
    log.warning("LightGBM not installed — ensemble disabled, using XGBoost only")

log = logging.getLogger(__name__)

DB_URL = os.getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")
MODEL_DIR = Path("/app/data/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "file:///app/data/mlflow")
MAX_RUNS_PER_SPORT  = 10   # MLflow runs kept per experiment
MAX_MODEL_FILES     = 5    # dated .pkl files kept per sport (+ _latest.pkl always kept)

MIN_SAMPLES = {
    "soccer":   200,
    "tennis":   500,
    "cs2":      300,
    "cricket":  300,
    "cs2_maps": 500,
    "golf":     200,
}

# Per-league model names (sport key → model save name)
LEAGUE_MODEL_NAMES = {
    "soccer_epl":                          "soccer_epl",
    "soccer_spain_la_liga":                "soccer_spain_la_liga",
    "soccer_germany_bundesliga":           "soccer_germany_bundesliga",
    "soccer_italy_serie_a":                "soccer_italy_serie_a",
    "soccer_france_ligue_one":             "soccer_france_ligue_one",
    # New leagues — use combined model as fallback (MIN_LEAGUE_SAMPLES applies)
    "soccer_championship":                 "soccer_championship",
    "soccer_netherlands_eredivisie":       "soccer_netherlands_eredivisie",
    "soccer_portugal_primeira_liga":       "soccer_portugal_primeira_liga",
    "soccer_belgium_first_division_a":     "soccer_belgium_first_division_a",
    "soccer_scotland_premiership":         "soccer_scotland_premiership",
    "soccer_germany_bundesliga2":          "soccer_germany_bundesliga2",
    "soccer_turkey_super_lig":             "soccer_turkey_super_lig",
    "soccer_greece_super_league":          "soccer_greece_super_league",
    "soccer_england_league_one":           "soccer_england_league_one",
    "soccer_italy_serie_b":                "soccer_italy_serie_b",
}
MIN_LEAGUE_SAMPLES = 300
TIME_DECAY_RATE = 0.3   # exp(-rate * age_years): 3yrs old ≈ 40% weight, 5yrs ≈ 22%


def get_db():
    return psycopg2.connect(DB_URL)


# ── MLflow helpers ─────────────────────────────────────────────────────────────

def _cleanup_model_files(sport: str):
    """Keep only the last MAX_MODEL_FILES dated .pkl files per sport."""
    dated = sorted(MODEL_DIR.glob(f"{sport}_model_????????_????.pkl"),
                   key=lambda f: f.stat().st_mtime)
    for f in dated[:-MAX_MODEL_FILES]:
        try:
            f.unlink()
            log.info(f"Removed old model file: {f.name}")
        except OSError:
            pass


def _cleanup_mlflow_runs(experiment_name: str):
    """Delete oldest runs, keeping only MAX_RUNS_PER_SPORT per experiment."""
    if not _MLFLOW_AVAILABLE:
        return
    try:
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_URI)
        exp = client.get_experiment_by_name(experiment_name)
        if exp is None:
            return
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["start_time DESC"],
        )
        for run in runs[MAX_RUNS_PER_SPORT:]:
            client.delete_run(run.info.run_id)
            log.debug(f"Deleted MLflow run {run.info.run_id[:8]} for {experiment_name}")
    except Exception as e:
        log.warning(f"MLflow cleanup failed for {experiment_name}: {e}")


def _register_and_promote(sport: str, model_uri: str, run_id: str, test_auc: float,
                          has_lgbm: bool = False):
    """Register model version and promote to @champion if test AUC improved."""
    try:
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_URI)
        model_name = f"betting_{sport}"

        # Ensure registered model exists
        try:
            client.create_registered_model(
                model_name,
                description=f"XGBoost{'+ LightGBM ensemble' if has_lgbm else ''} betting model for {sport}",
            )
        except Exception:
            pass  # already exists

        # Register this run's sklearn model artifact
        mv = mlflow.register_model(model_uri, model_name)
        new_ver = int(mv.version)

        client.update_model_version(
            name=model_name,
            version=new_ver,
            description=f"test_auc={test_auc:.4f} | {'xgb+lgbm ensemble' if has_lgbm else 'xgb'} | run={run_id[:8]}",
        )

        # Get current champion AUC
        try:
            champ_mv = client.get_model_version_by_alias(model_name, "champion")
            champ_run = client.get_run(champ_mv.run_id)
            champ_auc = champ_run.data.metrics.get("test_auc", 0.0)
        except Exception:
            champ_auc = -1.0  # no champion yet

        if test_auc > champ_auc:
            client.set_registered_model_alias(model_name, "champion", new_ver)
            client.set_tag(run_id, "champion", "yes")
            log.info(
                f"[{sport}] New champion: v{new_ver} AUC={test_auc:.4f}"
                + (f" (was {champ_auc:.4f})" if champ_auc >= 0 else " (first)")
            )
        else:
            client.set_registered_model_alias(model_name, "challenger", new_ver)
            client.set_tag(run_id, "champion", "no")
            log.info(
                f"[{sport}] Challenger: v{new_ver} AUC={test_auc:.4f} "
                f"(champion={champ_auc:.4f})"
            )
    except Exception as e:
        log.warning(f"[{sport}] Registry/promotion failed (non-fatal): {e}")


def _log_to_mlflow(sport: str, model: "BettingModel",
                   train_metrics: dict, val_metrics: dict, test_metrics: dict):
    """Log training run to MLflow with registry + champion promotion."""
    if not _MLFLOW_AVAILABLE:
        return
    try:
        import numpy as np
        import mlflow.sklearn
        from mlflow.models.signature import infer_signature

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(sport)
        has_lgbm = model.lgbm_calibrated is not None
        run_id = None
        model_uri = None

        with mlflow.start_run(run_name=model.version) as active_run:
            run_id = active_run.info.run_id

            # ── Parameters ──────────────────────────────────────────────────
            xgb_p = model.model.get_params() if model.model else {}
            mlflow.log_params({
                "sport":             sport,
                "n_classes":         model.n_classes,
                "n_features":        len(model.feature_cols),
                "train_samples":     train_metrics["n_samples"],
                "val_samples":       val_metrics["n_samples"],
                "test_samples":      test_metrics["n_samples"],
                "n_estimators":      xgb_p.get("n_estimators", 300),
                "max_depth":         xgb_p.get("max_depth", 5),
                "learning_rate":     xgb_p.get("learning_rate", 0.05),
                "subsample":         xgb_p.get("subsample", 0.8),
                "colsample_bytree":  xgb_p.get("colsample_bytree", 0.8),
                "ensemble":          "xgb+lgbm" if has_lgbm else "xgb",
            })

            # ── Metrics per split ────────────────────────────────────────────
            for split, m in [("train", train_metrics),
                              ("val",   val_metrics),
                              ("test",  test_metrics)]:
                mlflow.log_metrics({
                    f"{split}_accuracy":  round(m["accuracy"], 4),
                    f"{split}_auc":       round(m["roc_auc"], 4),
                    f"{split}_logloss":   round(m["logloss"], 4),
                    f"{split}_cal_error": round(m["calibration_error"], 4),
                    f"{split}_brier":     round(m["brier_score"], 4),
                })

            # ── Feature importance ───────────────────────────────────────────
            fi = model.feature_importance()
            for feat, imp in list(fi.items())[:20]:
                safe_key = "fi_" + feat.replace(".", "_")[:48]
                mlflow.log_metric(safe_key, round(float(imp), 6))
            fi_path = MODEL_DIR / f"{sport}_fi_{model.version}.json"
            fi_path.write_text(json.dumps(fi, indent=2))
            mlflow.log_artifact(str(fi_path), artifact_path="feature_importance")
            fi_path.unlink(missing_ok=True)

            # ── Raw pkl artifact (for rollback / offline use) ────────────────
            model_path = MODEL_DIR / f"{sport}_model_{model.version}.pkl"
            if model_path.exists():
                mlflow.log_artifact(str(model_path), artifact_path="pkl")

            # ── sklearn model with signature (enables Model Registry) ────────
            if model.calibrated is not None:
                try:
                    X_dummy = pd.DataFrame(
                        np.zeros((2, len(model.feature_cols))),
                        columns=model.feature_cols,
                    )
                    y_dummy = model.calibrated.predict_proba(X_dummy)
                    sig = infer_signature(X_dummy, y_dummy)
                    # MLflow 3.x defaults to skops serialization, which rejects the
                    # XGBoost/LightGBM calibrated ensemble as "untrusted types".
                    # Force cloudpickle so the model logs and can be registered.
                    _model_info = mlflow.sklearn.log_model(
                        model.calibrated,
                        name="sklearn_model",
                        serialization_format="cloudpickle",
                        signature=sig,
                        input_example=X_dummy.iloc[:1],
                    )
                    model_uri = _model_info.model_uri
                except Exception as e:
                    log.warning(f"[{sport}] sklearn model log failed — skipping registry: {e}")
                    run_id = None  # can't register without it

            # ── Tags ─────────────────────────────────────────────────────────
            mlflow.set_tags({
                "sport":      sport,
                "version":    model.version,
                "model_type": "xgb+lgbm_calibrated" if has_lgbm else "xgb_calibrated",
                "champion":   "pending",
            })

        # ── Registry + champion promotion (outside run context) ──────────────
        if run_id and model_uri:
            test_auc = test_metrics.get("roc_auc", 0.0)
            _register_and_promote(sport, model_uri, run_id, test_auc, has_lgbm)

        _cleanup_mlflow_runs(sport)
        log.info(f"[{sport}] MLflow run logged to {MLFLOW_URI}")
    except Exception as e:
        log.warning(f"[{sport}] MLflow logging failed (non-fatal): {e}")


# ── XGBoost Model Wrapper ──────────────────────────────────────────────────────

class BettingModel:
    """Calibrated XGBoost model for sports outcome prediction."""

    # Ensure correct module path for pickling even when run as __main__
    __module__ = "src.models.trainer"

    def __init__(self, sport: str, n_classes: int = 2):
        self.sport = sport
        self.n_classes = n_classes
        self.model = None
        self.calibrated = None
        self.lgbm_model = None
        self.lgbm_calibrated = None
        self.feature_cols = []
        self.version = datetime.now().strftime("%Y%m%d_%H%M")

    def _xgb_params(self):
        base = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 5,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "eval_metric": "mlogloss" if self.n_classes > 2 else "logloss",
            "early_stopping_rounds": 30,
        }
        if self.n_classes > 2:
            base["objective"] = "multi:softprob"
            base["num_class"] = self.n_classes
        else:
            base["objective"] = "binary:logistic"
        return base

    def _lgbm_params(self):
        base = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 5,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "verbose": -1,
        }
        if self.n_classes > 2:
            base["objective"] = "multiclass"
            base["num_class"] = self.n_classes
        else:
            base["objective"] = "binary"
        return base

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame = None, y_val: pd.Series = None,
            sample_weight: np.ndarray = None, val_weight: np.ndarray = None):
        """
        Train on X_train/y_train; calibrate on X_val/y_val.
        If val not provided, reserves the last 15% of X_train internally.
        sample_weight: time-decay weights for training set.
        val_weight: time-decay weights for calibration set.
        """
        self.feature_cols = list(X_train.columns)

        if X_val is None:
            split = int(len(X_train) * 0.85)
            X_val = X_train.iloc[split:]
            y_val = y_train.iloc[split:]
            X_train = X_train.iloc[:split]
            y_train = y_train.iloc[:split]
            if sample_weight is not None:
                val_weight    = sample_weight[split:]
                sample_weight = sample_weight[:split]

        self.model = xgb.XGBClassifier(**self._xgb_params())
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            sample_weight=sample_weight,
            verbose=False,
        )

        # Calibrate on validation set.
        # Binary sports (tennis/CS2) use augmented 50/50 val sets — isotonic
        # calibration collapses to a step function on balanced data. Sigmoid
        # (Platt scaling) preserves continuous probabilities for binary models.
        # Soccer O/U is binary but uses isotonic since the val set is unaugmented.
        _augmented_binary = self.n_classes == 2 and self.sport not in (
            "soccer_ou_backtest_6m", "soccer_ou",
            "soccer_btts", "soccer_btts_backtest_6m",
        )
        cal_method = "sigmoid" if _augmented_binary else "isotonic"
        self.calibrated = CalibratedClassifierCV(
            self.model, cv="prefit", method=cal_method
        )
        # Sigmoid calibration requires float32 sample weights
        cal_weight = val_weight.astype(np.float32) if val_weight is not None and cal_method == "sigmoid" else val_weight
        self.calibrated.fit(X_val, y_val, sample_weight=cal_weight)

        # Train LightGBM as ensemble partner
        if _LGBM_AVAILABLE:
            try:
                self.lgbm_model = lgb.LGBMClassifier(**self._lgbm_params())
                # LightGBM C extension requires C-contiguous float64 arrays
                X_train_64 = np.ascontiguousarray(X_train.values, dtype=np.float64)
                X_val_64 = np.ascontiguousarray(X_val.values, dtype=np.float64)
                sw_64 = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
                self.lgbm_model.fit(
                    X_train_64, y_train,
                    eval_set=[(X_val_64, y_val)],
                    callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
                    sample_weight=sw_64,
                )
                self.lgbm_calibrated = CalibratedClassifierCV(
                    self.lgbm_model, cv="prefit", method=cal_method
                )
                cw_64 = np.asarray(cal_weight, dtype=np.float64) if cal_weight is not None else None
                self.lgbm_calibrated.fit(X_val_64, y_val, sample_weight=cw_64)
                log.info(f"[{self.sport}] LightGBM ensemble trained")
            except Exception as e:
                log.warning(f"[{self.sport}] LightGBM training failed, using XGBoost only: {e}")
                self.lgbm_model = None
                self.lgbm_calibrated = None

        log.info(f"[{self.sport}] Model trained on {len(X_train)} | calibrated on {len(X_val)} samples")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.calibrated is None:
            raise RuntimeError("Model not trained")
        xgb_proba = self.calibrated.predict_proba(X[self.feature_cols])
        if self.lgbm_calibrated is not None:
            lgbm_proba = self.lgbm_calibrated.predict_proba(np.ascontiguousarray(X[self.feature_cols].values, dtype=np.float64))
            return (xgb_proba + lgbm_proba) / 2.0
        return xgb_proba

    def feature_importance(self) -> dict:
        if self.model is None:
            return {}
        imp = self.model.feature_importances_
        return dict(sorted(
            zip(self.feature_cols, imp.tolist()),
            key=lambda x: x[1], reverse=True
        ))

    def save(self, path: Optional[Path] = None):
        path = path or MODEL_DIR / f"{self.sport}_model_{self.version}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        # Also save as 'latest'
        latest = MODEL_DIR / f"{self.sport}_latest.pkl"
        with open(latest, "wb") as f:
            pickle.dump(self, f)
        log.info(f"Model saved to {path}")
        return path

    @classmethod
    def load(cls, sport: str) -> Optional["BettingModel"]:
        # Inference always loads from pkl (full BettingModel with feature_cols intact).
        # MLflow registry is used for tracking/promotion only, not for serving.
        path = MODEL_DIR / f"{sport}_latest.pkl"
        if not path.exists():
            log.warning(f"No model found for {sport}")
            return None

        class _FixUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                # Models saved when trainer ran as __main__ need module remapping
                if name == "BettingModel" and module in ("__main__", "src.scheduler"):
                    module = "src.models.trainer"
                return super().find_class(module, name)

        with open(path, "rb") as f:
            return _FixUnpickler(f).load()


# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate_model(model: BettingModel, X: pd.DataFrame, y: pd.Series, sport: str) -> dict:
    proba = model.predict_proba(X)
    preds = np.argmax(proba, axis=1)

    acc = accuracy_score(y, preds)
    ll = log_loss(y, proba)

    # ROC AUC: binary or ovr
    if model.n_classes == 2:
        auc = roc_auc_score(y, proba[:, 1])
        bs = brier_score_loss(y, proba[:, 1])
    else:
        auc = roc_auc_score(y, proba, multi_class="ovr", average="weighted")
        bs = np.mean([brier_score_loss((y == c).astype(int), proba[:, c])
                      for c in range(model.n_classes)])

    # Calibration error
    if model.n_classes == 2:
        frac_pos, mean_pred = calibration_curve(y, proba[:, 1], n_bins=10)
        cal_score = float(np.mean(np.abs(frac_pos - mean_pred)))
    else:
        # Multiclass ECE: average per-class calibration error (one-vs-rest)
        cal_scores = []
        for cls in range(model.n_classes):
            binary_y = (y == cls).astype(int)
            if binary_y.sum() < 5:
                continue
            try:
                fp, mp = calibration_curve(binary_y, proba[:, cls], n_bins=10)
                cal_scores.append(float(np.mean(np.abs(fp - mp))))
            except ValueError:
                pass
        cal_score = float(np.mean(cal_scores)) if cal_scores else 0.0

    # Per-class precision / recall / F1
    labels = list(range(model.n_classes))
    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y, preds, labels=labels, zero_division=0
    )
    if model.n_classes == 3:
        cls_names = {0: "away", 1: "draw", 2: "home"}
    else:
        cls_names = {0: "lose", 1: "win"}
    per_class = {
        cls_names.get(i, str(i)): {
            "precision": round(float(prec_arr[i]), 4),
            "recall":    round(float(rec_arr[i]),  4),
            "f1":        round(float(f1_arr[i]),   4),
            "support":   int(sup_arr[i]),
        }
        for i in labels
    }

    # Calibration bins: predicted confidence bucket vs actual accuracy
    max_conf = np.max(proba, axis=1)
    conf_bins = {}
    _bins = [(0.40, 0.50, "40-50%"), (0.50, 0.55, "50-55%"),
             (0.55, 0.60, "55-60%"), (0.60, 0.65, "60-65%"),
             (0.65, 0.70, "65-70%"), (0.70, 0.80, "70-80%"),
             (0.80, 1.01, "80%+")]
    for lo, hi, label in _bins:
        mask = (max_conf >= lo) & (max_conf < hi)
        n = int(mask.sum())
        if n > 0:
            correct = int((preds[mask] == np.asarray(y)[mask]).sum())
            conf_bins[label] = {
                "n":        n,
                "accuracy": round(correct / n, 4),
                "avg_conf": round(float(max_conf[mask].mean()), 4),
            }

    # High-confidence summary: accuracy when model is ≥65% confident
    hc_mask = max_conf >= 0.65
    hc_acc = float((preds[hc_mask] == np.asarray(y)[hc_mask]).mean()) if hc_mask.sum() > 0 else None

    metrics = {
        "accuracy":          float(acc),
        "logloss":           float(ll),
        "roc_auc":           float(auc),
        "brier_score":       float(bs),
        "calibration_error": float(cal_score),
        "n_samples":         len(X),
        "per_class":         per_class,
        "conf_bins":         conf_bins,
        "hc_accuracy":       round(hc_acc, 4) if hc_acc is not None else None,
        "hc_n":              int(hc_mask.sum()),
    }
    log.info(f"[{sport}] Eval: acc={acc:.3f} auc={auc:.3f} ll={ll:.4f} cal={cal_score:.4f}")
    return metrics


def log_model_run(sport: str, model: BettingModel,
                   train_metrics: dict, val_metrics: dict, test_metrics: dict):
    conn = get_db()
    cur = conn.cursor()

    # Add split_metrics column if it doesn't exist yet (idempotent migration)
    cur.execute("""
        ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS split_metrics JSONB
    """)

    # Primary metrics columns reflect the held-out test set
    cur.execute("""
        INSERT INTO model_runs (sport, model_type, version, accuracy, logloss, roc_auc,
                                calibration_score, training_samples, feature_importance,
                                split_metrics)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        sport, "xgboost_calibrated", model.version,
        test_metrics["accuracy"], test_metrics["logloss"], test_metrics["roc_auc"],
        test_metrics["calibration_error"], train_metrics["n_samples"],
        json.dumps(model.feature_importance()),
        json.dumps({"train": train_metrics, "val": val_metrics, "test": test_metrics}),
    ))
    conn.commit()
    cur.close()
    conn.close()

    log.info(
        f"[{sport}] train acc={train_metrics['accuracy']:.3f} "
        f"val acc={val_metrics['accuracy']:.3f} "
        f"test acc={test_metrics['accuracy']:.3f} "
        f"test auc={test_metrics['roc_auc']:.3f}"
    )

    # MLflow + file cleanup (non-blocking)
    _log_to_mlflow(sport, model, train_metrics, val_metrics, test_metrics)
    _cleanup_model_files(sport)


# ── Soccer Training ─────────────────────────────────────────────────────────────

def _time_decay_weights(match_dates: pd.Series) -> np.ndarray:
    """Exponential time-decay weights so recent matches count more."""
    now = pd.Timestamp.now(tz="UTC")
    dates = pd.to_datetime(match_dates, utc=True)
    age_years = (now - dates).dt.days / 365.25
    return np.exp(-TIME_DECAY_RATE * age_years.values)


def _class_balance_weights(y: pd.Series) -> np.ndarray:
    """Per-sample weights that balance class frequencies (inverse frequency)."""
    counts = y.value_counts()
    n_total = len(y)
    n_classes = len(counts)
    class_weight = {cls: n_total / (n_classes * cnt) for cls, cnt in counts.items()}
    return y.map(class_weight).values


def train_soccer():
    from src.models.features import load_soccer_df, build_soccer_features

    log.info("Training soccer model...")
    df = load_soccer_df()
    if len(df) < MIN_SAMPLES["soccer"]:
        log.warning(f"Soccer: only {len(df)} samples, need {MIN_SAMPLES['soccer']}. Skipping.")
        return None

    features = build_soccer_features(df)
    _OPTIONAL_SOCCER = {
        "match_id", "match_date",
        "home_shots_on_target", "away_shots_on_target",
        # Derived from optional FDUK columns — zero-filled when absent
        "home_avg_shots", "away_avg_shots", "shot_ratio",
        "home_avg_corners", "away_avg_corners", "corner_diff",
        "home_avg_yellow", "away_avg_yellow", "home_avg_red", "away_avg_red",
        "h2h_avg_total_shots", "h2h_avg_corner_diff", "h2h_avg_cards",
    }
    features = features.dropna(subset=[c for c in features.columns
                                       if c not in _OPTIONAL_SOCCER])

    NON_FEATURE = {"target", "match_id", "match_date"}
    FEATURE_COLS = [c for c in features.columns if c not in NON_FEATURE]
    X = features[FEATURE_COLS]
    y = features["target"]  # 0=away, 1=draw, 2=home

    # Time-decay weights (over full dataset before splitting)
    weights = _time_decay_weights(features["match_date"])

    # Chronological 60/20/20 split: train → val (calibration) → test (held out)
    n = len(X)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)
    X_train, y_train = X.iloc[:train_end],        y.iloc[:train_end]
    X_val,   y_val   = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test,  y_test  = X.iloc[val_end:],          y.iloc[val_end:]
    # Combine time-decay with class-balance (draw class is ~25% but model ignores it without balance)
    cb_train = _class_balance_weights(y_train)
    cb_val   = _class_balance_weights(y_val)
    w_train = weights[:train_end] * cb_train
    w_val   = weights[train_end:val_end] * cb_val

    log.info(f"[soccer] split: train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    model = BettingModel(sport="soccer", n_classes=3)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val)

    train_metrics = evaluate_model(model, X_train, y_train, "soccer-train")
    val_metrics   = evaluate_model(model, X_val,   y_val,   "soccer-val")
    test_metrics  = evaluate_model(model, X_test,  y_test,  "soccer-test")

    model.save()
    log_model_run("soccer", model, train_metrics, val_metrics, test_metrics)

    # ── Per-league models ──────────────────────────────────────────────────
    # df has 'league' column; features has 'match_id' — join via match_id
    id_to_league = df.set_index("match_id")["league"].to_dict()
    features["_league"] = features["match_id"].map(id_to_league)

    league_results = {}
    for league_key, model_name in LEAGUE_MODEL_NAMES.items():
        lf = features[features["_league"] == league_key].reset_index(drop=True)
        if len(lf) < MIN_LEAGUE_SAMPLES:
            log.info(f"[{league_key}] {len(lf)} samples < {MIN_LEAGUE_SAMPLES} — skipping")
            continue

        lX = lf[FEATURE_COLS]
        ly = lf["target"]
        lw = _time_decay_weights(lf["match_date"])

        ln = len(lX)
        lte, lve = int(ln * 0.60), int(ln * 0.80)
        lX_tr, ly_tr = lX.iloc[:lte],       ly.iloc[:lte]
        lX_vl, ly_vl = lX.iloc[lte:lve],    ly.iloc[lte:lve]
        lX_ts, ly_ts = lX.iloc[lve:],       ly.iloc[lve:]
        lw_tr = lw[:lte] * _class_balance_weights(ly_tr)
        lw_vl = lw[lte:lve] * _class_balance_weights(ly_vl)

        lm = BettingModel(sport=model_name, n_classes=3)
        lm.fit(lX_tr, ly_tr, lX_vl, ly_vl,
               sample_weight=lw_tr, val_weight=lw_vl)

        lm_tr = evaluate_model(lm, lX_tr, ly_tr, f"{model_name}-train")
        lm_vl = evaluate_model(lm, lX_vl, ly_vl, f"{model_name}-val")
        lm_ts = evaluate_model(lm, lX_ts, ly_ts, f"{model_name}-test")
        lm.save()
        log_model_run(model_name, lm, lm_tr, lm_vl, lm_ts)
        league_results[model_name] = lm_ts
        log.info(f"[{model_name}] test acc={lm_ts['accuracy']:.3f} auc={lm_ts['roc_auc']:.3f}")

    features.drop(columns=["_league"], inplace=True)
    return model, {"train": train_metrics, "val": val_metrics, "test": test_metrics}


# ── Tennis Training ─────────────────────────────────────────────────────────────

def _augment_tennis_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    ATP data always has the winner as player1, so target is always 1.
    Augment by adding a flipped copy (p1/p2 swapped, target=0) so the
    classifier has both positive and negative examples.
    """
    SWAP_PAIRS = [
        ("p1_elo",            "p2_elo"),
        ("p1_surf_elo",       "p2_surf_elo"),
        ("p1_winrate",        "p2_winrate"),
        ("p1_surface_winrate","p2_surface_winrate"),
        ("p1_sets_won_avg",   "p2_sets_won_avg"),
        ("p1_streak",         "p2_streak"),
        ("p1_rank_norm",      "p2_rank_norm"),
    ]
    NEGATE = ["elo_diff", "surf_elo_diff", "winrate_diff", "surf_winrate_diff", "rank_norm_diff"]
    FLIP   = ["p1_overall_elo_prob", "p1_surface_elo_prob", "p1_h2h_winrate"]

    flipped = df.copy()
    for col_a, col_b in SWAP_PAIRS:
        if col_a in flipped.columns and col_b in flipped.columns:
            flipped[col_a], flipped[col_b] = df[col_b].copy(), df[col_a].copy()
    for col in NEGATE:
        if col in flipped.columns:
            flipped[col] = -df[col]
    for col in FLIP:
        if col in flipped.columns:
            flipped[col] = 1.0 - df[col]
    # p1_sets_lost_avg becomes p2_sets_lost_avg concept — but we only track p1 side
    if "p1_sets_lost_avg" in flipped.columns and "p2_sets_won_avg" in df.columns:
        flipped["p1_sets_lost_avg"] = df["p2_sets_won_avg"]
    flipped["target"] = 0

    combined = pd.concat([df, flipped], ignore_index=True)
    return combined.sample(frac=1, random_state=42).reset_index(drop=True)


def train_tennis():
    from src.models.features import load_tennis_df, build_tennis_features

    log.info("Training tennis model...")
    df = load_tennis_df()
    if len(df) < MIN_SAMPLES["tennis"]:
        log.warning(f"Tennis: only {len(df)} samples, need {MIN_SAMPLES['tennis']}. Skipping.")
        return None

    features = build_tennis_features(df)
    features = features.dropna(subset=[c for c in features.columns
                                        if c not in ["match_id", "match_date"]])

    # ATP data always has winner=player1, so target is always 1.
    # Do the 60/20/20 time split FIRST on the original ordered data,
    # then augment each split independently to avoid leakage.
    NON_FEAT     = {"target", "match_id", "match_date"}
    FEATURE_COLS = [c for c in features.columns if c not in NON_FEAT]
    n = len(features)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)

    def split_augment(subset):
        """Full 2× augmentation for train/val — model needs both classes."""
        augmented = _augment_tennis_features(subset)
        return augmented[FEATURE_COLS], augmented["target"]

    def split_half_augment(subset, seed=99):
        """
        Test set: each match appears ONCE, randomly p1=winner or p1=loser.
        Avoids inflated metrics from giving the model both sides of every match.
        Real-world accuracy: how often does the model pick the right player?
        """
        rng = np.random.RandomState(seed)
        n = len(subset)
        keep_original = rng.random(n) < 0.5

        orig_part  = subset[keep_original].copy()         # target stays 1
        flip_input = subset[~keep_original].copy()
        flipped    = _augment_tennis_features(flip_input)
        flip_part  = flipped[flipped["target"] == 0]      # only the flipped version

        combined = pd.concat([orig_part, flip_part], ignore_index=True)
        combined  = combined.sample(frac=1, random_state=seed).reset_index(drop=True)
        return combined[FEATURE_COLS], combined["target"]

    def split_augment_weighted(subset):
        """Attach decay weights as column before augmenting so they shuffle together."""
        sub = subset.copy()
        sub["_w"] = _time_decay_weights(sub["match_date"])
        aug = _augment_tennis_features(sub)
        return aug[FEATURE_COLS], aug["target"], aug["_w"].values

    X_train, y_train, w_train = split_augment_weighted(features.iloc[:train_end])
    X_val,   y_val,   w_val   = split_augment_weighted(features.iloc[train_end:val_end])
    X_test,  y_test            = split_half_augment(features.iloc[val_end:])  # realistic test

    log.info(
        f"[tennis] train={len(X_train)} (2×aug) | "
        f"val={len(X_val)} (2×aug) | "
        f"test={len(X_test)} (1×random-half — realistic)"
    )

    model = BettingModel(sport="tennis", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val)

    train_metrics = evaluate_model(model, X_train, y_train, "tennis-train")
    val_metrics   = evaluate_model(model, X_val,   y_val,   "tennis-val")
    test_metrics  = evaluate_model(model, X_test,  y_test,  "tennis-test")

    model.save()
    log_model_run("tennis", model, train_metrics, val_metrics, test_metrics)

    return model, {"train": train_metrics, "val": val_metrics, "test": test_metrics}


# ── CS2 Training ─────────────────────────────────────────────────────────────────

def _augment_cs2_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    CS2 data from HLTV: player1 is always the winner (target=1).
    Augment with a symmetric flipped copy (target=0) so the model learns both sides.
    Mirrors tennis augmentation but with CS2-specific feature names.
    """
    SWAP_PAIRS = [
        ("t1_elo",         "t2_elo"),
        ("t1_winrate",     "t2_winrate"),
        ("t1_recent_form", "t2_recent_form"),
        ("t1_streak",      "t2_streak"),
    ]
    NEGATE = ["elo_diff", "winrate_diff", "recent_form_diff", "streak_diff"]
    FLIP   = ["elo_win_prob", "t1_h2h_winrate"]

    flipped = df.copy()
    for col_a, col_b in SWAP_PAIRS:
        if col_a in flipped.columns and col_b in flipped.columns:
            flipped[col_a], flipped[col_b] = df[col_b].copy(), df[col_a].copy()
    for col in NEGATE:
        if col in flipped.columns:
            flipped[col] = -df[col]
    for col in FLIP:
        if col in flipped.columns:
            flipped[col] = 1.0 - df[col]
    flipped["target"] = 0

    combined = pd.concat([df, flipped], ignore_index=True)
    return combined.sample(frac=1, random_state=42).reset_index(drop=True)


def train_cs2():
    from src.models.features import load_cs2_df, build_cs2_features

    log.info("Training CS2 model...")
    df = load_cs2_df()
    if len(df) < MIN_SAMPLES.get("cs2", 300):
        log.warning(f"CS2: only {len(df)} samples, need {MIN_SAMPLES.get('cs2', 300)}. Skipping.")
        return None

    features = build_cs2_features(df)
    features = features.dropna(subset=[c for c in features.columns
                                       if c not in ["match_id", "match_date"]])

    NON_FEAT     = {"target", "match_id", "match_date"}
    FEATURE_COLS = [c for c in features.columns if c not in NON_FEAT]

    n = len(features)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)

    def _aug(subset):
        aug = _augment_cs2_features(subset)
        return aug[FEATURE_COLS], aug["target"]

    def _half_aug(subset, seed=99):
        rng = np.random.RandomState(seed)
        keep = rng.random(len(subset)) < 0.5
        orig   = subset[keep].copy()
        flipped = _augment_cs2_features(subset[~keep].copy())
        flip_part = flipped[flipped["target"] == 0]
        combined = pd.concat([orig, flip_part], ignore_index=True)
        return combined[FEATURE_COLS], combined["target"]

    def _aug_weighted(subset):
        """Attach decay weights as column before augmenting so they shuffle together."""
        sub = subset.copy()
        sub["_w"] = _time_decay_weights(sub["match_date"])
        aug = _augment_cs2_features(sub)
        return aug[FEATURE_COLS], aug["target"], aug["_w"].values

    X_train, y_train, w_train = _aug_weighted(features.iloc[:train_end])
    X_val,   y_val,   w_val   = _aug_weighted(features.iloc[train_end:val_end])
    X_test,  y_test            = _half_aug(features.iloc[val_end:])

    log.info(f"[cs2] train={len(X_train)} (2×aug) | val={len(X_val)} (2×aug) | test={len(X_test)} (half)")

    model = BettingModel(sport="cs2", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val)

    train_metrics = evaluate_model(model, X_train, y_train, "cs2-train")
    val_metrics   = evaluate_model(model, X_val,   y_val,   "cs2-val")
    test_metrics  = evaluate_model(model, X_test,  y_test,  "cs2-test")

    model.save()
    log_model_run("cs2", model, train_metrics, val_metrics, test_metrics)

    log.info(
        f"[cs2] FINAL METRICS — "
        f"train acc={train_metrics['accuracy']:.3f} | "
        f"val  acc={val_metrics['accuracy']:.3f}  auc={val_metrics['roc_auc']:.3f} | "
        f"test acc={test_metrics['accuracy']:.3f} auc={test_metrics['roc_auc']:.3f}"
    )
    return model, {"train": train_metrics, "val": val_metrics, "test": test_metrics}


def train_btts():
    """Train BTTS (Both Teams To Score) binary model using soccer match data."""
    from src.models.features import load_soccer_df, build_btts_features

    log.info("Training BTTS model...")
    df = load_soccer_df()
    if len(df) < MIN_SAMPLES["soccer"]:
        log.warning(f"BTTS: only {len(df)} samples, need {MIN_SAMPLES['soccer']}. Skipping.")
        return None

    features = build_btts_features(df)
    NON_FEATURE = {"target", "match_id", "match_date"}
    FEATURE_COLS = [c for c in features.columns if c not in NON_FEATURE]
    features = features.dropna(subset=FEATURE_COLS)

    X = features[FEATURE_COLS]
    y = features["target"]  # 1=BTTS, 0=not BTTS

    weights = _time_decay_weights(features["match_date"])

    n = len(X)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)

    X_train, y_train = X.iloc[:train_end],        y.iloc[:train_end]
    X_val,   y_val   = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test,  y_test  = X.iloc[val_end:],          y.iloc[val_end:]
    w_train = weights[:train_end]
    w_val   = weights[train_end:val_end]

    log.info(f"[btts] split: train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    model = BettingModel(sport="soccer_btts", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val)

    train_metrics = evaluate_model(model, X_train, y_train, "btts-train")
    val_metrics   = evaluate_model(model, X_val,   y_val,   "btts-val")
    test_metrics  = evaluate_model(model, X_test,  y_test,  "btts-test")

    model.save()
    log_model_run("soccer_btts", model, train_metrics, val_metrics, test_metrics)
    log.info(
        f"[btts] test acc={test_metrics['accuracy']:.3f} "
        f"auc={test_metrics['roc_auc']:.3f} "
        f"cal={test_metrics['calibration_error']:.4f}"
    )
    return model, {"train": train_metrics, "val": val_metrics, "test": test_metrics}


def _augment_binary_features(df: pd.DataFrame,
                              swap_pairs: list, negate: list, flip: list) -> pd.DataFrame:
    """
    Generic symmetric augmentation for binary H2H sports.
    Swaps team-pair columns, negates diff columns, flips prob columns.
    target=1 rows get mirrored as target=0.
    """
    flipped = df.copy()
    for col_a, col_b in swap_pairs:
        if col_a in flipped.columns and col_b in flipped.columns:
            flipped[col_a], flipped[col_b] = df[col_b].copy(), df[col_a].copy()
    for col in negate:
        if col in flipped.columns:
            flipped[col] = -df[col]
    for col in flip:
        if col in flipped.columns:
            flipped[col] = 1.0 - df[col]
    flipped["target"] = 0
    combined = pd.concat([df, flipped], ignore_index=True)
    return combined.sample(frac=1, random_state=42).reset_index(drop=True)


# ── Cricket Training ─────────────────────────────────────────────────────────────

def train_cricket():
    from src.models.features import load_cricket_df, build_cricket_features

    log.info("Training cricket model...")
    df = load_cricket_df()
    min_n = MIN_SAMPLES.get("cricket", 300)
    if len(df) < min_n:
        log.warning(f"Cricket: only {len(df)} samples, need {min_n}. Skipping.")
        return None

    features = build_cricket_features(df)
    features = features.dropna(subset=[c for c in features.columns
                                        if c not in ["match_id", "match_date"]])

    # Cricket target is already balanced (50/50 home/away won), no augmentation needed
    NON_FEAT     = {"target", "match_id", "match_date"}
    FEATURE_COLS = [c for c in features.columns if c not in NON_FEAT]
    n = len(features)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)

    X_train = features.iloc[:train_end][FEATURE_COLS]
    y_train = features.iloc[:train_end]["target"]
    X_val   = features.iloc[train_end:val_end][FEATURE_COLS]
    y_val   = features.iloc[train_end:val_end]["target"]
    X_test  = features.iloc[val_end:][FEATURE_COLS]
    y_test  = features.iloc[val_end:]["target"]

    w_train = _time_decay_weights(features.iloc[:train_end]["match_date"])
    w_val   = _time_decay_weights(features.iloc[train_end:val_end]["match_date"])

    log.info(f"[cricket] train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    model = BettingModel(sport="cricket", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val)

    train_m = evaluate_model(model, X_train, y_train, "cricket-train")
    val_m   = evaluate_model(model, X_val,   y_val,   "cricket-val")
    test_m  = evaluate_model(model, X_test,  y_test,  "cricket-test")

    model.save()
    log_model_run("cricket", model, train_m, val_m, test_m)
    log.info(f"[cricket] test acc={test_m['accuracy']:.3f} auc={test_m['roc_auc']:.3f}")
    return model, {"train": train_m, "val": val_m, "test": test_m}


# ── CS2 Map Training ──────────────────────────────────────────────────────────────

def train_cs2_maps():
    from src.models.features import load_cs2_map_df, build_cs2_map_features

    log.info("Training CS2 map model...")
    df = load_cs2_map_df()
    min_n = MIN_SAMPLES.get("cs2_maps", 500)
    if len(df) < min_n:
        log.warning(f"CS2 maps: only {len(df)} samples, need {min_n}. Skipping.")
        return None

    features = build_cs2_map_features(df)
    features = features.dropna(subset=[c for c in features.columns
                                        if c not in ["match_id", "match_date"]])

    NON_FEAT     = {"target", "match_id", "match_date"}
    FEATURE_COLS = [c for c in features.columns if c not in NON_FEAT]
    n = len(features)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)

    SWAP_PAIRS = [
        ("t1_elo_overall", "t2_elo_overall"),
        ("t1_elo_map",     "t2_elo_map"),
        ("t1_overall_wr",  "t2_overall_wr"),
        ("t1_map_wr",      "t2_map_wr"),
        ("t1_map_n",       "t2_map_n"),
        ("t1_avg_round_diff", "t2_avg_round_diff"),
    ]
    NEGATE = ["elo_overall_diff", "elo_map_diff", "overall_wr_diff",
              "map_wr_diff", "round_diff_diff"]
    FLIP   = ["elo_overall_prob", "elo_map_prob", "t1_h2h_overall_wr", "t1_h2h_map_wr"]

    def _aug(subset):
        sub = subset.copy()
        sub["_w"] = _time_decay_weights(sub["match_date"])
        aug = _augment_binary_features(sub, SWAP_PAIRS, NEGATE, FLIP)
        return aug[FEATURE_COLS], aug["target"], aug["_w"].values

    def _half_aug(subset, seed=99):
        rng = np.random.RandomState(seed)
        keep = rng.random(len(subset)) < 0.5
        orig    = subset[keep].copy()
        flipped = _augment_binary_features(subset[~keep].copy(), SWAP_PAIRS, NEGATE, FLIP)
        flip_part = flipped[flipped["target"] == 0]
        combined = pd.concat([orig, flip_part], ignore_index=True)
        return combined[FEATURE_COLS], combined["target"]

    X_train, y_train, w_train = _aug(features.iloc[:train_end])
    X_val,   y_val,   w_val   = _aug(features.iloc[train_end:val_end])
    X_test,  y_test            = _half_aug(features.iloc[val_end:])

    log.info(f"[cs2_maps] train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    model = BettingModel(sport="cs2_maps", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val)

    train_m = evaluate_model(model, X_train, y_train, "cs2_maps-train")
    val_m   = evaluate_model(model, X_val,   y_val,   "cs2_maps-val")
    test_m  = evaluate_model(model, X_test,  y_test,  "cs2_maps-test")

    model.save()
    log_model_run("cs2_maps", model, train_m, val_m, test_m)
    log.info(f"[cs2_maps] test acc={test_m['accuracy']:.3f} auc={test_m['roc_auc']:.3f}")
    return model, {"train": train_m, "val": val_m, "test": test_m}


# ── Golf Training ─────────────────────────────────────────────────────────────────

def train_golf():
    from src.models.features import load_golf_df, build_golf_features

    log.info("Training golf model...")
    df = load_golf_df()
    min_n = MIN_SAMPLES.get("golf", 300)
    if len(df) < min_n:
        log.warning(f"Golf: only {len(df)} samples, need {min_n}. Skipping.")
        return None

    features = build_golf_features(df)
    features = features.dropna(subset=[c for c in features.columns
                                        if c not in ["match_id", "match_date"]])

    NON_FEAT     = {"target", "match_id", "match_date"}
    FEATURE_COLS = [c for c in features.columns if c not in NON_FEAT]
    n = len(features)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)

    SWAP_PAIRS = [
        ("p1_elo_overall", "p2_elo_overall"),
        ("p1_elo_course",  "p2_elo_course"),
        ("p1_overall_wr",  "p2_overall_wr"),
        ("p1_course_wr",   "p2_course_wr"),
        ("p1_course_n",    "p2_course_n"),
        ("p1_streak",      "p2_streak"),
    ]
    NEGATE = ["elo_overall_diff", "elo_course_diff", "wr_overall_diff",
              "wr_course_diff", "streak_diff"]
    FLIP   = ["elo_overall_prob", "elo_course_prob", "p1_h2h_overall", "p1_h2h_course"]

    def _aug(subset):
        sub = subset.copy()
        sub["_w"] = _time_decay_weights(sub["match_date"])
        aug = _augment_binary_features(sub, SWAP_PAIRS, NEGATE, FLIP)
        return aug[FEATURE_COLS], aug["target"], aug["_w"].values

    def _half_aug(subset, seed=99):
        rng = np.random.RandomState(seed)
        keep = rng.random(len(subset)) < 0.5
        orig    = subset[keep].copy()
        flipped = _augment_binary_features(subset[~keep].copy(), SWAP_PAIRS, NEGATE, FLIP)
        flip_part = flipped[flipped["target"] == 0]
        combined = pd.concat([orig, flip_part], ignore_index=True)
        return combined[FEATURE_COLS], combined["target"]

    X_train, y_train, w_train = _aug(features.iloc[:train_end])
    X_val,   y_val,   w_val   = _aug(features.iloc[train_end:val_end])
    X_test,  y_test            = _half_aug(features.iloc[val_end:])

    log.info(f"[golf] train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    model = BettingModel(sport="golf", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val)

    train_m = evaluate_model(model, X_train, y_train, "golf-train")
    val_m   = evaluate_model(model, X_val,   y_val,   "golf-val")
    test_m  = evaluate_model(model, X_test,  y_test,  "golf-test")

    model.save()
    log_model_run("golf", model, train_m, val_m, test_m)
    log.info(f"[golf] test acc={test_m['accuracy']:.3f} auc={test_m['roc_auc']:.3f}")
    return model, {"train": train_m, "val": val_m, "test": test_m}


def train_soccer_ou():
    """Train Over/Under 2.5 goals binary model using the same soccer features as H2H."""
    from src.models.features import load_soccer_df, build_soccer_features

    log.info("Training soccer O/U model...")
    df = load_soccer_df()
    df = df.dropna(subset=["home_score", "away_score"])
    if len(df) < MIN_SAMPLES["soccer"]:
        log.warning(f"Soccer O/U: only {len(df)} samples, need {MIN_SAMPLES['soccer']}. Skipping.")
        return None

    features = build_soccer_features(df)
    _OPTIONAL = {
        "match_id", "match_date",
        "home_shots_on_target", "away_shots_on_target",
        "home_avg_shots", "away_avg_shots", "shot_ratio",
        "home_avg_corners", "away_avg_corners", "corner_diff",
        "home_avg_yellow", "away_avg_yellow", "home_avg_red", "away_avg_red",
        "h2h_avg_total_shots", "h2h_avg_corner_diff", "h2h_avg_cards",
    }
    features = features.dropna(subset=[c for c in features.columns if c not in _OPTIONAL])

    # Map match_id → total goals from the raw df
    goals = df.set_index("match_id").apply(
        lambda r: (r["home_score"] or 0) + (r["away_score"] or 0), axis=1
    )
    features["ou_target"] = features["match_id"].map(goals).apply(
        lambda g: 1 if (g is not None and g >= 3) else 0
    )
    features = features.dropna(subset=["ou_target"])
    features["ou_target"] = features["ou_target"].astype(int)

    NON_FEATURE = {"target", "ou_target", "match_id", "match_date"}
    FEATURE_COLS = [c for c in features.columns if c not in NON_FEATURE]
    X = features[FEATURE_COLS]
    y = features["ou_target"]

    weights = _time_decay_weights(features["match_date"])
    n = len(X)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)

    X_train, y_train = X.iloc[:train_end],        y.iloc[:train_end]
    X_val,   y_val   = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test,  y_test  = X.iloc[val_end:],          y.iloc[val_end:]
    w_train = weights[:train_end]
    w_val   = weights[train_end:val_end]

    log.info(f"[soccer_ou] split: train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    model = BettingModel(sport="soccer_ou", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val, sample_weight=w_train, val_weight=w_val)

    train_metrics = evaluate_model(model, X_train, y_train, "ou-train")
    val_metrics   = evaluate_model(model, X_val,   y_val,   "ou-val")
    test_metrics  = evaluate_model(model, X_test,  y_test,  "ou-test")

    model.save()
    log_model_run("soccer_ou", model, train_metrics, val_metrics, test_metrics)
    log.info(
        f"[soccer_ou] test acc={test_metrics['accuracy']:.3f} "
        f"auc={test_metrics['roc_auc']:.3f} cal={test_metrics['calibration_error']:.4f}"
    )
    return model, {"train": train_metrics, "val": val_metrics, "test": test_metrics}



def train_mma() -> Optional[tuple]:
    """
    Train MMA fight outcome model. Requires at least 200 historical fights.
    Uses same LightGBM pipeline as other sports.
    Returns None if insufficient data.
    """
    from src.models.features import build_mma_features as _build_feats_unused
    conn = get_db()
    cur  = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM matches WHERE sport = 'mma' AND status = 'finished'")
        n = cur.fetchone()[0]
        if n < MIN_SAMPLES.get("mma", 200):
            log.info(f"MMA: only {n} records — need {MIN_SAMPLES.get('mma', 200)}, skipping training")
            return None

        cur.execute("""
            SELECT match_id, player1, player2, winner FROM matches
            WHERE sport = 'mma' AND status = 'finished' AND winner IS NOT NULL
            ORDER BY match_date
        """)
        rows = cur.fetchall()
        # Build simple win-rate features per row
        records = []
        p_wins  = {}
        p_total = {}
        for mid, p1, p2, winner in rows:
            p1_wr = p_wins.get(p1, 0) / max(p_total.get(p1, 1), 1)
            p2_wr = p_wins.get(p2, 0) / max(p_total.get(p2, 1), 1)
            target = 1 if winner == p1 else 0
            records.append([p1_wr, p2_wr, p1_wr - p2_wr, target])
            p_wins[winner]  = p_wins.get(winner, 0) + 1
            p_total[p1]     = p_total.get(p1, 0) + 1
            p_total[p2]     = p_total.get(p2, 0) + 1

        import numpy as np, pandas as pd
        df = pd.DataFrame(records, columns=["p1_wr", "p2_wr", "wr_diff", "target"])
        return _train_model(df, "mma", ["p1_wr", "p2_wr", "wr_diff"])
    finally:
        cur.close()
        conn.close()


def train_darts() -> Optional[tuple]:
    """
    Train darts match outcome model. Requires at least 200 historical matches.
    Returns None if insufficient data.
    """
    conn = get_db()
    cur  = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM matches WHERE sport = 'darts' AND status = 'finished'")
        n = cur.fetchone()[0]
        if n < MIN_SAMPLES.get("darts", 200):
            log.info(f"Darts: only {n} records — need {MIN_SAMPLES.get('darts', 200)}, skipping training")
            return None

        cur.execute("""
            SELECT match_id, player1, player2, winner FROM matches
            WHERE sport = 'darts' AND status = 'finished' AND winner IS NOT NULL
            ORDER BY match_date
        """)
        rows = cur.fetchall()
        records = []
        p_wins  = {}
        p_total = {}
        for mid, p1, p2, winner in rows:
            p1_wr = p_wins.get(p1, 0) / max(p_total.get(p1, 1), 1)
            p2_wr = p_wins.get(p2, 0) / max(p_total.get(p2, 1), 1)
            target = 1 if winner == p1 else 0
            records.append([p1_wr, p2_wr, p1_wr - p2_wr, target])
            p_wins[winner]  = p_wins.get(winner, 0) + 1
            p_total[p1]     = p_total.get(p1, 0) + 1
            p_total[p2]     = p_total.get(p2, 0) + 1

        import pandas as pd
        df = pd.DataFrame(records, columns=["p1_wr", "p2_wr", "wr_diff", "target"])
        return _train_model(df, "darts", ["p1_wr", "p2_wr", "wr_diff"])
    finally:
        cur.close()
        conn.close()


def train_all():
    """Run full training pipeline for all sports."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log.info("=== Daily model training run ===")

    results = {}
    for sport, train_fn in [
        ("soccer",    train_soccer),
        ("soccer_ou", train_soccer_ou),
        ("tennis",    train_tennis),
        ("cs2",       train_cs2),
        ("soccer_btts", train_btts),
        ("cricket",   train_cricket),
        ("cs2_maps",  train_cs2_maps),
        ("golf",      train_golf),
        ("mma",       train_mma),
        ("darts",     train_darts),
    ]:
        try:
            result = train_fn()
            results[sport] = result
            if result:
                _, metrics = result
                log.info(
                    f"[{sport}] FINAL METRICS — "
                    f"train acc={metrics['train']['accuracy']:.3f} | "
                    f"val  acc={metrics['val']['accuracy']:.3f}  auc={metrics['val']['roc_auc']:.3f} | "
                    f"test acc={metrics['test']['accuracy']:.3f} auc={metrics['test']['roc_auc']:.3f} "
                    f"log-loss={metrics['test']['logloss']:.4f}"
                )
        except Exception as e:
            log.error(f"{sport} training failed: {e}", exc_info=True)

    log.info("=== Training complete ===")
    return results


if __name__ == "__main__":
    # Ensure pickle can resolve the class when run as __main__
    import sys as _sys
    _sys.modules["src.models.trainer"] = _sys.modules["__main__"]
    train_all()
