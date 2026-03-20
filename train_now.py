"""
train_now.py — Standalone Model Bootstrap
==========================================
Run this ONCE to train the model and generate model.pkl + scaler.pkl
WITHOUT needing Airflow. Used for quick Flask UI testing.

Usage (inside Docker):
    docker compose exec flask-ui python train_now.py

Usage (locally, if you have Python + deps installed):
    python train_now.py
"""

import os
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ── Detect environment ────────────────────────────────────────────
# Inside Docker  → paths are /app/...
# Outside Docker → paths are relative to this file
IN_DOCKER = os.path.exists("/.dockerenv")
BASE = "/app" if IN_DOCKER else os.path.dirname(os.path.abspath(__file__))

DATA_RAW       = os.path.join(BASE, "data", "raw")
DATA_PROCESSED = os.path.join(BASE, "data", "processed")
MODELS_DIR     = os.path.join(BASE, "models")

log.info(f"Running {'inside Docker' if IN_DOCKER else 'locally'}")
log.info(f"Base path: {BASE}")

# ── Create directories ────────────────────────────────────────────
for d in [DATA_RAW, DATA_PROCESSED, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Imports ───────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix
)

# ═══════════════════════════════════════════════════════
# STEP 1 — Data Ingestion
# ═══════════════════════════════════════════════════════
log.info("=" * 50)
log.info("STEP 1 — Data Ingestion")
log.info("=" * 50)

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"]      = data.target
df["target_name"] = df["target"].map({0: "malignant", 1: "benign"})

raw_path = os.path.join(DATA_RAW, "dataset.csv")
df.to_csv(raw_path, index=False)
log.info(f"✅  Dataset saved → {raw_path}  ({df.shape[0]} rows, {df.shape[1]} cols)")
log.info(f"    Class distribution: {df['target_name'].value_counts().to_dict()}")

# ═══════════════════════════════════════════════════════
# STEP 2 — Preprocessing
# ═══════════════════════════════════════════════════════
log.info("=" * 50)
log.info("STEP 2 — Preprocessing")
log.info("=" * 50)

feature_cols = [c for c in df.columns if c not in ["target", "target_name"]]
X = df[feature_cols]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
log.info(f"✅  Split done → train={X_train.shape[0]}, test={X_test.shape[0]}")

scaler = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
X_test_sc  = pd.DataFrame(scaler.transform(X_test),      columns=feature_cols)

scaler_path = os.path.join(DATA_PROCESSED, "scaler.pkl")
joblib.dump(scaler, scaler_path)
log.info(f"✅  Scaler saved  → {scaler_path}")

X_train_sc.to_csv(os.path.join(DATA_PROCESSED, "X_train.csv"), index=False)
X_test_sc.to_csv( os.path.join(DATA_PROCESSED, "X_test.csv"),  index=False)
pd.Series(y_train.values, name="target").to_csv(os.path.join(DATA_PROCESSED, "y_train.csv"), index=False)
pd.Series(y_test.values,  name="target").to_csv(os.path.join(DATA_PROCESSED, "y_test.csv"),  index=False)
log.info("✅  Train/test CSVs saved")

# ═══════════════════════════════════════════════════════
# STEP 3 — Feature Engineering
# ═══════════════════════════════════════════════════════
log.info("=" * 50)
log.info("STEP 3 — Feature Engineering")
log.info("=" * 50)

def add_features(df):
    d = df.copy()
    mean_cols  = [c for c in d.columns if "mean"  in c]
    error_cols = [c for c in d.columns if "error" in c]
    worst_cols = [c for c in d.columns if "worst" in c]

    if mean_cols:
        d["agg_mean_of_means"] = d[mean_cols].mean(axis=1)
        d["agg_std_of_means"]  = d[mean_cols].std(axis=1)
    if error_cols:
        d["agg_mean_of_errors"] = d[error_cols].mean(axis=1)
    if worst_cols:
        d["agg_mean_of_worsts"] = d[worst_cols].mean(axis=1)
        d["agg_max_of_worsts"]  = d[worst_cols].max(axis=1)
    if "radius mean" in d.columns and "texture mean" in d.columns:
        d["radius_texture_interaction"] = d["radius mean"] * d["texture mean"]
    if "area mean" in d.columns and "smoothness mean" in d.columns:
        d["area_smoothness_ratio"] = d["area mean"] / (d["smoothness mean"] + 1e-8)
    if "radius mean" in d.columns:
        d["radius_mean_squared"] = d["radius mean"] ** 2
    return d

X_train_eng = add_features(X_train_sc)
X_test_eng  = add_features(X_test_sc)

X_train_eng.to_csv(os.path.join(DATA_PROCESSED, "X_train_engineered.csv"), index=False)
X_test_eng.to_csv( os.path.join(DATA_PROCESSED, "X_test_engineered.csv"),  index=False)
log.info(f"✅  Engineered features → {X_train_eng.shape[1]} total features "
         f"({X_train_eng.shape[1] - X_train_sc.shape[1]} new)")

# ═══════════════════════════════════════════════════════
# STEP 4 — Model Training
# ═══════════════════════════════════════════════════════
log.info("=" * 50)
log.info("STEP 4 — Model Training")
log.info("=" * 50)

y_train_arr = pd.read_csv(os.path.join(DATA_PROCESSED, "y_train.csv")).squeeze()

log.info("Training RandomForest (this takes ~30 seconds)...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_eng, y_train_arr)

cv_scores = cross_val_score(model, X_train_eng, y_train_arr, cv=5, scoring="accuracy")
log.info(f"✅  CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

model_path = os.path.join(MODELS_DIR, "model.pkl")
joblib.dump(model, model_path)
log.info(f"✅  Model saved  → {model_path}")

# ═══════════════════════════════════════════════════════
# STEP 5 — Evaluation
# ═══════════════════════════════════════════════════════
log.info("=" * 50)
log.info("STEP 5 — Evaluation")
log.info("=" * 50)

y_test_arr = pd.read_csv(os.path.join(DATA_PROCESSED, "y_test.csv")).squeeze()
y_pred     = model.predict(X_test_eng)
y_proba    = model.predict_proba(X_test_eng)[:, 1]

metrics = {
    "Accuracy":  accuracy_score(y_test_arr, y_pred),
    "Precision": precision_score(y_test_arr, y_pred, average="weighted"),
    "Recall":    recall_score(y_test_arr, y_pred, average="weighted"),
    "F1 Score":  f1_score(y_test_arr, y_pred, average="weighted"),
    "ROC AUC":   roc_auc_score(y_test_arr, y_proba),
}

log.info("\n📊 Test Set Results:")
for k, v in metrics.items():
    bar = "█" * int(v * 20)
    log.info(f"   {k:<12} {v:.4f}  {bar}")

log.info("\n📊 Confusion Matrix:")
log.info(f"\n{confusion_matrix(y_test_arr, y_pred)}")

log.info("\n📊 Classification Report:")
log.info(f"\n{classification_report(y_test_arr, y_pred, target_names=['malignant','benign'])}")

# ═══════════════════════════════════════════════════════
# DONE
# ═══════════════════════════════════════════════════════
log.info("=" * 50)
log.info("✅  ALL STEPS COMPLETE!")
log.info("=" * 50)
log.info(f"   model.pkl  → {model_path}")
log.info(f"   scaler.pkl → {scaler_path}")
log.info("")
log.info("👉  Now refresh http://localhost:5001")
log.info("    The UI should show MODEL ONLINE ✅")