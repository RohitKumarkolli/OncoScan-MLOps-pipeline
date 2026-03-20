"""
Flask UI for Breast Cancer Classification Model
================================================
Serves a web interface to test the trained ML model.
Loads model.pkl and scaler.pkl from the shared Docker volume.
"""

import os
import logging
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify
from sklearn.datasets import load_breast_cancer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ── Paths (from environment or defaults) ──────────────────────
MODEL_PATH  = os.getenv("MODEL_PATH",  "/app/models/model.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "/app/data/processed/scaler.pkl")

# ── Globals ────────────────────────────────────────────────────
model         = None
scaler        = None
feature_names = None   # plain Python str list — critical for sklearn


def load_artifacts():
    global model, scaler, feature_names
    data = load_breast_cancer()

    # ✅ KEY FIX: sklearn.datasets returns numpy.str_ column names.
    #    sklearn 1.2+ validates that ALL feature names are plain str.
    #    Converting here prevents:
    #    "Feature names only supported if all input features have string names
    #     but your input has ['str', 'str_'] as feature name/column name types"
    feature_names = [str(f) for f in data.feature_names]

    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        logger.info(f"Model loaded from {MODEL_PATH}")
    else:
        logger.warning(f"Model not found at {MODEL_PATH}. Run train_now.py first.")

    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
        logger.info(f"Scaler loaded from {SCALER_PATH}")
    else:
        logger.warning(f"Scaler not found at {SCALER_PATH}.")


def engineer_sample(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply same feature engineering as the training pipeline.
    Operates on a single-row DataFrame with plain string column names.
    """
    # ✅ Ensure all column names are plain str before any operation
    df.columns = [str(c) for c in df.columns]

    mean_cols  = [c for c in df.columns if 'mean'  in c]
    error_cols = [c for c in df.columns if 'error' in c]
    worst_cols = [c for c in df.columns if 'worst' in c]

    if mean_cols:
        df['agg_mean_of_means'] = df[mean_cols].mean(axis=1)
        df['agg_std_of_means']  = df[mean_cols].std(axis=1)
    if error_cols:
        df['agg_mean_of_errors'] = df[error_cols].mean(axis=1)
    if worst_cols:
        df['agg_mean_of_worsts'] = df[worst_cols].mean(axis=1)
        df['agg_max_of_worsts']  = df[worst_cols].max(axis=1)
    if 'radius mean' in df.columns and 'texture mean' in df.columns:
        df['radius_texture_interaction'] = df['radius mean'] * df['texture mean']
    if 'area mean' in df.columns and 'smoothness mean' in df.columns:
        df['area_smoothness_ratio'] = df['area mean'] / (df['smoothness mean'] + 1e-8)
    if 'radius mean' in df.columns:
        df['radius_mean_squared'] = df['radius mean'] ** 2

    return df


@app.route('/')
def index():
    data = load_breast_cancer()
    # ✅ Plain str column names here too
    features = [str(f) for f in data.feature_names]

    df_ref = pd.DataFrame(data.data, columns=features)
    feature_meta = []
    for feat in features:
        feature_meta.append({
            'name': feat,
            'min':  round(float(df_ref[feat].min()),  4),
            'max':  round(float(df_ref[feat].max()),  4),
            'mean': round(float(df_ref[feat].mean()), 4),
            'std':  round(float(df_ref[feat].std()),  4),
        })

    # 3 real samples for quick-test buttons
    samples = []
    for i in range(3):
        row = {str(k): v for k, v in df_ref.iloc[i].to_dict().items()}
        row['_label'] = 'benign' if data.target[i] == 1 else 'malignant'
        samples.append({k: round(v, 4) if isinstance(v, float) else v
                        for k, v in row.items()})

    model_ready = model is not None and scaler is not None
    return render_template('index.html',
                           features=feature_meta,
                           samples=samples,
                           model_ready=model_ready)


@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({
            'error': 'Model not loaded. Please run train_now.py first.',
            'model_path':  MODEL_PATH,
            'scaler_path': SCALER_PATH,
        }), 503

    try:
        data           = request.get_json()
        features_input = data.get('features', {})

        # ── Build input DataFrame ────────────────────────────────
        # ✅ All keys are plain str (feature_names was cast at startup)
        row = {feat: float(features_input.get(feat, 0.0)) for feat in feature_names}
        df  = pd.DataFrame([row], columns=feature_names)

        # ── Scale ────────────────────────────────────────────────
        # ✅ Explicit str columns after scaling (numpy sometimes resets dtype)
        scaled_values = scaler.transform(df)
        df_scaled     = pd.DataFrame(scaled_values, columns=feature_names)
        df_scaled.columns = [str(c) for c in df_scaled.columns]

        # ── Feature engineering ──────────────────────────────────
        df_engineered = engineer_sample(df_scaled)
        # ✅ Final safety cast before passing to sklearn model
        df_engineered.columns = [str(c) for c in df_engineered.columns]

        # ── Predict ──────────────────────────────────────────────
        prediction    = model.predict(df_engineered)[0]
        probabilities = model.predict_proba(df_engineered)[0]

        label         = 'Benign' if prediction == 1 else 'Malignant'
        confidence    = float(max(probabilities)) * 100
        prob_benign   = float(probabilities[1]) * 100
        prob_malignant= float(probabilities[0]) * 100

        # ── Feature importances ──────────────────────────────────
        if hasattr(model, 'feature_importances_'):
            fi = dict(zip(
                [str(c) for c in df_engineered.columns],
                model.feature_importances_.tolist()
            ))
            top_features = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
        else:
            top_features = []

        logger.info(f"Prediction: {label} | Confidence: {confidence:.1f}%")

        return jsonify({
            'prediction':      label,
            'prediction_code': int(prediction),
            'confidence':      round(confidence,     2),
            'prob_benign':     round(prob_benign,    2),
            'prob_malignant':  round(prob_malignant, 2),
            'top_features': [{'feature': f, 'importance': round(v * 100, 2)}
                             for f, v in top_features],
            'status': 'success'
        })

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        return jsonify({'error': str(e), 'status': 'error'}), 500


@app.route('/health')
def health():
    return jsonify({
        'status':        'ok',
        'model_loaded':  model is not None,
        'scaler_loaded': scaler is not None,
        'model_path':    MODEL_PATH,
        'scaler_path':   SCALER_PATH,
        'feature_count': len(feature_names) if feature_names else 0,
    })


@app.route('/sample/<int:index>')
def get_sample(index):
    """Return a real dataset sample for the quick-test buttons."""
    data = load_breast_cancer()
    if index >= len(data.data):
        return jsonify({'error': 'Index out of range'}), 400
    # ✅ Plain str keys
    row = {str(k): float(v) for k, v in
           zip(data.feature_names, data.data[index].tolist())}
    row['actual_label'] = 'benign' if data.target[index] == 1 else 'malignant'
    return jsonify(row)


if __name__ == '__main__':
    load_artifacts()
    app.run(host='0.0.0.0', port=5001, debug=False)