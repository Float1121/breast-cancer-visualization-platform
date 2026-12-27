"""模型预测与单例特征解释接口，供 Streamlit 页面调用。"""
import json
from pathlib import Path

import joblib
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent


def load_model():
    model = joblib.load(MODEL_DIR / "model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    features = json.loads((MODEL_DIR / "feature_names.json").read_text(encoding="utf-8"))
    importance = json.loads((MODEL_DIR / "feature_importance.json").read_text(encoding="utf-8"))
    return model, scaler, features, importance


def _to_vector(features, names):
    if isinstance(features, dict):
        missing = [k for k in names if k not in features]
        if missing:
            raise KeyError(f"缺少特征: {missing[:5]}")
        arr = np.array([[float(features[k]) for k in names]])
    else:
        arr = np.asarray(features, dtype=float)
        arr = arr.reshape(1, -1) if arr.ndim == 1 else arr
        if arr.shape[1] != len(names):
            raise ValueError(f"特征数应为 {len(names)}，实际为 {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("特征含有 NaN 或无穷值")
    return arr


def predict_proba(features, model=None, scaler=None, names=None):
    if model is None or names is None:
        loaded_model, _, loaded_names, _ = load_model()
        model = loaded_model if model is None else model
        names = loaded_names if names is None else names
    x = _to_vector(features, names)
    # model.pkl 是含 scaler 的 Pipeline，内部已完成标准化，禁止再次 transform
    return float(model.predict_proba(x)[0, 1])


def get_top_features(features, top_k=5, scaler=None, names=None, importance=None):
    if scaler is None or names is None or importance is None:
        _, loaded_scaler, loaded_names, loaded_importance = load_model()
        scaler = loaded_scaler if scaler is None else scaler
        names = loaded_names if names is None else names
        importance = loaded_importance if importance is None else importance
    x = _to_vector(features, names)[0]
    z = scaler.transform(x.reshape(1, -1))[0]
    ranked = sorted(range(len(names)),
                    key=lambda i: importance.get(names[i], 0.0), reverse=True)[:top_k]
    return [
        {
            "feature": names[i],
            "value": float(x[i]),
            "z_score": float(z[i]),
            "global_importance": float(importance.get(names[i], 0.0)),
        }
        for i in ranked
    ]
