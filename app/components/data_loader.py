"""与 A 的交付物对接的唯一适配层：读图、读表、调预测与解读接口，统一做缓存与兜底。"""
import importlib
import json

import numpy as np
import pandas as pd
import streamlit as st

from components.paths import API_DIR, CHARTS_DIR, DATA_DIR, MODELS_DIR
from components.placeholders import (
    METRIC_COLUMNS,
    placeholder_explain,
    placeholder_metrics,
    placeholder_threshold_analysis,
    placeholder_top_features,
)


def _import(name):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def deliverables_status():
    """检查 A 的交付物是否就绪，供侧边栏展示。"""
    files = {
        "model.pkl": MODELS_DIR / "model.pkl",
        "scaler.pkl": MODELS_DIR / "scaler.pkl",
        "feature_names.json": MODELS_DIR / "feature_names.json",
        "feature_importance.json": MODELS_DIR / "feature_importance.json",
        "metrics.csv": MODELS_DIR / "metrics.csv",
        "threshold_analysis.csv": MODELS_DIR / "threshold_analysis.csv",
        "best_model.json": MODELS_DIR / "best_model.json",
        "predict.py": MODELS_DIR / "predict.py",
        "explain_api.py": API_DIR / "explain_api.py",
    }
    status = {label: path.exists() for label, path in files.items()}
    for num in range(1, 12):
        status[f"chart {num:02d}"] = bool(sorted(CHARTS_DIR.glob(f"{num:02d}_*.png")))
    return status


@st.cache_data(ttl=300)
def get_chart(num):
    """返回编号图表的 PNG 字节；缺失返回 None。"""
    matches = sorted(CHARTS_DIR.glob(f"{int(num):02d}_*.png"))
    if not matches:
        return None
    return matches[0].read_bytes()


@st.cache_data
def get_raw_data():
    path = DATA_DIR / "breastcancer.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def get_feature_names():
    path = MODELS_DIR / "feature_names.json"
    if path.exists():
        try:
            names = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(names, list) and len(names) == 30:
                return names
        except Exception:
            pass
    df = get_raw_data()
    if df is not None:
        return [c for c in df.columns if c != "diagnosis"][:30]
    return []


@st.cache_data
def get_metrics():
    path = MODELS_DIR / "metrics.csv"
    if not path.exists():
        return placeholder_metrics()
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return placeholder_metrics()
    missing = [c for c in METRIC_COLUMNS if c not in df.columns]
    if missing:
        return placeholder_metrics()
    return df


@st.cache_data
def get_threshold_analysis():
    path = MODELS_DIR / "threshold_analysis.csv"
    if not path.exists():
        return placeholder_threshold_analysis()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return placeholder_threshold_analysis()


@st.cache_data
def get_best_model_name():
    path = MODELS_DIR / "best_model.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("model"):
                return str(data["model"])
        except Exception:
            pass
    metrics = get_metrics()
    if metrics is not None and len(metrics):
        return str(metrics.iloc[0]["model"])
    return "—"


@st.cache_resource
def get_model_bundle():
    """返回 (model, scaler, feature_names, importance)；失败返回 None。"""
    mod = _import("models.predict")
    if mod is None:
        return None
    try:
        return mod.load_model()
    except Exception:
        return None


def predict(features):
    """恶性概率；失败返回 None。"""
    bundle = get_model_bundle()
    if bundle is None:
        return None
    model, _, names, _ = bundle
    mod = _import("models.predict")
    try:
        return mod.predict_proba(features, model=model, names=names)
    except Exception:
        return None


def top_features(features, k=6):
    """返回 [{feature, value, z_score, global_importance}]；失败返回占位。"""
    bundle = get_model_bundle()
    if bundle is None:
        return placeholder_top_features(k)
    _, scaler, names, importance = bundle
    mod = _import("models.predict")
    try:
        return mod.get_top_features(
            features, top_k=k, scaler=scaler, names=names, importance=importance,
        )
    except Exception:
        return placeholder_top_features(k)


def explain_with_source(features, proba, top):
    """返回 (解读文本, 来源说明)：文本与本地模板一致时标为本地模板，否则标为大模型生成。"""
    mod = _import("api.explain_api")
    if mod is None:
        return placeholder_explain(proba, top), "占位文本（explain_api.py 未就绪）"
    try:
        text = mod.explain_case(features, proba, top)
    except Exception as exc:
        return (
            placeholder_explain(proba, top) + f"\n\n（解读接口调用失败：{exc}）",
            "占位文本（解读接口调用失败）",
        )
    try:
        template = mod._local_template(proba, top)
        if str(text).strip() == str(template).strip():
            return text, "本地模板（未配置 LLM_API_KEY / LLM_BASE_URL，或大模型调用失败自动回退）"
    except Exception:
        pass
    return text, "大模型生成"


def explain(features, proba, top):
    return explain_with_source(features, proba, top)[0]


def feature_stats():
    """每个特征的 (min, mean, max)，用于表单默认值与取值范围。"""
    df = get_raw_data()
    names = get_feature_names()
    if df is None or not names:
        return {}
    stats = {}
    for name in names:
        s = pd.to_numeric(df[name], errors="coerce")
        stats[name] = (float(s.min()), float(s.mean()), float(s.max()))
    return stats


def group_profile():
    """良/恶性组均值经 scaler 标准化后的 z 值，键为特征名。"""
    bundle = get_model_bundle()
    df = get_raw_data()
    names = get_feature_names()
    if bundle is None or df is None or not names:
        return {}
    _, scaler, _, _ = bundle
    try:
        benign = df.loc[df["diagnosis"] == 1, names].mean().values.reshape(1, -1)
        malignant = df.loc[df["diagnosis"] == 0, names].mean().values.reshape(1, -1)
        benign_z = scaler.transform(benign)[0]
        malignant_z = scaler.transform(malignant)[0]
    except Exception:
        return {}
    return {
        name: {"benign": float(benign_z[i]), "malignant": float(malignant_z[i])}
        for i, name in enumerate(names)
    }


@st.cache_data
def get_sample_case(kind):
    """典型示例病例（"malignant" 或 "benign"）：标准化空间内距组均值最近的样本。"""
    df = get_raw_data()
    names = get_feature_names()
    if df is None or not names or kind not in ("malignant", "benign"):
        return {}
    code = 0 if kind == "malignant" else 1
    vals = df[names].to_numpy(dtype=float)
    mu = vals.mean(axis=0)
    sd = vals.std(axis=0, ddof=0)
    z = (vals - mu) / np.where(sd == 0, 1.0, sd)
    mask = df["diagnosis"].to_numpy() == code
    if not mask.any():
        return {}
    group = z[mask]
    dist = ((group - group.mean(axis=0)) ** 2).sum(axis=1)
    row_idx = int(np.where(mask)[0][int(dist.argmin())])
    return {name: float(vals[row_idx, j]) for j, name in enumerate(names)}


@st.cache_data
def explore_summary():
    """特征探索页 KPI：显著特征数、PCA 前两主成分累计方差、强相关特征对；口径同 models/eda.py。"""
    empty = {"n_features": 0, "n_significant": 0, "pca_var": None, "n_strong_pairs": 0}
    df = get_raw_data()
    names = get_feature_names()
    if df is None or not names:
        return empty
    try:
        from scipy.stats import mannwhitneyu
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        y = df["diagnosis"].to_numpy()
        x = df[names].to_numpy(dtype=float)
        n_sig = sum(
            float(mannwhitneyu(x[y == 0, j], x[y == 1, j], alternative="two-sided").pvalue) < 0.05
            for j in range(len(names))
        )
        pca = PCA(n_components=2, random_state=42).fit(StandardScaler().fit_transform(x))
        corr = df[names].corr().abs().to_numpy()
        iu = np.triu_indices(len(names), 1)
        return {
            "n_features": len(names),
            "n_significant": int(n_sig),
            "pca_var": float(pca.explained_variance_ratio_.sum()),
            "n_strong_pairs": int((corr[iu] >= 0.9).sum()),
        }
    except Exception:
        return empty
