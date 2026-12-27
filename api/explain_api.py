"""单例判读解读接口。

契约函数：explain_case(features, proba, top_features) -> 中文解读文本
- features: 30 项特征的字典或数组（顺序同 models/feature_names.json）
- proba: predict_proba 返回的恶性概率，0~1
- top_features: get_top_features 返回的列表，元素含 feature / value / z_score / global_importance

默认走本地客观模板，不依赖网络，保证界面随时可用。
配置环境变量 LLM_API_KEY 与 LLM_BASE_URL（OpenAI 兼容 /chat/completions 地址）
后自动调用大模型润色；调用失败自动回退到本地模板。
不要把 API key 写进本文件或提交到仓库。
"""
import json
import os
import urllib.request
import urllib.error

_TIMEOUT = 8

_CN_NAME = {
    "radius": "半径", "texture": "纹理", "perimeter": "周长", "area": "面积",
    "smoothness": "光滑度", "compactness": "致密性", "concavity": "凹度",
    "concave points": "凹点数", "symmetry": "对称性",
    "fractal dimension": "分形维数",
}
_STAT = {"mean": "均值", "error": "标准误", "worst": "最差值"}


def _cn(feature):
    """兼容两种列名格式：mean radius / worst concave points / radius error。"""
    parts = feature.split()
    if parts[0] in _STAT:
        stat, base = _STAT[parts[0]], " ".join(parts[1:])
    elif parts[-1] in _STAT:
        stat, base = _STAT[parts[-1]], " ".join(parts[:-1])
    else:
        stat, base = "", feature
    return f"{_CN_NAME.get(base, base)}{stat}"


def configure(api_key=None, base_url=None, model=None):
    """运行时注入凭据，优先级高于环境变量。"""
    if api_key is not None:
        os.environ["LLM_API_KEY"] = api_key
    if base_url is not None:
        os.environ["LLM_BASE_URL"] = base_url
    if model is not None:
        os.environ["LLM_MODEL"] = model


def _local_template(proba, top_features):
    level = "偏高" if proba >= 0.7 else ("中等" if proba >= 0.3 else "偏低")
    lines = [
        f"模型对该病例给出的恶性概率为 {proba:.1%}，属于{level}区间。",
        "",
        "推动这一判断的主要核形态指标：",
    ]
    if not top_features:
        lines.append("（未提供特征贡献数据）")
    for i, f in enumerate(top_features[:5], 1):
        name = f.get("feature", "未知特征")
        z = float(f.get("z_score", 0.0))
        val = float(f.get("value", 0.0))
        direction = "高于" if z > 0 else ("低于" if z < 0 else "接近")
        lines.append(
            f"{i}. {_cn(name)}（{name}）：取值 {val:.3f}，{direction}样本平均水平"
            f"（标准化值 {z:+.2f}），全局重要度 {float(f.get('global_importance', 0.0)):.4f}。"
        )
    lines += [
        "",
        "说明：以上为统计模型在 WDBC 数据集上的判别依据与特征贡献描述，",
        "用于辅助理解模型输出，不构成临床诊断结论；实际判读需结合病理检查与临床信息。",
    ]
    return "\n".join(lines)


def _call_llm(prompt):
    key = os.environ.get("LLM_API_KEY", "").strip()
    base = os.environ.get("LLM_BASE_URL", "").strip().rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini").strip()
    if not key or not base:
        return None
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content":
             "你是医学数据可视化系统的解读助手。只依据给定的模型概率与核形态指标数值，"
             "用通俗中文解释模型判断依据。不得添加未给出的临床信息，不得给出诊断结论、"
             "治疗建议或预后推断。控制在 200 字以内。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, method="POST", headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
            data = json.loads(r.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            return text or None
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None


def explain_case(features, proba, top_features):
    """返回中文单例解读文本。features 仅用于占位与后续扩展。"""
    template = _local_template(proba, top_features)
    prompt = (
        "某病例的 WDBC 核形态特征数据如下，模型输出恶性概率 "
        f"{proba:.1%}。关键指标及标准化值：\n"
        + "\n".join(
            f"- {f.get('feature')}：{float(f.get('value', 0.0)):.3f}，"
            f"标准化值 {float(f.get('z_score', 0.0)):+.2f}，"
            f"全局重要度 {float(f.get('global_importance', 0.0)):.4f}"
            for f in top_features[:5]
        )
        + "\n请据此解释模型判断依据。"
    )
    return _call_llm(prompt) or template


if __name__ == "__main__":
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "models"))
    import predict
    names = json.loads((root / "models" / "feature_names.json").read_text(encoding="utf-8"))
    import pandas as pd
    df = pd.read_csv(root / "data" / "breastcancer.csv")
    row = df.iloc[0]
    feat = {c: float(row[c]) for c in names}
    p = predict.predict_proba(feat)
    tf = predict.get_top_features(feat, top_k=5)
    print("proba =", round(p, 4))
    print(explain_case(feat, p, tf))
