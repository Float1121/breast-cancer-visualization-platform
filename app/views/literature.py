"""文献对照：系统架构、使用流程与已发表结果的对照。"""
import pandas as pd
import streamlit as st

from components.data_loader import get_metrics
from components.ui import render_header

ARCH = """flowchart LR
    D["数据层<br/>breastcancer.csv<br/>569 x 31"] --> P["数据处理<br/>标准化 / 显著性检验 / 置换重要度"]
    P --> M["模型层<br/>LR / KNN / SVC / RF / XGBoost / MLP<br/>网格搜索 + 5 折交叉验证"]
    M --> A["接口层<br/>predict.py 预测与重要度<br/>explain_api.py 单例解读"]
    A --> U["展示层 Streamlit<br/>5 个功能页 / 14 张图表"]
    L["大模型 API"] --> A
"""

FLOW = """flowchart LR
    S1["首页概览"] --> S2["特征探索"] --> S3["模型评估"] --> S4["单例判读"] --> S5["文献对照"]
"""


def _pct(metrics, model, col):
    row = metrics.loc[metrics["model"] == model]
    if row.empty:
        return "—"
    try:
        return f"{float(row.iloc[0][col]) * 100:.2f}%"
    except (TypeError, ValueError, KeyError):
        return "—"


def render():
    render_header(
        "文献对照",
        "系统架构、使用流程，以及本系统结果与 Ahmed et al. (2025) PLOS ONE 第一阶段结果的对照。",
    )
    st.subheader("系统架构")
    st.mermaid_chart(ARCH, alt="系统四层架构：数据层、模型层、接口层与 Streamlit 展示层")
    st.subheader("使用流程")
    st.mermaid_chart(FLOW, alt="五个页面的使用顺序：首页概览到文献对照")

    metrics = get_metrics()
    lit_rows = [
        ("KNN", "训练准确率", "98.24%", _pct(metrics, "KNN", "train_accuracy")),
        ("KNN", "测试准确率", "97.37%", _pct(metrics, "KNN", "test_accuracy")),
        ("KNN", "分层交叉验证准确率", "98.23%", _pct(metrics, "KNN", "cv_accuracy_mean")),
        ("KNN", "精确率", "97.41%", _pct(metrics, "KNN", "precision")),
        ("KNN", "召回率", "96.92%", _pct(metrics, "KNN", "recall")),
        ("KNN", "F1", "97.16%", _pct(metrics, "KNN", "f1")),
        ("LogisticRegression", "测试准确率", "97.37%", _pct(metrics, "LogisticRegression", "test_accuracy")),
    ]
    MODEL_CN = {
        "LogisticRegression": "逻辑回归",
        "KNN": "K 近邻",
        "SVC": "支持向量机",
        "RandomForest": "随机森林",
        "XGBoost": "梯度提升树",
        "MLP": "多层感知机",
    }
    lit_rows = [(MODEL_CN.get(m, m), *rest) for m, *rest in lit_rows]
    table = pd.DataFrame(lit_rows, columns=["模型", "指标", "文献（Ahmed 2025 Table 4）", "本系统"])
    st.subheader("文献指标对照")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "文献值取自 Ahmed et al. (2025) PLOS ONE 20(6): e0326221 Table 4；"
        "数据划分与随机种子不同，差异来自划分与调参空间，论文中据实说明。"
    )
    st.info(
        "本系统在 WDBC 原始数据上复现第一阶段多模型对比（LR/KNN/SVC/RF/XGBoost/MLP），"
        "采用网格搜索与分层 5 折交叉验证；论文第二、三阶段的合成数据扩增不在首日必交范围。"
    )
