"""文献对照：系统架构、使用流程、与已发表结果的对照及外部基准参照。"""
import pandas as pd
import streamlit as st

from components.data_loader import get_metrics
from components.glossary import MODEL_CN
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

# Ahmed et al. (2025) PLOS ONE 20(6): e0326221 Table 4 第一阶段结果
# (模型, 指标中文名, 文献值, metrics.csv 列名)
AHMED_ROWS = [
    ("KNN", "训练准确率", 0.9824, "train_accuracy"),
    ("KNN", "测试准确率", 0.9737, "test_accuracy"),
    ("KNN", "分层交叉验证准确率", 0.9823, "cv_accuracy_mean"),
    ("KNN", "精确率", 0.9741, "precision"),
    ("KNN", "召回率", 0.9692, "recall"),
    ("KNN", "F1", 0.9716, "f1"),
    ("LogisticRegression", "测试准确率", 0.9737, "test_accuracy"),
]

# HuggingFace AurelPx/cpu-tabular-benchmark-wdbc 公开基准（重复交叉验证）
HF_BENCH = [
    ("TabPFNv2（CPU）", "0.9970 ± 0.0039", "0.9807 ± 0.0116", "5", "214.8"),
    ("逻辑回归（标准化）", "0.9947 ± 0.0077", "0.9778 ± 0.0169", "30", "10.9"),
    ("CatBoost", "0.9939 ± 0.0084", "0.9707 ± 0.0228", "30", "91.0"),
    ("LightGBM", "0.9934 ± 0.0084", "0.9672 ± 0.0206", "30", "60.6"),
    ("XGBoost", "0.9933 ± 0.0088", "0.9661 ± 0.0256", "30", "60.1"),
    ("HistGradientBoosting", "0.9919 ± 0.0107", "0.9608 ± 0.0278", "30", "70.9"),
    ("随机森林", "0.9905 ± 0.0129", "0.9596 ± 0.0276", "30", "75.4"),
]

# 本项目 TabPFN v2 零样本实测（docs/外部模型基准对照.md 第 4 节）
TABPFN_ROWS = [
    ("测试准确率", "0.9737"),
    ("测试 ROC-AUC", "0.9980"),
    ("测试 F1", "0.9630"),
    ("测试特异性", "1.0000"),
    ("训练集 5 折 CV-AUC", "0.9987 ± 0.0010"),
    ("训练集 5 折 CV 准确率", "0.9780"),
]


def _val(metrics, model, col):
    row = metrics.loc[metrics["model"] == model]
    if row.empty:
        return None
    try:
        v = float(row.iloc[0][col])
        return None if pd.isna(v) else v
    except (TypeError, ValueError, KeyError):
        return None


def _ahmed_table(metrics):
    rows = []
    for model, metric, lit, col in AHMED_ROWS:
        cur = _val(metrics, model, col)
        if cur is None:
            cur_txt, delta_txt = "—", "—"
        else:
            cur_txt = f"{cur * 100:.2f}%"
            delta_txt = f"{(cur - lit) * 100:+.2f} 个百分点"
        rows.append((
            f"{MODEL_CN.get(model, model)}（{model}）",
            metric, f"{lit * 100:.2f}%", cur_txt, delta_txt,
        ))
    return pd.DataFrame(
        rows,
        columns=["模型", "指标", "文献（Ahmed 2025 Table 4）", "本系统", "差值（本系统 − 文献）"],
    )


def render():
    render_header("文献对照")
    with st.container(gap=8):
        st.subheader("系统架构")
        st.mermaid_chart(ARCH, alt="系统四层架构：数据层、模型层、接口层与 Streamlit 展示层")
    with st.container(gap=8):
        st.subheader("使用流程")
        st.mermaid_chart(FLOW, alt="五个页面的使用顺序：首页概览到文献对照")

    metrics = get_metrics()
    with st.container(gap=8):
        st.subheader("结果对照")
        tab1, tab2, tab3 = st.tabs([
            "Ahmed 2025 对照（本系统复现）", "WDBC 公开基准（外部）", "TabPFN v2 实测（外部参照）",
        ])

        with tab1:
            st.dataframe(_ahmed_table(metrics), hide_index=True, width="stretch")
        with tab2:
            bench = pd.DataFrame(
                HF_BENCH, columns=["模型", "ROC-AUC", "准确率", "折数", "耗时（秒）"],
            )
            st.dataframe(bench, hide_index=True, width="stretch")
        with tab3:
            tabpfn = pd.DataFrame(TABPFN_ROWS, columns=["指标", "数值"])
            st.dataframe(tabpfn, hide_index=True, width="stretch")

    st.info(
        "本系统在 WDBC 原始数据上复现第一阶段多模型对比（LR / KNN / SVC / RF / XGBoost / MLP），"
        "采用网格搜索与分层 5 折交叉验证；论文第二、三阶段的合成数据扩增不在首日必交范围。"
    )
