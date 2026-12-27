"""模型评估：六模型指标对比、交叉验证、ROC/混淆矩阵与阈值权衡。"""
import pandas as pd
import streamlit as st

from components.data_loader import (
    get_best_model_name,
    get_metrics,
    get_threshold_analysis,
)
from components.ui import chart_block, render_header

RENAME = {
    "model": "模型",
    "test_accuracy": "测试准确率",
    "roc_auc": "ROC-AUC",
    "precision": "精确率",
    "recall": "召回率",
    "f1": "F1",
    "specificity": "特异度",
    "cv_auc_mean": "CV AUC 均值",
    "cv_auc_std": "CV AUC 标准差",
    "train_time": "训练耗时(s)",
}

# 模型名中英对照（图表与论文保留英文模型名，页面表格附加中文说明）
MODEL_CN = {
    "LogisticRegression": "逻辑回归",
    "KNN": "K 近邻",
    "SVC": "支持向量机",
    "RandomForest": "随机森林",
    "XGBoost": "梯度提升树",
    "MLP": "多层感知机",
}


def _display_table(metrics):
    cols = [c for c in RENAME if c in metrics.columns]
    df = metrics[cols].copy()
    for col in cols:
        if col != "model":
            df[col] = pd.to_numeric(df[col], errors="coerce").round(4)
    df = df.rename(columns=RENAME)
    df["模型"] = df["模型"].map(lambda m: f"{MODEL_CN.get(m, m)}（{m}）")
    return df


def render():
    render_header(
        "模型评估",
        "六个模型的网格搜索 + 分层 5 折交叉验证结果；最佳模型按训练集 CV AUC 选出，测试集仅作最终评估。",
    )
    metrics = get_metrics()
    st.metric("最佳模型（按训练集 CV AUC 选模）", get_best_model_name())
    st.subheader("模型指标总表")
    st.dataframe(_display_table(metrics), hide_index=True, width="stretch")
    st.caption("测试集为 20% 分层留出（114 例）；准确率、精确率、召回率、F1、特异度为阈值 0.5 下的结果。")

    tabs = st.tabs(["特征重要度", "交叉验证", "ROC 与混淆矩阵", "阈值分析"])
    with tabs[0]:
        chart_block(
            6, "特征重要度排行",
            "最佳模型的置换重要度（测试集 AUC 下降量），Top 15。",
        )
    with tabs[1]:
        chart_block(7, "交叉验证 AUC 箱线图", "各模型分层 5 折交叉验证 ROC-AUC 的分布。")
        chart_block(8, "模型指标对比", "各模型测试集准确率与 ROC-AUC 对比。")
    with tabs[2]:
        chart_block(9, "ROC 曲线", "各模型 ROC 曲线与 AUC。")
        chart_block(10, "混淆矩阵", "最佳模型在阈值 0.5 下的混淆矩阵；轴标签为建模标签口径（0=良性，1=恶性）。")
    with tabs[3]:
        chart_block(11, "阈值灵敏度曲线", "阈值升高时灵敏度下降、特异度上升；医疗筛查通常偏向较低阈值以降低漏诊。")
        ta = get_threshold_analysis()
        if len(ta):
            thresholds = [float(v) for v in ta["threshold"].tolist()]
            picked = st.select_slider(
                "选择判定阈值查看对应指标",
                options=thresholds,
                value=0.3 if 0.3 in thresholds else thresholds[len(thresholds) // 2],
            )
            row = ta.loc[(ta["threshold"] - picked).abs().idxmin()]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("灵敏度（召回率）", f"{float(row['sensitivity']):.1%}")
            c2.metric("特异度", f"{float(row['specificity']):.1%}")
            c3.metric("漏诊数（FN）", f"{int(row['false_negative'])} 例")
            c4.metric("误诊数（FP）", f"{int(row['false_positive'])} 例")
        else:
            st.info("threshold_analysis.csv 尚未交付。")
