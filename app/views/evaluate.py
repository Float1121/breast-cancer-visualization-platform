"""模型评估：六模型指标对比、交叉验证、ROC/混淆矩阵与阈值权衡。"""
import pandas as pd
import streamlit as st

from components.data_loader import (
    get_best_model_name,
    get_metrics,
    get_threshold_analysis,
)
from components.glossary import MODEL_CN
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

# metrics.csv 中取值 0~1 的比率列，表格里统一按百分比显示
RATIO_COLS = [
    "测试准确率", "ROC-AUC", "精确率", "召回率", "F1", "特异度",
    "CV AUC 均值", "CV AUC 标准差",
]


def _display_table(metrics):
    cols = [c for c in RENAME if c in metrics.columns]
    df = metrics[cols].copy()
    for col in cols:
        if col != "model":
            df[col] = pd.to_numeric(df[col], errors="coerce").round(4)
    df = df.rename(columns=RENAME)
    df["模型"] = df["模型"].map(lambda m: f"{MODEL_CN.get(m, m)}（{m}）")
    return df


def _threshold_snapshot(metrics):
    """阈值 0.5 下的 (灵敏度, 特异度, 漏诊 FN, 误诊 FP)；优先取 threshold_analysis.csv。"""
    ta = get_threshold_analysis()
    need = {"threshold", "sensitivity", "specificity", "false_negative", "false_positive"}
    if len(ta) and need <= set(ta.columns):
        row = ta.loc[(ta["threshold"].astype(float) - 0.5).abs().idxmin()]
        return (
            float(row["sensitivity"]),
            float(row["specificity"]),
            int(row["false_negative"]),
            int(row["false_positive"]),
        )
    if len(metrics):
        name = get_best_model_name()
        hit = metrics.loc[metrics["model"] == name]
        row = hit.iloc[0] if len(hit) else metrics.iloc[0]
        try:
            return float(row["recall"]), float(row["specificity"]), None, None
        except Exception:
            pass
    return None, None, None, None


def render():
    render_header(
        "模型评估",
        "六个模型的网格搜索 + 分层 5 折交叉验证结果；最佳模型按训练集 CV AUC 选出，测试集仅作最终评估。",
    )
    metrics = get_metrics()
    sens, spec, fn, fp = _threshold_snapshot(metrics)

    # 顶部一屏可见：最佳模型 + 阈值 0.5 下的医疗关键指标
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("最佳模型（按 CV AUC）", get_best_model_name())
    c2.metric("灵敏度 @0.5", f"{sens:.1%}" if sens is not None else "—")
    c3.metric("特异度 @0.5", f"{spec:.1%}" if spec is not None else "—")
    c4.metric("漏诊 FN @0.5", f"{fn} 例" if fn is not None else "—")
    c5.metric("误诊 FP @0.5", f"{fp} 例" if fp is not None else "—")
    st.caption(
        "医疗筛查优先控制漏诊（FN）；下方「阈值分析」标签页可拖动阈值查看灵敏度 / 特异度与漏诊 / 误诊的取舍。"
    )

    st.subheader("模型指标总表")
    df = _display_table(metrics)
    column_config = {
        col: st.column_config.NumberColumn(col, format="percent")
        for col in RATIO_COLS
        if col in df.columns
    }
    if "训练耗时(s)" in df.columns:
        column_config["训练耗时(s)"] = st.column_config.NumberColumn("训练耗时(s)", format="%.2f")
    st.dataframe(df, hide_index=True, width="stretch", column_config=column_config)
    st.caption(
        "比率列在 metrics.csv 中为 0~1 小数，表格统一以百分比显示；训练耗时为秒。"
        "测试集为 20% 分层留出（114 例），各项比率取阈值 0.5 下的结果。"
    )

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
