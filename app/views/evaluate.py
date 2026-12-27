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
    render_header("模型评估")
    metrics = get_metrics()
    sens, spec, fn, fp = _threshold_snapshot(metrics)

    # 顶部一屏可见：最佳模型 + 阈值 0.5 下的医疗关键指标
    c1, c2, c3, c4, c5 = st.columns(5, gap=16)
    c1.metric(
        "最佳模型", MODEL_CN.get(get_best_model_name(), get_best_model_name()),
        help="按 5 折交叉验证 AUC 选择",
    )
    c2.metric(
        "灵敏度", f"{sens:.1%}" if sens is not None else "—",
        help="阈值 0.5 下：真实恶性中被判为恶性的比例（召回率）",
    )
    c3.metric(
        "特异度", f"{spec:.1%}" if spec is not None else "—",
        help="阈值 0.5 下：真实良性中被判为良性的比例",
    )
    c4.metric(
        "漏诊数", f"{fn} 例" if fn is not None else "—",
        help="阈值 0.5 下：实际恶性、被判为良性的例数（FN）",
    )
    c5.metric(
        "误诊数", f"{fp} 例" if fp is not None else "—",
        help="阈值 0.5 下：实际良性、被判为恶性的例数（FP）",
    )

    with st.container(gap=8):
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

    tabs = st.tabs(["特征重要度", "交叉验证", "ROC 与混淆矩阵", "阈值分析"])
    with tabs[0]:
        chart_block(6, "特征重要度排行")
    with tabs[1]:
        chart_block(7, "交叉验证 AUC 箱线图")
        chart_block(8, "模型指标对比")
    with tabs[2]:
        chart_block(9, "ROC 曲线")
        chart_block(10, "混淆矩阵")
    with tabs[3]:
        chart_block(11, "阈值灵敏度曲线")
        ta = get_threshold_analysis()
        if len(ta):
            thresholds = [float(v) for v in ta["threshold"].tolist()]
            with st.container(gap=8):
                picked = st.select_slider(
                    "选择判定阈值查看对应指标",
                    options=thresholds,
                    value=0.3 if 0.3 in thresholds else thresholds[len(thresholds) // 2],
                )
                row = ta.loc[(ta["threshold"] - picked).abs().idxmin()]
                c1, c2, c3, c4 = st.columns(4, gap=16)
                c1.metric("灵敏度", f"{float(row['sensitivity']):.1%}")
                c2.metric("特异度", f"{float(row['specificity']):.1%}")
                c3.metric("漏诊数", f"{int(row['false_negative'])} 例")
                c4.metric("误诊数", f"{int(row['false_positive'])} 例")
        else:
            st.info("threshold_analysis.csv 尚未交付。")
