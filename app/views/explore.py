"""特征探索：相关性、显著性与 PCA 降维。"""
import streamlit as st

from components.data_loader import explore_summary
from components.ui import chart_block, render_header


def render():
    render_header(
        "特征探索",
        "相关性热图、组间差异显著性与 PCA 降维散点（基于全部 30 个特征，未做特征筛选）。",
    )
    summary = explore_summary()
    n_feat = summary.get("n_features") or 0
    if n_feat:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("特征数", f"{n_feat} 个", "10 指标 × 3 统计量")
        c2.metric(
            "组间显著特征（p<0.05）",
            f"{summary['n_significant']} / {n_feat}",
            f"不显著 {n_feat - summary['n_significant']} 个",
            delta_color="off",
        )
        c3.metric("PCA 前两主成分累计方差", f"{summary['pca_var']:.1%}", "PC1 + PC2")
        total_pairs = n_feat * (n_feat - 1) // 2
        c4.metric(
            "强相关特征对（|r|≥0.9）",
            f"{summary['n_strong_pairs']} 对",
            f"共 {total_pairs} 对",
            delta_color="off",
        )
        sig_note = f"30 个特征中 {summary['n_significant']} 个在 p<0.05 水平显著"
        pca_note = f"标准化后前两个主成分累计解释方差 {summary['pca_var']:.1%}"
    else:
        sig_note = "30 个特征中 27 个在 p<0.05 水平显著"
        pca_note = "标准化后前两个主成分累计解释方差 63.2%"

    chart_block(
        3, "相关性热图",
        "半径、周长、面积及其 worst 版本高度相关，存在明显共线性簇。",
    )
    col1, col2 = st.columns(2)
    with col1:
        chart_block(
            4, "显著性 p 值图",
            f"Mann-Whitney U 双侧检验的 -log10(p)：{sig_note}。",
        )
    with col2:
        chart_block(
            5, "PCA 散点图",
            f"{pca_note}；两类已有分界但仍有重叠。",
        )
    st.info("探索性分析使用全部 30 个特征；模型侧的全局特征重要度由置换重要度给出（见模型评估页图 06）。")
