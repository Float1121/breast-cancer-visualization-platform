"""特征探索：相关性、显著性与 PCA 降维。"""
import streamlit as st

from components.ui import chart_block, render_header


def render():
    render_header(
        "特征探索",
        "相关性热图、组间差异显著性与 PCA 降维散点（基于全部 30 个特征，未做特征筛选）。",
    )
    chart_block(
        3, "相关性热图",
        "半径、周长、面积及其 worst 版本高度相关，存在明显共线性簇。",
    )
    col1, col2 = st.columns(2)
    with col1:
        chart_block(
            4, "显著性 p 值图",
            "Mann-Whitney U 双侧检验的 -log10(p)：30 个特征中 27 个在 p<0.05 水平显著。",
        )
    with col2:
        chart_block(
            5, "PCA 散点图",
            "标准化后前两个主成分累计解释方差 63.2%；两类已有分界但仍有重叠。",
        )
    st.info("探索性分析使用全部 30 个特征；模型侧的全局特征重要度由置换重要度给出（见模型评估页图 06）。")
