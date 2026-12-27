"""首页概览：课题说明、类别分布、良恶性整体差异。"""
import streamlit as st

from components.data_loader import get_raw_data
from components.ui import chart_block, render_header


def render():
    render_header("首页概览")
    df = get_raw_data()
    if df is None:
        st.error("data/breastcancer.csv 缺失，无法计算概览指标。")
        return

    n = len(df)
    n_mal = int((df["diagnosis"] == 0).sum())
    n_ben = int((df["diagnosis"] == 1).sum())
    c1, c2, c3, c4 = st.columns(4, gap=16)
    c1.metric("样本总数", f"{n} 例")
    c2.metric("特征数", "30 项")
    c3.metric(
        "恶性样本", f"{n_mal} 例",
        help=f"原始标签 0 为恶性，占 {n_mal / n:.1%}",
    )
    c4.metric(
        "良性样本", f"{n_ben} 例",
        help=f"原始标签 1 为良性，占 {n_ben / n:.1%}",
    )

    col1, col2 = st.columns([1.1, 1], gap=16)
    with col1:
        chart_block(1, "类别分布")
    with col2:
        with st.container(gap=8):
            st.subheader("怎么读这页")
            st.markdown(
                "- 类别不平衡意味着不能只看准确率，模型评估页会重点看召回率与漏诊数。\n"
                "- 恶性组在最差半径（worst radius）、凹度均值（mean concavity）等核形态指标上整体偏高，这是后续模型可分的依据。\n"
                "- 数据质量：无缺失值、无重复行；30 个特征中 27 个在 p<0.05 水平上良恶性差异显著。"
            )
    chart_block(2, "代表性特征箱线图")
