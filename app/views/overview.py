"""首页概览：课题说明、类别分布、良恶性整体差异。"""
import streamlit as st

from components.data_loader import get_raw_data
from components.ui import chart_block, render_header


def render():
    render_header(
        "首页概览",
        "课题说明、类别分布与良恶性整体差异。数据来源：UCI WDBC（569 例，30 项核形态特征）。",
    )
    df = get_raw_data()
    if df is None:
        st.error("data/breastcancer.csv 缺失，无法计算概览指标。")
        return

    n = len(df)
    n_mal = int((df["diagnosis"] == 0).sum())
    n_ben = int((df["diagnosis"] == 1).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("样本总数", f"{n} 例")
    c2.metric("特征数", "30 项")
    c3.metric("恶性（原始标签 0）", f"{n_mal} 例", f"{n_mal / n:.1%}")
    c4.metric("良性（原始标签 1）", f"{n_ben} 例", f"{n_ben / n:.1%}")
    st.caption("标签口径：原始 CSV 中 0=恶性、1=良性；建模时统一转为 1=恶性作为正类（见 docs/数据说明.md）。")

    col1, col2 = st.columns([1.1, 1])
    with col1:
        chart_block(1, "类别分布", "良性 357 例（62.7%），恶性 212 例（37.3%），存在类别不平衡。")
    with col2:
        st.subheader("怎么读这页")
        st.markdown(
            "- 类别不平衡意味着不能只看准确率，模型评估页会重点看召回率与漏诊数。\n"
            "- 恶性组在 worst radius、mean concavity 等核形态指标上整体偏高，这是后续模型可分的依据。\n"
            "- 数据质量：无缺失值、无重复行；30 个特征中 27 个在 p<0.05 水平上良恶性差异显著。"
        )
    chart_block(2, "代表性特征箱线图", "六个代表性特征在良/恶性两组上的分布对比（每个子图左为恶性、右为良性）。")
