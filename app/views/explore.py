"""特征探索：相关性、显著性与 PCA 降维。"""
import streamlit as st

from components.data_loader import explore_summary
from components.ui import chart_block, render_header


def render():
    render_header("特征探索")
    summary = explore_summary()
    n_feat = summary.get("n_features") or 0
    if n_feat:
        c1, c2, c3, c4 = st.columns(4, gap=16)
        c1.metric(
            "特征数", f"{n_feat} 个",
            help="10 项形态指标 × 均值 / 标准误 / 最差值 3 种统计量",
        )
        c2.metric(
            "显著特征",
            f"{summary['n_significant']} / {n_feat}",
            help=(
                "组间差异 p<0.05 的特征数（Mann-Whitney U 检验）；"
                f"不显著 {n_feat - summary['n_significant']} 个"
            ),
        )
        c3.metric(
            "PCA 累计方差", f"{summary['pca_var']:.1%}",
            help="前两主成分 PC1 + PC2 的累计解释方差比例",
        )
        total_pairs = n_feat * (n_feat - 1) // 2
        c4.metric(
            "强相关特征对",
            f"{summary['n_strong_pairs']} 对",
            help=f"30 个特征两两相关系数 |r| ≥ 0.9 的对数（共 {total_pairs} 对）",
        )

    chart_block(3, "相关性热图")
    col1, col2 = st.columns(2, gap=16)
    with col1:
        chart_block(4, "显著性 p 值图")
    with col2:
        chart_block(5, "PCA 散点图")
    st.info("探索性分析使用全部 30 个特征；模型侧的全局特征重要度由置换重要度给出（见模型评估页图 06）。")
