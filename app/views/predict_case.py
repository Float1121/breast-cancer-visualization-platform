"""单例判读：30 项特征输入 -> 恶性概率、关键特征偏离与通俗解读。"""
import streamlit as st

from components.data_loader import (
    explain,
    feature_stats,
    get_best_model_name,
    get_feature_names,
    group_profile,
    predict,
    top_features,
)
from components.glossary import feature_label
from components.live_charts import contribution_figure, radar_figure
from components.ui import render_header

TOP_K = 6


def render():
    render_header(
        "单例判读",
        "输入 30 项核形态特征，输出恶性概率、关键特征偏离情况与通俗解读（辅助理解，不构成诊断）。",
    )
    names = get_feature_names()
    stats = feature_stats()
    if not names or not stats:
        st.error("特征名或数据集缺失，无法生成输入表单。")
        return

    if "case_features" not in st.session_state:
        st.session_state["case_features"] = {n: stats[n][1] for n in names}

    with st.form("case_form", border=True):
        st.markdown("**输入 30 项特征**（默认值为数据集均值，可按病例逐项修改）")
        st.caption("特征名格式：中文（英文），如 半径均值（mean radius）。")
        cols = st.columns(3)
        inputs = {}
        for i, name in enumerate(names):
            lo, mean, hi = stats[name]
            step = (hi - lo) / 100 if hi > lo else 0.001
            with cols[i % 3]:
                inputs[name] = st.number_input(
                    feature_label(name),
                    min_value=float(lo),
                    max_value=float(hi),
                    value=float(st.session_state["case_features"].get(name, mean)),
                    step=float(step),
                    format="%.4f",
                    key=f"in_{name}",
                )
        submitted = st.form_submit_button("开始判读", type="primary")

    if submitted:
        feats = {n: float(inputs[n]) for n in names}
        st.session_state["case_features"] = feats
        with st.spinner("正在计算恶性概率与特征解释…"):
            proba = predict(feats)
            top = top_features(feats, TOP_K)
            text = explain(feats, proba, top[:5]) if proba is not None else "预测接口未就绪。"
        st.session_state["case_result"] = {"proba": proba, "top": top, "explain": text}

    result = st.session_state.get("case_result")
    if not result or result.get("proba") is None:
        st.info("调整特征后点击「开始判读」。")
        return

    proba = float(result["proba"])
    top = result["top"]
    text = result["explain"]

    threshold = st.slider(
        "判定阈值", min_value=0.05, max_value=0.95, value=0.50, step=0.05,
        help="恶性概率不低于该阈值时判为高风险；阈值只影响风险提示，不改变模型概率。",
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("恶性概率", f"{proba:.1%}")
    c2.metric("风险提示", "高风险" if proba >= threshold else "低风险", f"阈值 {threshold:.2f}")
    c3.metric("使用模型", get_best_model_name())

    left, right = st.columns(2)
    with left:
        st.subheader("图 12 · 单例特征雷达图")
        st.plotly_chart(radar_figure(top, group_profile()), width="stretch")
        st.caption("各轴为该病例相对总体均值的标准化值 z；参考曲线为良/恶性组均值。")
    with right:
        st.subheader("图 13 · 特征贡献条形图")
        st.plotly_chart(contribution_figure(top), width="stretch")
        st.caption("条形长度为 z-score（>0 高于总体均值）；悬停可看原始取值与全局置换重要度。")

    st.subheader("图 14 · 大模型解读卡片")
    with st.container(border=True):
        st.markdown(text)
    st.warning("以上为统计模型辅助解读，不构成临床诊断结论；实际判读需结合病理检查与临床信息。")
