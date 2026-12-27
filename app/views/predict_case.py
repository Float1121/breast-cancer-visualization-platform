"""单例判读：30 项特征输入 -> 恶性概率、关键特征偏离与通俗解读。

布局（单列纵深，结果优先）：
快捷开始（示例 / 自定义输入）-> 结果主卡 -> 图 13 / 12（Tab）-> 图 14 解读卡片 -> 免责声明。
自定义 30 项输入默认收起，点击才展开；提交后自动收起，让结果回到视野顶部。

间距（4px 基准）：页面边距 24；区块 / 卡片之间 16；同组 8；文字与图标 4。
"""
import streamlit as st

from components.data_loader import (
    explain_with_source,
    feature_stats,
    get_best_model_name,
    get_feature_names,
    get_model_bundle,
    get_sample_case,
    group_profile,
    predict,
    top_features,
)
from components.glossary import MODEL_CN, feature_label
from components.live_charts import contribution_figure, radar_figure
from components.ui import render_header

TOP_K = 6
KEY_INPUTS = 6

# 特征按统计量分组（10 项指标 × 均值 / 标准误 / 最差值）；特征中文名统一走 components.glossary
GROUPS = [
    ("mean", "均值特征（mean）", "细胞核整体形态的平均水平"),
    ("error", "标准误特征（error / SE）", "同一切片多个细胞核之间的变异程度"),
    ("worst", "最差特征（worst）", "体积最大/形态最异常细胞核的取值"),
]


def _parse_feature(name):
    """把 'mean radius' / 'radius error' / 'worst radius' 拆成 (统计量, 基础指标)。"""
    if name.startswith("mean "):
        return "mean", name[len("mean "):]
    if name.startswith("worst "):
        return "worst", name[len("worst "):]
    if name.endswith(" error"):
        return "error", name[:-len(" error")]
    return None, name


def _key_features(names):
    """按全局重要度取模型最关注的若干项特征，作为精简输入区默认展示。"""
    bundle = get_model_bundle()
    importance = bundle[3] if bundle and len(bundle) > 3 else {}
    if not isinstance(importance, dict):
        importance = {}
    ranked = sorted(names, key=lambda n: float(importance.get(n, 0.0)), reverse=True)
    return ranked[:KEY_INPUTS]


def _sync_input_state(names, stats):
    """面板每次打开时把 30 个输入框重置为当前病例值（缺省为数据集均值），避免沿用上次残留。"""
    if st.session_state.get("_input_synced"):
        return
    base = st.session_state.get("case_features") or {}
    for name in names:
        st.session_state[f"in_{name}"] = float(base.get(name, stats[name][1]))
    st.session_state["_input_synced"] = True


def _run_case(feats):
    """对一组 30 项特征执行预测 + 解释，并把结果写入 session_state。"""
    with st.spinner("正在计算恶性概率与特征解释…"):
        proba = predict(feats)
        top = top_features(feats, TOP_K)
        if proba is not None:
            text, source = explain_with_source(feats, proba, top[:5])
        else:
            text, source = "预测接口未就绪。", "预测接口未就绪"
    st.session_state["case_features"] = feats
    st.session_state["case_result"] = {
        "proba": proba, "top": top, "explain": text, "source": source,
    }


def _apply_preset(values, names):
    """快捷填充：写回输入框状态并立即出结果，同时收起自定义输入面板。"""
    if not values:
        return
    feats = {n: float(values[n]) for n in names}
    for n in names:
        st.session_state[f"in_{n}"] = feats[n]
    _run_case(feats)
    st.session_state["show_input"] = False
    st.session_state["_input_synced"] = False
    st.rerun()


def _toggle_input():
    st.session_state["show_input"] = not st.session_state.get("show_input", False)
    st.session_state["_input_synced"] = False


def _remember_show_all():
    """把「编辑全部 30 项」开关同步到普通键：面板收起后 widget 状态会被清理，普通键不会。"""
    st.session_state["show_all_features"] = bool(st.session_state.get("show_all_toggle", False))


def _num_input(name, stats):
    lo, mean, hi = stats[name]
    step = (hi - lo) / 100 if hi > lo else 0.001
    key = f"in_{name}"
    kwargs = {}
    if key not in st.session_state:
        # 只在没有 session_state 初值时传 value，避免 Streamlit 的「默认值 + Session State」告警
        kwargs["value"] = float((st.session_state.get("case_features") or {}).get(name, mean))
    return st.number_input(
        feature_label(name),
        min_value=float(lo),
        max_value=float(hi),
        step=float(step),
        format="%.4f",
        key=key,
        help=f"原始字段：{name}（无量纲；数据范围 {lo:.4g} ~ {hi:.4g}）",
        **kwargs,
    )


def _render_result_card(result):
    """结果主卡：恶性肿瘤概率（大号）+ 风险徽章（阈值收进弹层）+ 使用模型。"""
    proba = float(result["proba"])
    threshold = float(st.session_state.get("case_threshold", 0.50))
    high = proba >= threshold
    pill_cls = "high" if high else "low"
    pill_txt = "高风险" if high else "低风险"
    with st.container(border=True, gap=8, key="result_hero"):
        c1, c2, c3 = st.columns([1.2, 1.3, 1.1], gap=16, vertical_alignment="bottom")
        with c1:
            st.metric("恶性肿瘤概率", f"{proba:.1%}")
        with c2:
            st.markdown(
                f'<span class="risk-pill {pill_cls}">{pill_txt}</span>',
                unsafe_allow_html=True,
            )
            with st.popover(f"判定阈值 {threshold:.2f}"):
                st.slider(
                    "恶性概率 ≥ 该阈值判为高风险",
                    min_value=0.05, max_value=0.95, value=0.50, step=0.05,
                    key="case_threshold",
                )
        with c3:
            st.metric("使用模型", MODEL_CN.get(get_best_model_name(), get_best_model_name()))


def _render_charts(result):
    """图 13（条形，默认）/ 图 12（雷达）用 Tab 收纳，避免两张图重复铺开。"""
    top = result["top"]
    tab_bar, tab_radar = st.tabs([
        "图 13 · 关键特征偏离条形图（z-score）",
        "图 12 · 单例特征雷达图",
    ])
    with tab_bar:
        st.plotly_chart(contribution_figure(top), width="stretch")
    with tab_radar:
        st.plotly_chart(radar_figure(top, group_profile()), width="stretch")


def _render_input_panel(names, stats):
    """自定义输入面板：默认只露模型最关注的 6 项，打开开关可编辑全部 30 项。"""
    _sync_input_state(names, stats)
    key_names = _key_features(names)
    with st.container(border=True, gap=8, key="input_panel"):
        st.markdown("##### 自定义输入 30 项特征")
        # 开关放在 form 外：否则提交后 st.rerun 会丢掉表单内的开关状态
        show_all = st.toggle(
            "编辑全部 30 项（默认只显示模型最关注的 6 项）",
            value=bool(st.session_state.get("show_all_features", False)),
            key="show_all_toggle",
            on_change=_remember_show_all,
        )
        values = {}
        with st.form("case_form", border=False):
            if show_all:
                for group_key, group_title, group_note in GROUPS:
                    members = [n for n in names if _parse_feature(n)[0] == group_key]
                    if not members:
                        continue
                    with st.container(gap=8):
                        st.markdown(f"**{group_title}** · {group_note}")
                        with st.container(gap=16):
                            for start in range(0, len(members), 2):
                                row_cols = st.columns(2, gap=16)
                                for col, name in zip(row_cols, members[start:start + 2]):
                                    with col:
                                        values[name] = _num_input(name, stats)
            else:
                st.markdown(
                    f"模型最关注的 {len(key_names)} 项特征；其余 {len(names) - len(key_names)} 项"
                    "沿用当前取值（默认取数据集均值），打开上方开关可编辑全部。"
                )
                with st.container(gap=16):
                    for start in range(0, len(key_names), 2):
                        row_cols = st.columns(2, gap=16)
                        for col, name in zip(row_cols, key_names[start:start + 2]):
                            with col:
                                values[name] = _num_input(name, stats)
            submitted = st.form_submit_button("开始判读", type="primary", width="stretch")
        if submitted:
            base = st.session_state.get("case_features") or {}
            feats = {
                n: float(values.get(n, base.get(n, stats[n][1])))
                for n in names
            }
            _run_case(feats)
            st.session_state["show_input"] = False
            st.session_state["_input_synced"] = False
            st.rerun()


def render():
    render_header("单例判读")
    names = get_feature_names()
    stats = feature_stats()
    if not names or not stats:
        st.error("特征名或数据集缺失，无法生成输入表单。")
        return

    if "case_features" not in st.session_state:
        st.session_state["case_features"] = {n: stats[n][1] for n in names}

    show_input = bool(st.session_state.get("show_input", False))
    with st.container(gap=8):
        st.subheader("快速开始")
        q = st.columns([1, 1, 1, 1.35], gap=16)
        if q[0].button("恶性示例", width="stretch", help="载入一例典型恶性样本（模型恶性概率 99.9%）"):
            _apply_preset(get_sample_case("malignant"), names)
        if q[1].button("良性示例", width="stretch", help="载入一例典型良性样本（模型恶性概率 0.6%）"):
            _apply_preset(get_sample_case("benign"), names)
        if q[2].button("均值基线", width="stretch", help="将 30 项特征全部填为数据集均值"):
            _apply_preset({n: stats[n][1] for n in names}, names)
        q[3].button(
            "收起自定义输入" if show_input else "自定义 30 项输入",
            width="stretch",
            on_click=_toggle_input,
            help="展开 / 收起 30 项特征输入表单；提交后自动收起并展示结果",
        )

    if show_input:
        _render_input_panel(names, stats)

    result = st.session_state.get("case_result")
    has_result = bool(result and result.get("proba") is not None)

    if has_result:
        _render_result_card(result)
        with st.container(gap=8):
            _render_charts(result)
        with st.container(gap=8):
            source_short = str(result.get("source", "—")).split("（")[0].strip() or "—"
            st.subheader(f"图 14 · 大模型解读卡片（解读来源：{source_short}）")
            with st.container(border=True, gap=8, key="fig14_card"):
                st.markdown(result["explain"])
    else:
        st.info("点击上方示例按钮即可查看判读结果，或展开「自定义 30 项输入」填写特征后点击「开始判读」。")

    st.warning("以上为统计模型辅助解读，不构成临床诊断结论；实际判读需结合病理检查与临床信息。")
