"""公共 UI 组件：页面标题与图表区块。"""
import streamlit as st

from components.data_loader import get_chart


def render_header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def chart_block(num, title, caption=None):
    st.subheader(f"图 {num:02d} · {title}")
    data = get_chart(num)
    if data is None:
        st.info(f"图 {num:02d} 尚未交付，当前为占位。")
        return
    st.image(data, width="stretch")
    if caption:
        st.caption(caption)
