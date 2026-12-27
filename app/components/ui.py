"""公共 UI 组件：页面标题与图表区块。"""
import streamlit as st

from components.data_loader import get_chart
from components.styles import inject_styles


def render_header(title):
    inject_styles()
    st.title(title)


def chart_block(num, title, caption=None):
    """图表区块：标题与图 8px 同组，区块之间由父容器 16px gap 分隔。"""
    with st.container(gap=8):
        st.subheader(f"图 {num:02d} · {title}")
        data = get_chart(num)
        if data is None:
            st.info(f"图 {num:02d} 尚未交付，当前为占位。")
            return
        st.image(data, width="stretch")
        if caption:
            st.caption(caption)
