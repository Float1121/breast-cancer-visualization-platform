"""乳腺癌诊断数据智能分析平台 —— Streamlit 入口。

运行（在仓库根目录）：
    .venv/Scripts/python.exe -m streamlit run app/main.py
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _p in (ROOT, APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import streamlit as st

st.set_page_config(
    page_title="乳腺癌诊断数据智能分析平台",
    page_icon=":material/biotech:",
    layout="wide",
)

from components.data_loader import deliverables_status
from views.evaluate import render as evaluate_page
from views.explore import render as explore_page
from views.literature import render as literature_page
from views.overview import render as overview_page
from views.predict_case import render as predict_page

PAGES = [
    st.Page(overview_page, title="首页概览", icon=":material/home:", url_path="overview", default=True),
    st.Page(explore_page, title="特征探索", icon=":material/search:", url_path="explore"),
    st.Page(evaluate_page, title="模型评估", icon=":material/bar_chart:", url_path="evaluate"),
    st.Page(predict_page, title="单例判读", icon=":material/biotech:", url_path="predict"),
    st.Page(literature_page, title="文献对照", icon=":material/menu_book:", url_path="literature"),
]

nav = st.navigation(PAGES)

with st.sidebar:
    st.markdown("### 数据源状态")
    status = deliverables_status()
    ready = sum(1 for v in status.values() if v)
    st.caption(f"A 交付物就绪：{ready}/{len(status)}")
    if ready == len(status):
        st.success("全部交付物已接入")
    else:
        missing = [k for k, v in status.items() if not v]
        st.warning("缺失项使用占位：" + "、".join(missing[:6]))

nav.run()
