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

import os

import streamlit as st

st.set_page_config(
    page_title="乳腺癌诊断数据智能分析平台",
    page_icon=":material/biotech:",
    layout="wide",
)


def _bridge_secrets():
    """把 Streamlit Secrets 注入环境变量，供 explain_api 读取。

    云端在 Secrets 面板填写 [llm] 段的 api_key / base_url / model；
    本地未配置时跳过，接口自动回退本地模板。
    """
    try:
        sec = st.secrets
        mapping = {
            "LLM_API_KEY": ("llm", "api_key"),
            "LLM_BASE_URL": ("llm", "base_url"),
            "LLM_MODEL": ("llm", "model"),
        }
        for env_key, (section, key) in mapping.items():
            if os.environ.get(env_key):
                continue
            try:
                val = sec.get(section, {}).get(key) if hasattr(sec, "get") else sec[section][key]
            except Exception:
                val = None
            if val:
                os.environ[env_key] = str(val)
    except Exception:
        pass


_bridge_secrets()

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
    if st.button("重新加载数据", width="stretch", help="清空缓存并重新读取 charts/、metrics.csv 与模型"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

nav.run()
