"""全局间距体系与基础样式（4px 基准）。

刻度（全部为 4 的倍数，由外到内层层递减）：
    --sp-1  4px   文字与图标、标签与输入框、指标名与数值
    --sp-2  8px   标题与它对应的内容（同组：区块标题 -> 图 / 表格 / 表单）
    --sp-4  16px  同一区块内的栅格列间距（并排的图、并排的输入框）
    --sp-6  24px  页面边距、页面主标题 -> 第一个区块
    --sp-8  32px  区块与区块之间（页面内一级分组的分隔）、页面底部留白

三级层级：
    页面标题 -> 首区块   24px（主标题与内容同属一组，但比区块之间紧一档）
    区块   -> 区块       32px（指标行 / 一组图 / 表 / 提示条之间最大）
    标题   -> 其下内容   8px （区块内部，标题紧贴自己描述的内容）

真实视觉间距 = gap + 元素自身 margin/padding/line-height；
Streamlit 默认给标题带 padding、给 Markdown 容器带 -16px 负边距，
会抵消或放大 gap，因此这里统一清零后再由 layout 的 gap 精确控制。
"""
import streamlit as st

SPACING_CSS = """
<style>
:root {
  --sp-1: 4px;
  --sp-2: 8px;
  --sp-4: 16px;
  --sp-6: 24px;
  --sp-8: 32px;

  /* 全站统一字体：西文用 Segoe UI，中文回退到微软雅黑 / 苹方 / 思源黑体 */
  --font-sans: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC",
               "Helvetica Neue", Arial, sans-serif;

  /* 全站统一卡片配色 */
  --card-bg: #f8fafc;
  --card-border: #e2e8f0;
  --card-radius: 12px;
}

/* 0) 统一全站字体：网页正文、标题、指标、按钮、输入框、图表文字（不覆盖图标字体） */
html, body, .stApp, .stApp button, .stApp input, .stApp textarea, .stApp select,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp label, .stApp a, .stApp th, .stApp td,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stAlertContainer"],
.stApp .stPlotlyChart svg text, .stApp [data-testid="stPlotlyChart"] svg text,
.stApp .stMermaidChart svg text, .stApp [data-testid="stMermaidChart"] svg text,
.stApp .stMermaidChart svg foreignObject *,
.stApp [data-testid="stMermaidChart"] svg foreignObject * {
  font-family: var(--font-sans) !important;
}

/* 1) 承载 <style> 的元素容器不参与布局，避免在页面顶部多出一个 16px 的空块 */
[data-testid="stElementContainer"]:has(style) {
  display: none !important;
}

/* 2) 页面边距：统一 24px。
     顶部工具栏（Deploy / 侧边栏收起按钮）固定悬浮高 3.75rem = 60px，
     所以 padding-top = 60 + 24，保证标题到顶栏下沿的真实视觉间距为 24px。 */
[data-testid="stMainBlockContainer"] {
  padding: calc(3.75rem + var(--sp-6)) var(--sp-6) var(--sp-8) !important;
}

/* 2) 清零标题与 Markdown 的默认 padding / 负 margin，让实际间距 = 容器 gap */
.stMain h1, .stMain h2, .stMain h3,
.stMain h4, .stMain h5, .stMain h6 {
  padding: 0 !important;
  margin: 0 !important;
}
[data-testid="stMarkdownContainer"] {
  margin: 0 !important;
}

/* 2.5) 页面级层级间距（三级）：区块之间 32px，页面主标题 -> 首区块 24px，标题 -> 内容 8px（由 gap=8 容器保证） */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
  gap: var(--sp-8) !important;
}
/* 主标题与第一个区块同属"页面开头"一组，比区块之间紧一档：32 - 8 = 24 */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(h1) {
  margin-bottom: calc(var(--sp-2) * -1) !important;
}
/* Tab 内的多个区块（如模型评估页的图 07 / 图 08）同样按 32px 分隔 */
[data-testid="stTabPanel"] > [data-testid="stVerticalBlock"] {
  gap: var(--sp-8) !important;
}

/* 2.6) 元素悬停工具条（图片全屏按钮等）默认 top:-16px 会浮到区块标题那一行，
       与相邻列的标题撞在一起造成错位，这里收回元素内部右上角 */
.stMain .stElementToolbar {
  top: var(--sp-2) !important;
  right: var(--sp-2) !important;
}

/* 3) 指标卡：标签与数值紧邻 4px，去掉数值自带 padding */
[data-testid="stMetric"] > div {
  display: flex;
  flex-direction: column;
  gap: var(--sp-1);
}
[data-testid="stMetricLabel"] p {
  line-height: 1.4;
}
[data-testid="stMetricValue"] {
  padding: 0 !important;
  line-height: 1.15;
}

/* 4) 文字与图标：4px（侧边栏导航、按钮、下载按钮、表单标签与帮助图标） */
[data-testid="stSidebarNavLink"] {
  gap: var(--sp-1) !important;
}
.stButton button,
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button {
  gap: var(--sp-1) !important;
}
[data-testid="stWidgetLabel"] {
  gap: var(--sp-1) !important;
}
/* 帮助图标紧跟标签文字（Streamlit 默认把它推到整行最右端） */
[data-testid="stWidgetLabel"] > div:has(> [data-testid="stTooltipIcon"]) {
  flex: 0 0 auto !important;
  justify-content: flex-start !important;
}

/* 5) 卡片内边距：16px（默认 15px 是靠 1px 边框凑数，改为整档） */
[data-testid="stForm"] {
  padding: var(--sp-4) !important;
}
.st-key-fig14_card,
.st-key-result_hero,
.st-key-input_panel {
  padding: var(--sp-4) !important;
}
/* 统一卡片底色 / 描边 / 圆角：结果主卡、输入面板、解读卡 */
.st-key-fig14_card,
.st-key-result_hero,
.st-key-input_panel {
  background: var(--card-bg) !important;
  border: 1px solid var(--card-border) !important;
  border-radius: var(--card-radius) !important;
}
/* 提示条（info / warning / error）与卡片同一套底色与描边，仅保留图标与文字语义色 */
[data-testid="stAlertContainer"] {
  background: var(--card-bg) !important;
  border: 1px solid var(--card-border) !important;
  border-radius: var(--card-radius) !important;
  padding: var(--sp-4) !important;
}
/* 输入面板自带边框，内部 form 不再重复内边距 */
.st-key-input_panel [data-testid="stForm"] {
  padding: 0 !important;
}

/* 6) 单例判读结果主卡：概率数字放大、风险徽章（固定浅色底 + 深色字，明暗主题都可读） */
.st-key-result_hero [data-testid="stMetricValue"] {
  font-size: 2.5rem;
  font-weight: 700;
  line-height: 1.1;
}
.risk-pill {
  display: inline-block;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 1.05rem;
  font-weight: 600;
  line-height: 1.4;
}
.risk-pill.high {
  background: #fee2e2;
  color: #b91c1c;
}
.risk-pill.low {
  background: #dcfce7;
  color: #15803d;
}

/* 6) Tabs：标签栏与内容区之间 8px（默认 16px） */
[data-testid="stTabPanel"] {
  padding-top: var(--sp-2) !important;
}

/* 7) 侧边栏：左右 16px、上下 24px，与页面 24px 基准对齐 */
[data-testid="stSidebarUserContent"] {
  padding: var(--sp-6) var(--sp-4) var(--sp-8) !important;
}
</style>
"""


def inject_styles():
    """在每次脚本运行时注入间距样式（由 render_header 统一调用）。"""
    st.markdown(SPACING_CSS, unsafe_allow_html=True)
