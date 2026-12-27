"""B 实时生成的图表：图 12 单例特征雷达图、图 13 关键特征偏离条形图（Plotly）。"""
import plotly.graph_objects as go

from components.glossary import feature_label

# 与全站网页字体保持一致（styles.py 的 --font-sans）
FONT_FAMILY = "Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans SC, Helvetica Neue, Arial, sans-serif"


def _closed(values):
    return list(values) + list(values[:1])


def radar_figure(top, profile=None):
    """top: get_top_features 返回列表；profile: group_profile() 结果。"""
    profile = profile or {}
    raw = [str(t.get("feature", "")) for t in top]
    feats = [feature_label(x) for x in raw]
    case_z = [float(t.get("z_score", 0.0)) for t in top]
    mal = [float(profile.get(x, {}).get("malignant", 0.0)) for x in raw]
    ben = [float(profile.get(x, {}).get("benign", 0.0)) for x in raw]
    theta = _closed(feats)

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=_closed(case_z), theta=theta, fill="toself", name="该病例",
    ))
    fig.add_trace(go.Scatterpolar(r=_closed(mal), theta=theta, name="恶性组均值"))
    fig.add_trace(go.Scatterpolar(r=_closed(ben), theta=theta, name="良性组均值"))
    fig.update_layout(
        font=dict(family=FONT_FAMILY, size=13),
        polar=dict(radialaxis=dict(visible=True, title="z-score")),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=50, r=50, t=30, b=40),
        height=460,
    )
    return fig


def contribution_figure(top):
    """图 13：条形长度 = z_score（>0 高于总体均值、<0 低于），悬停含原始取值与全局重要度。

    函数名沿用 contribution_figure（契约旧称“特征贡献图”）；predict.py 不返回逐例贡献值，
    页面标题已改为“关键特征偏离条形图（z-score）”，避免误导。
    """
    raw = [str(t.get("feature", "")) for t in top]
    feats = [feature_label(x) for x in raw]
    z = [float(t.get("z_score", 0.0)) for t in top]
    colors = ["#ef4444" if v >= 0 else "#3b82f6" for v in z]
    custom = [
        [float(t.get("value", 0.0)), float(t.get("global_importance", 0.0))]
        for t in top
    ]
    fig = go.Figure(go.Bar(
        x=z, y=feats, orientation="h", marker_color=colors, customdata=custom,
        hovertemplate=(
            "%{y}<br>z-score=%{x:.2f}<br>原始取值=%{customdata[0]:.4f}"
            "<br>全局重要度=%{customdata[1]:.4f}<extra></extra>"
        ),
    ))
    fig.update_layout(
        font=dict(family=FONT_FAMILY, size=13),
        xaxis_title="标准化值 z-score（>0 高于总体均值）",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=50, r=30, t=30, b=40),
        height=460,
        shapes=[dict(
            type="line", x0=0, x1=0, y0=-0.5, y1=len(feats) - 0.5,
            line=dict(color="gray", width=1, dash="dash"),
        )],
    )
    return fig
