"""导出单例判读页的静态图 12–14（charts/12_*.png 至 14_*.png），供论文与 PPT 使用。

示例病例取标准化空间内距恶性组均值最近的样本（与页面「载入示例病例（恶性）」一致）。
运行（仓库根）：.venv/Scripts/python.exe app/export_case_charts.py
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "app", ROOT / "models"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import predict  # noqa: E402  (models/predict.py)
from api.explain_api import explain_case  # noqa: E402
from components.glossary import FEATURE_CN  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CHARTS = ROOT / "charts"
TOP_K = 6


def typical_case(df, names, code=0):
    """标准化空间内距组均值最近的样本（code: 0=恶性，1=良性）。"""
    vals = df[names].to_numpy(dtype=float)
    mu = vals.mean(axis=0)
    sd = vals.std(axis=0, ddof=0)
    z = (vals - mu) / np.where(sd == 0, 1.0, sd)
    mask = df["diagnosis"].to_numpy() == code
    group = z[mask]
    dist = ((group - group.mean(axis=0)) ** 2).sum(axis=1)
    row = int(np.where(mask)[0][int(dist.argmin())])
    return {name: float(vals[row, j]) for j, name in enumerate(names)}, row


def group_profile(df, names, scaler):
    """良/恶性组均值经 scaler 标准化后的 z 值，键为特征名。"""
    benign = df.loc[df["diagnosis"] == 1, names].mean().values.reshape(1, -1)
    malignant = df.loc[df["diagnosis"] == 0, names].mean().values.reshape(1, -1)
    bz = scaler.transform(benign)[0]
    mz = scaler.transform(malignant)[0]
    return {
        n: {"benign": float(bz[i]), "malignant": float(mz[i])}
        for i, n in enumerate(names)
    }


def _two_line_label(name):
    """雷达图轴标签分两行：中文名 + (英文名)，避免极坐标标签相互挤压。"""
    cn = FEATURE_CN.get(name, "")
    return f"{cn}\n({name})" if cn else name


def radar_chart(top, profile, proba, out_path):
    labels = [_two_line_label(t["feature"]) for t in top]
    case = [float(t["z_score"]) for t in top]
    mal = [profile.get(t["feature"], {}).get("malignant", 0.0) for t in top]
    ben = [profile.get(t["feature"], {}).get("benign", 0.0) for t in top]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    case += case[:1]
    mal += mal[:1]
    ben += ben[:1]

    fig, ax = plt.subplots(figsize=(8.4, 7.6), subplot_kw=dict(polar=True))
    ax.plot(angles, case, color="#ef4444", linewidth=1.8, label="该病例")
    ax.fill(angles, case, color="#ef4444", alpha=0.15)
    ax.plot(angles, mal, color="#f59e0b", linewidth=1.5, linestyle="--", label="恶性组均值")
    ax.plot(angles, ben, color="#3b82f6", linewidth=1.5, linestyle="--", label="良性组均值")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.tick_params(axis="x", pad=12)
    ax.set_rlabel_position(28)
    ax.set_title(
        f"图 12 单例特征雷达图（典型恶性示例病例，恶性概率 {proba:.1%}）\n"
        "径向为相对总体均值的标准化值 z-score",
        fontsize=12, pad=24,
    )
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.015), fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.19, right=0.81, top=0.80, bottom=0.12)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def deviation_chart(top, proba, out_path):
    labels = [f"{FEATURE_CN.get(t['feature'], t['feature'])}（{t['feature']}）" for t in top][::-1]
    z = [float(t["z_score"]) for t in top][::-1]
    imp = [float(t.get("global_importance", 0.0)) for t in top][::-1]
    colors = ["#ef4444" if v >= 0 else "#3b82f6" for v in z]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(labels, z, color=colors)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    for i, (v, imp_v) in enumerate(zip(z, imp)):
        # 标注统一从 0 轴右侧开始（负值条形右侧为空），避免压住 y 轴标签
        tx = v + 0.04 if v >= 0 else 0.04
        ax.text(tx, i, f"z={v:+.2f}｜重要度={imp_v:.4f}", va="center", ha="left", fontsize=8)
    ax.set_xlabel("标准化值 z-score（>0 高于总体均值，<0 低于）")
    ax.set_title(f"图 13 关键特征偏离条形图（典型恶性示例病例，恶性概率 {proba:.1%}）", fontsize=12)
    lo = min(z + [0.0])
    hi = max(z + [0.0])
    ax.set_xlim(lo - 0.25 if lo < 0 else -0.2, hi + max(0.7, abs(hi) * 0.95))
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def explain_card(text, proba, out_path):
    wrapped = []
    for line in text.splitlines():
        if not line.strip():
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(line, width=54) or [line])
    body = "\n".join(wrapped)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.axis("off")
    ax.set_title(f"图 14 大模型解读卡片（典型恶性示例病例，恶性概率 {proba:.1%}）", fontsize=13, pad=14)
    ax.text(
        0.03, 0.96, body, transform=ax.transAxes, va="top", ha="left",
        fontsize=10, linespacing=1.6,
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=1.2),
    )
    ax.text(
        0.5, 0.015,
        "说明：以上为统计模型辅助解读，不构成临床诊断结论；实际判读需结合病理检查与临床信息。",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color="#64748b",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "breastcancer.csv")
    model, scaler, names, importance = predict.load_model()
    feats, row = typical_case(df, names, code=0)
    proba = predict.predict_proba(feats, model=model, names=names)
    top = predict.get_top_features(feats, top_k=TOP_K, scaler=scaler, names=names, importance=importance)
    profile = group_profile(df, names, scaler)
    text = explain_case(feats, proba, top[:5])

    radar_chart(top, profile, proba, CHARTS / "12_single_case_radar.png")
    deviation_chart(top, proba, CHARTS / "13_feature_deviation.png")
    explain_card(text, proba, CHARTS / "14_explain_card.png")
    print(f"case row={row}, proba={proba:.4f}")
    print("top features:", [t["feature"] for t in top])
    print("saved:", *(p.name for p in sorted(CHARTS.glob("1[234]_*.png"))))


if __name__ == "__main__":
    main()
