"""WDBC 数据说明与前 5 张探索性图表（01-05）。

运行：python models/eda.py
输出：charts/01-05 五张图表，docs/数据说明.md，data/cleaned.csv
标签口径沿用 CSV：0 = 恶性，1 = 良性；图表按此标注。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "breastcancer.csv"
CHART_DIR = ROOT / "charts"
DOC_DIR = ROOT / "docs"
from feature_labels import feature_label
FEATURE_GROUPS = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave points", "symmetry",
    "fractal dimension",
]


def save_fig(name):
    plt.tight_layout()
    plt.savefig(CHART_DIR / name, dpi=160)
    plt.close()
    print("chart ->", name)


def main():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA)
    features = [c for c in df.columns if c != "diagnosis"]
    y = df["diagnosis"].values.astype(int)
    n_mal, n_ben = int((y == 0).sum()), int((y == 1).sum())
    missing = int(df.isna().sum().sum())
    dup = int(df.duplicated().sum())

    # 01 类别分布
    plt.figure(figsize=(6, 4.5))
    bars = plt.bar(["良性", "恶性"], [n_ben, n_mal], color=["#60a5fa", "#f87171"])
    for b, v in zip(bars, [n_ben, n_mal]):
        plt.text(b.get_x() + b.get_width() / 2, v + 4, f"{v}\n({v/len(df)*100:.1f}%)",
                 ha="center", fontsize=11)
    plt.ylim(0, max(n_ben, n_mal) * 1.2)
    plt.ylabel("样本数")
    plt.title("WDBC 数据集良恶性类别分布（n=569）")
    plt.grid(axis="y", alpha=0.3)
    save_fig("01_class_distribution.png")

    # 02 代表性特征分组箱线图
    picked = ["mean radius", "mean texture", "mean area",
              "mean concavity", "worst radius", "worst smoothness"]
    picked_cn = ["半径均值", "纹理均值", "面积均值",
                 "凹度均值", "最差半径", "最差光滑度"]
    plt.figure(figsize=(11, 7))
    for i, col in enumerate(picked, 1):
        plt.subplot(2, 3, i)
        g0 = df.loc[y == 0, col]
        g1 = df.loc[y == 1, col]
        plt.boxplot([g0.values, g1.values], tick_labels=["恶性", "良性"],
                    showfliers=False, patch_artist=True,
                    boxprops=dict(facecolor="#dbeafe"))
        plt.title(f"{picked_cn[i - 1]}（{picked[i - 1]}）", fontsize=10)
        plt.grid(axis="y", alpha=0.3)
    plt.suptitle("代表性核形态特征的良恶性分布对比", fontsize=13)
    save_fig("02_feature_boxplots.png")

    # 03 相关性热图
    corr = df[features].corr()
    plt.figure(figsize=(11, 9))
    im = plt.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [feature_label(c) for c in features]
    plt.xticks(range(30), labels, rotation=90, fontsize=6)
    plt.yticks(range(30), labels, fontsize=6)
    plt.colorbar(im, fraction=0.046, label="皮尔逊相关系数")
    plt.title("30 个特征的相关性热图")
    save_fig("03_correlation_heatmap.png")

    # 04 显著性检验（Mann-Whitney U，双侧）
    pvals = {}
    for col in features:
        _, p = mannwhitneyu(df.loc[y == 0, col], df.loc[y == 1, col],
                            alternative="two-sided")
        pvals[col] = p
    logp = pd.Series({k: -np.log10(max(v, 1e-300)) for k, v in pvals.items()})
    logp = logp.sort_values(ascending=False)
    plt.figure(figsize=(9, 8))
    ylabels = [feature_label(x) for x in logp.index[::-1]]
    plt.barh(logp.index[::-1], logp.values[::-1], color="#3b82f6")
    plt.yticks(range(len(ylabels)), ylabels, fontsize=7)
    plt.axvline(-np.log10(0.05), color="#ef4444", linestyle="--",
                linewidth=1, label="p=0.05")
    plt.xlabel("-log10(p)   曼-惠特尼 U 检验（双侧）")
    plt.title("30 个特征的良恶性组间差异显著性")
    plt.legend()
    plt.grid(axis="x", alpha=0.3)
    save_fig("04_significance_pvalues.png")

    # 05 PCA 散点图
    z = StandardScaler().fit_transform(df[features].values)
    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(z)
    plt.figure(figsize=(8, 6))
    plt.scatter(proj[y == 1, 0], proj[y == 1, 1], s=22, alpha=0.7,
                label="良性", color="#60a5fa")
    plt.scatter(proj[y == 0, 0], proj[y == 0, 1], s=22, alpha=0.7,
                label="恶性", color="#f87171")
    plt.xlabel(f"PC1（解释方差 {pca.explained_variance_ratio_[0]*100:.1f}%）")
    plt.ylabel(f"PC2（解释方差 {pca.explained_variance_ratio_[1]*100:.1f}%）")
    plt.title("标准化后 30 维特征的主成分分析（PCA）降维散点图")
    plt.legend()
    plt.grid(alpha=0.3)
    save_fig("05_pca_scatter.png")

    # 清洗后数据（原数据无缺失、无重复，仅补显式标签列）
    cleaned = df.copy()
    cleaned["diagnosis_label"] = np.where(cleaned["diagnosis"] == 0, "恶性", "良性")
    cleaned.to_csv(ROOT / "data" / "cleaned.csv", index=False, encoding="utf-8-sig")

    # 数据说明文档
    sig = sum(1 for v in pvals.values() if v < 0.05)
    top = logp.head(8)
    lines = [
        "# 数据说明",
        "",
        "## 来源与规模",
        "",
        "- 数据集：UCI Machine Learning Repository，Breast Cancer Wisconsin (Diagnostic)，DOI 10.24432/C5DW2B。",
        "- 原始出处：Street W N, Wolberg W H, Mangasarian O L. Nuclear feature extraction for breast tumor diagnosis. SPIE, 1993, 1905: 861-870. DOI: 10.1117/12.148698。",
        f"- 本地文件：`data/breastcancer.csv`，{df.shape[0]} 行 × {df.shape[1]} 列；30 个数值特征 + `diagnosis` 标签列。",
        f"- 标签编码沿用 sklearn 版本：0 = 恶性（{n_mal} 例，{n_mal/len(df)*100:.1f}%），1 = 良性（{n_ben} 例，{n_ben/len(df)*100:.1f}%）。建模时统一转为 1 代表恶性作为正类。",
        "",
        "## 特征构造",
        "",
        "10 项细胞核形态指标各取 3 种统计量，共 30 列。",
        "",
        "| 10 项指标 | 3 种统计量 |",
        "|---|---|",
        "| radius 半径、texture 纹理、perimeter 周长、area 面积、smoothness 光滑度、compactness 致密性、concavity 凹度、concave points 凹点数、symmetry 对称性、fractal dimension 分形维数 | mean 均值、standard error 标准误、worst 最差值 |",
        "",
        "## 数据质量检查",
        "",
        f"- 缺失值：{missing} 个。",
        f"- 重复行：{dup} 行。",
        "- 30 个特征均为连续数值，无需类别编码；原数据不含 id 列。",
        f"- 清洗后文件 `data/cleaned.csv` 仅追加 `diagnosis_label` 文本列，数值内容不变。",
        "",
        "## 探索性分析",
        "",
        "- 标准化只在训练集上拟合，再由 Pipeline 应用，避免数据泄漏。",
        "- 组间差异用 Mann-Whitney U 双侧检验，不预设正态分布。",
        f"- 30 个特征中 {sig} 个在 p<0.05 水平上良恶性组间差异显著。",
        f"- PCA 前两主成分累计解释方差 {(pca.explained_variance_ratio_[0]+pca.explained_variance_ratio_[1])*100:.1f}%。",
        "- 可视化分析使用全部 30 个特征，未做特征筛选；模型侧的全局重要度由置换重要度给出。",
        "",
        "### 组间差异最显著的 8 个特征（-log10 p）",
        "",
        "| 特征 | -log10(p) |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v:.1f} |" for k, v in top.items()]
    lines += ["", "## 边界", "",
              "本数据集为从细针抽吸病理图像中预先提取的核形态数值特征，不含原始图像，任务为当前肿块良恶性的同期分类，不用于复发、预后或未来患病风险预测。"]
    (DOC_DIR / "数据说明.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("doc -> 数据说明.md, data -> cleaned.csv")


if __name__ == "__main__":
    main()
