"""WDBC 多模型对比训练，对齐 Ahmed et al. (2025) PLOS ONE 第一阶段口径。

运行：python models/train.py
输出：models/model.pkl, scaler.pkl, feature_names.json, metrics.csv,
      threshold_analysis.csv 及 charts/06-11 六张图表。
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from feature_labels import feature_label
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "breastcancer.csv"
MODEL_DIR = ROOT / "models"
CHART_DIR = ROOT / "charts"
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def build_models():
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=5000, random_state=SEED),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]},
        ),
        "SVC": (
            SVC(probability=True, random_state=SEED),
            {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=SEED),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 10],
             "clf__min_samples_leaf": [1, 2]},
        ),
        "XGBoost": (
            XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=4),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [2, 4],
             "clf__learning_rate": [0.05, 0.1]},
        ),
        "MLP": (
            MLPClassifier(max_iter=1500, random_state=SEED),
            {"clf__hidden_layer_sizes": [(64,), (64, 32)], "clf__alpha": [0.001, 0.01]},
        ),
    }


def save_fig(name):
    path = CHART_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    print("chart ->", path.name)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA)
    features = [c for c in df.columns if c != "diagnosis"]
    X = df[features].values
    # CSV 沿用 sklearn 编码：0 = 恶性(malignant)，1 = 良性(benign)
    # 统一转为 1 = 恶性作为正类，便于计算灵敏度与漏诊数
    y = (df["diagnosis"].values.astype(int) == 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"data: {df.shape}, train={len(y_train)}, test={len(y_test)}, "
          f"malignant={int(y.sum())}")

    rows, fitted, probs, cv_aucs = [], {}, {}, {}
    for name, (estimator, grid) in build_models().items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=CV, n_jobs=-1, refit=True)
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        best = search.best_estimator_
        cv_res = cross_validate(best, X_train, y_train, cv=CV,
                                scoring=["accuracy", "roc_auc"], n_jobs=-1)
        cv_acc, cv_auc = cv_res["test_accuracy"], cv_res["test_roc_auc"]
        p_test = best.predict_proba(X_test)[:, 1]
        p_train = best.predict_proba(X_train)[:, 1]
        pred = (p_test >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        row = {
            "model": name,
            "train_accuracy": accuracy_score(y_train, (p_train >= 0.5).astype(int)),
            "test_accuracy": accuracy_score(y_test, pred),
            "accuracy": accuracy_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, p_test),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "cv_accuracy_mean": cv_acc.mean(),
            "cv_accuracy_std": cv_acc.std(),
            "cv_auc_mean": cv_auc.mean(),
            "cv_auc_std": cv_auc.std(),
            "train_time": round(elapsed, 4),
            "best_params": json.dumps(
                {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
                ensure_ascii=False, default=str,
            ),
        }
        rows.append(row)
        fitted[name] = best
        probs[name] = p_test
        cv_aucs[name] = cv_auc
        print(f"{name:20s} acc={row['test_accuracy']:.4f} auc={row['roc_auc']:.4f} "
              f"f1={row['f1']:.4f} time={elapsed:.2f}s")

    # 选模与排序均以训练集 CV AUC 为准，测试集只作最终评估，避免测试集参与选模
    metrics = pd.DataFrame(rows).sort_values(
        ["cv_auc_mean", "cv_accuracy_mean", "model"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    metrics.to_csv(MODEL_DIR / "metrics.csv", index=False, encoding="utf-8-sig")
    best_name = metrics.iloc[0]["model"]
    best_model = fitted[best_name]
    print("best model:", best_name)

    joblib.dump(best_model, MODEL_DIR / "model.pkl")
    joblib.dump(best_model.named_steps["scaler"], MODEL_DIR / "scaler.pkl")
    (MODEL_DIR / "feature_names.json").write_text(
        json.dumps(features, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "best_model.json").write_text(
        json.dumps({"model": best_name}, ensure_ascii=False), encoding="utf-8"
    )

    make_charts(metrics, fitted, probs, cv_aucs, best_model, best_name,
                X_train, X_test, y_test, features)
    make_threshold_table(best_model, X_test, y_test)


def make_charts(metrics, fitted, probs, cv_aucs, best_model, best_name,
                X_train, X_test, y_test, features):
    # 06 特征重要度排行（置换重要度，测试集 AUC 下降）
    imp = permutation_importance(best_model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=SEED, n_jobs=-1)
    (MODEL_DIR / "feature_importance.json").write_text(
        json.dumps({features[i]: float(imp.importances_mean[i])
                    for i in range(len(features))}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    order = np.argsort(imp.importances_mean)[-15:][::-1]
    plt.figure(figsize=(9, 6))
    ylabels = [feature_label(features[i]) for i in order][::-1]
    plt.barh([features[i] for i in order][::-1],
             imp.importances_mean[order][::-1],
             xerr=imp.importances_std[order][::-1], color="#3b82f6")
    plt.yticks(range(len(ylabels)), ylabels, fontsize=8)
    plt.xlabel("AUC 下降量")
    plt.title("特征全局重要度排行（Top 15，置换重要度）")
    save_fig("06_feature_importance.png")

    # 07 交叉验证 AUC 箱线图（y 轴聚焦，叠加每折散点）
    plt.figure(figsize=(9, 5.5))
    data = [cv_aucs[m] for m in metrics["model"]]
    bp = plt.boxplot(data, tick_labels=list(metrics["model"]),
                     patch_artist=True,
                     boxprops=dict(facecolor="#dbeafe", alpha=0.8))
    rng = np.random.default_rng(SEED)
    for i, vals in enumerate(data, 1):
        jitter = rng.normal(0, 0.04, len(vals))
        plt.scatter(i + jitter, vals, s=22, color="#3b82f6", zorder=3, alpha=0.9)
    plt.ylabel("5 折交叉验证 ROC-AUC")
    plt.title("各模型分层 5 折交叉验证 ROC-AUC 分布（y 轴聚焦差异区域）")
    plt.ylim(0.90, 1.01)
    plt.grid(axis="y", alpha=0.3)
    save_fig("07_cv_auc_box.png")

    # 08 模型指标对比柱状图
    plt.figure(figsize=(10, 5))
    x = np.arange(len(metrics))
    w = 0.35
    plt.bar(x - w / 2, metrics["test_accuracy"], w, label="测试准确率")
    plt.bar(x + w / 2, metrics["roc_auc"], w, label="ROC-AUC")
    plt.xticks(x, metrics["model"], rotation=20, ha="right")
    plt.ylim(0, 1.02)
    plt.ylabel("得分")
    plt.title("各模型测试集准确率与 ROC-AUC 对比")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    save_fig("08_model_comparison.png")

    # 09 ROC 曲线对比
    plt.figure(figsize=(8, 7))
    for name in metrics["model"]:
        fpr, tpr, _ = roc_curve(y_test, probs[name])
        plt.plot(fpr, tpr, linewidth=1.6,
                 label=f"{name} (AUC={roc_auc_score(y_test, probs[name]):.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("假阳性率")
    plt.ylabel("真阳性率")
    plt.title("各模型 ROC 曲线对比")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    save_fig("09_roc_curves.png")

    # 10 最佳模型混淆矩阵
    pred = (probs[best_name] >= 0.5).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.xticks([0, 1], ["良性(0)", "恶性(1)"])
    plt.yticks([0, 1], ["良性(0)", "恶性(1)"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
    plt.colorbar(label="样本数")
    plt.title(f"混淆矩阵（{best_name}，阈值 0.5）")
    plt.xlabel("预测类别")
    plt.ylabel("真实类别")
    save_fig("10_confusion_matrix.png")

    # 11 阈值变化对灵敏度、特异度与漏诊数的影响
    p = probs[best_name]
    ths = np.linspace(0.05, 0.95, 37)
    sens, spec, misses = [], [], []
    for th in ths:
        yp = (p >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, yp, labels=[0, 1]).ravel()
        sens.append(tp / (tp + fn) if (tp + fn) else 0.0)
        spec.append(tn / (tn + fp) if (tn + fp) else 0.0)
        misses.append(fn)
    plt.figure(figsize=(9, 5))
    plt.plot(ths, sens, label="灵敏度（恶性检出率）")
    plt.plot(ths, spec, label="特异度（良性准确率）")
    plt.axvline(0.5, linestyle="--", linewidth=1, label="默认阈值 0.5")
    plt.ylim(0, 1.02)
    plt.xlabel("判定阈值")
    plt.ylabel("得分")
    plt.title(f"阈值权衡曲线（{best_name}，漏诊数范围 {min(misses)}–{max(misses)}）")
    plt.legend()
    plt.grid(alpha=0.3)
    save_fig("11_threshold_curve.png")


def make_threshold_table(best_model, X_test, y_test):
    p = best_model.predict_proba(X_test)[:, 1]
    ths = np.linspace(0.05, 0.95, 37)
    rows = []
    for th in ths:
        yp = (p >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, yp, labels=[0, 1]).ravel()
        rows.append({
            "threshold": round(float(th), 3),
            "accuracy": accuracy_score(y_test, yp),
            "sensitivity": tp / (tp + fn) if (tp + fn) else 0.0,
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "false_negative": int(fn),
            "false_positive": int(fp),
        })
    pd.DataFrame(rows).to_csv(
        MODEL_DIR / "threshold_analysis.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
