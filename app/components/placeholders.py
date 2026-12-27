"""A 交付物缺失时的兜底数据。字段与真实产物保持一致，页面代码无需分支判断。"""

METRIC_COLUMNS = [
    "model", "train_accuracy", "test_accuracy", "accuracy", "roc_auc",
    "precision", "recall", "f1", "specificity",
    "cv_accuracy_mean", "cv_accuracy_std", "cv_auc_mean", "cv_auc_std",
    "train_time", "best_params",
]

PLACEHOLDER_MODELS = [
    "LogisticRegression", "KNN", "SVC", "RandomForest", "XGBoost", "MLP",
]


def placeholder_metrics():
    import pandas as pd

    rows = [
        {"model": name, **{col: None for col in METRIC_COLUMNS[1:]}}
        for name in PLACEHOLDER_MODELS
    ]
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def placeholder_threshold_analysis():
    import pandas as pd

    return pd.DataFrame(columns=[
        "threshold", "accuracy", "sensitivity", "specificity",
        "false_negative", "false_positive",
    ])


def placeholder_top_features(k=5):
    return [
        {
            "feature": f"特征 {i + 1}",
            "value": 0.0,
            "z_score": 0.0,
            "global_importance": 0.0,
        }
        for i in range(k)
    ]


def placeholder_explain(proba, top_features):
    return (
        f"模型给出的恶性概率为 {proba:.1%}。\n\n"
        "解读接口尚未就绪，当前展示为占位文本；A 交付 explain_api.py 后自动切换。"
    )
