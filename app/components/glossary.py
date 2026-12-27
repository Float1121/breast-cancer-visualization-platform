"""专业词表：图表与页面中的英文术语中英对照，统一从此处引用，保证翻译一致。"""

# 30 个 WDBC 特征名中英对照
FEATURE_CN = {
    "mean radius": "半径均值",
    "mean texture": "纹理均值",
    "mean perimeter": "周长均值",
    "mean area": "面积均值",
    "mean smoothness": "光滑度均值",
    "mean compactness": "致密性均值",
    "mean concavity": "凹度均值",
    "mean concave points": "凹点数均值",
    "mean symmetry": "对称性均值",
    "mean fractal dimension": "分形维数均值",
    "radius error": "半径标准误",
    "texture error": "纹理标准误",
    "perimeter error": "周长标准误",
    "area error": "面积标准误",
    "smoothness error": "光滑度标准误",
    "compactness error": "致密性标准误",
    "concavity error": "凹度标准误",
    "concave points error": "凹点数标准误",
    "symmetry error": "对称性标准误",
    "fractal dimension error": "分形维数标准误",
    "worst radius": "最差半径",
    "worst texture": "最差纹理",
    "worst perimeter": "最差周长",
    "worst area": "最差面积",
    "worst smoothness": "最差光滑度",
    "worst compactness": "最差致密性",
    "worst concavity": "最差凹度",
    "worst concave points": "最差凹点数",
    "worst symmetry": "最差对称性",
    "worst fractal dimension": "最差分形维数",
}

# 模型名中英对照（图表与论文保留英文模型名，页面表格附加中文说明）
MODEL_CN = {
    "LogisticRegression": "逻辑回归",
    "KNN": "K 近邻",
    "SVC": "支持向量机",
    "RandomForest": "随机森林",
    "XGBoost": "梯度提升树",
    "MLP": "多层感知机",
}

# 统计与机器学习术语
TERM_CN = {
    "ROC-AUC": "ROC 曲线下面积",
    "AUC": "曲线下面积",
    "F1": "F1 分数",
    "PCA": "主成分分析",
    "ROC": "受试者工作特征曲线",
    "FPR": "假阳性率",
    "TPR": "真阳性率",
    "Mann-Whitney U": "曼-惠特尼 U 检验",
    "Pearson": "皮尔逊相关系数",
    "sensitivity": "灵敏度（漏诊的相反面）",
    "specificity": "特异度",
}


def feature_label(name):
    """特征英文名转中英对照显示：半径均值（mean radius）。"""
    cn = FEATURE_CN.get(name, "")
    return f"{cn}（{name}）" if cn else name
