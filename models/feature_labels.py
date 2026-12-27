"""图表特征名中英对照：供 models/eda.py 与 models/train.py 绘图使用。

格式：中文（英文），如 半径均值（mean radius）。
与前端 app/components/glossary.py 的 FEATURE_CN 保持一致。
"""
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


def feature_label(name):
    """特征英文名转 中文（英文） 格式。"""
    cn = FEATURE_CN.get(name, "")
    return f"{cn}（{name}）" if cn else name
