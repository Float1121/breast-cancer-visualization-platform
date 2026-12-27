"""路径常量与 sys.path 注入。所有页面通过本模块定位仓库根，不依赖启动目录。"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
CHARTS_DIR = ROOT / "charts"
MODELS_DIR = ROOT / "models"
API_DIR = ROOT / "api"
DATA_DIR = ROOT / "data"

for _p in (ROOT, APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# A 交付的静态图表编号（B 负责 12-14，实时生成）
STATIC_CHART_NUMS = tuple(range(1, 12))
