"""Streamlit 启动入口（兼容云端 PORT 环境变量）。

本地运行：
    python run_app.py
云端部署：
    监听 PORT 环境变量并绑定 0.0.0.0，未设置时回退 3000。
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    port = os.environ.get("PORT", "3000")
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "main.py"),
        "--server.port", str(port),
        "--server.address", "0.0.0.0",
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
