#!/bin/sh
# 用法：sh run.sh（首次运行会创建 Python 环境并安装依赖）
# 换下载源：PIP_INDEX_URL=https://pypi.org/simple sh run.sh
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "首次运行：创建 Python 环境并安装依赖（需要 Python 3.9 及以上）..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "创建 Python 环境失败。请先执行：sudo apt install python3-venv ，再重新运行 sh run.sh"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt -i "${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
