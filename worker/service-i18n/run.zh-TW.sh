#!/bin/sh
# 用法：sh run.sh（第一次執行會建立 Python 環境並安裝相依套件）
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "第一次執行：建立 Python 環境並安裝相依套件（需要 Python 3.9 以上版本）..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "建立 Python 環境失敗。請先執行：sudo apt install python3-venv ，再重新執行 sh run.sh"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
