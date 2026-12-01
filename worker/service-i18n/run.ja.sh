#!/bin/sh
# 使い方：sh run.sh（初回実行時に Python 環境を作成し、依存パッケージをインストールします）
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "初回実行：Python 環境を作成し、依存パッケージをインストールします（Python 3.9 以降が必要）..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "Python 環境の作成に失敗しました。先に次を実行してください：sudo apt install python3-venv （その後もう一度 sh run.sh）"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
