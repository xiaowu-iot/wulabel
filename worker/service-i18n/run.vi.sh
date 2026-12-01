#!/bin/sh
# Cách dùng: sh run.sh (lần chạy đầu sẽ tạo môi trường Python và cài các gói phụ thuộc)
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "Lần chạy đầu: đang tạo môi trường Python và cài các gói phụ thuộc (cần Python 3.9 trở lên)..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "Không tạo được môi trường Python. Hãy chạy trước: sudo apt install python3-venv , rồi chạy lại sh run.sh"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
