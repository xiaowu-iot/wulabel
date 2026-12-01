#!/bin/sh
# Использование: sh run.sh (при первом запуске создаётся окружение Python и устанавливаются зависимости)
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "Первый запуск: создаётся окружение Python и устанавливаются зависимости (нужен Python 3.9 или новее)..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "Не удалось создать окружение Python. Сначала выполните: sudo apt install python3-venv , затем снова sh run.sh"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
