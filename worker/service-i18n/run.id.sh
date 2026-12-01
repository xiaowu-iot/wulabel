#!/bin/sh
# Cara pakai: sh run.sh (saat pertama kali dijalankan akan membuat lingkungan Python dan menginstal dependensi)
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "Pertama kali dijalankan: membuat lingkungan Python dan menginstal dependensi (butuh Python 3.9 atau lebih baru)..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "Gagal membuat lingkungan Python. Jalankan dulu: sudo apt install python3-venv , lalu jalankan lagi sh run.sh"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
