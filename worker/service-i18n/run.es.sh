#!/bin/sh
# Uso: sh run.sh (la primera ejecución crea un entorno de Python e instala las dependencias)
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "Primera ejecución: creando el entorno de Python e instalando dependencias (requiere Python 3.9 o posterior)..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "No se pudo crear el entorno de Python. Ejecute primero: sudo apt install python3-venv , y luego otra vez sh run.sh"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
