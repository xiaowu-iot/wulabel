#!/bin/sh
# Uso: sh run.sh (a primeira execução cria um ambiente Python e instala as dependências)
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "Primeira execução: criando o ambiente Python e instalando dependências (requer Python 3.9 ou superior)..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "Não foi possível criar o ambiente Python. Execute primeiro: sudo apt install python3-venv , e depois sh run.sh de novo"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
