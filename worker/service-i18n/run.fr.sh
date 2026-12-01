#!/bin/sh
# Utilisation : sh run.sh (le premier lancement crée un environnement Python et installe les dépendances)
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "Premier lancement : création de l'environnement Python et installation des dépendances (Python 3.9 ou plus récent requis)..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "Impossible de créer l'environnement Python. Exécutez d'abord : sudo apt install python3-venv , puis relancez sh run.sh"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
