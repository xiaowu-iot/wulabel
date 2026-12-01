#!/bin/sh
# Verwendung: sh run.sh (beim ersten Start wird eine Python-Umgebung angelegt und die Abhängigkeiten werden installiert)
set -e
cd "$(dirname "$0")"
if [ ! -f venv/.ok ]; then
  echo "Erster Start: Python-Umgebung wird angelegt und Abhängigkeiten werden installiert (benötigt Python 3.9 oder neuer)..."
  if ! python3 -m venv venv; then
    rm -rf venv
    echo "Python-Umgebung konnte nicht erstellt werden. Bitte zuerst ausführen: sudo apt install python3-venv , danach erneut sh run.sh"
    echo "Failed to create the Python environment. Please run first: sudo apt install python3-venv"
    exit 1
  fi
  venv/bin/python -m pip install -r requirements.txt
  touch venv/.ok
fi
exec venv/bin/python service.py config.json
