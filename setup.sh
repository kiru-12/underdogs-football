#!/usr/bin/env bash
# ============================================================
# setup.sh — Scaffold the underdog-football project
# Run on Linux/macOS or Windows Git Bash / WSL:
#   bash setup.sh
# ============================================================

set -e

echo "Creating directory structure..."

# Data directories (content is git-ignored; .gitkeep tracks them)
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/models

# Source packages
mkdir -p src/scraping
mkdir -p src/features
mkdir -p src/models
mkdir -p src/nlp
mkdir -p src/dashboard/layouts

# Notebooks
mkdir -p notebooks

# Tests
mkdir -p tests

echo "Creating __init__.py files..."
touch src/__init__.py
touch src/scraping/__init__.py
touch src/features/__init__.py
touch src/models/__init__.py
touch src/nlp/__init__.py
touch src/dashboard/__init__.py
touch src/dashboard/layouts/__init__.py
touch tests/__init__.py

echo "Creating .gitkeep sentinels for empty data directories..."
touch data/raw/.gitkeep
touch data/processed/.gitkeep
touch data/models/.gitkeep

echo ""
echo "Done! Project scaffold created successfully."
echo ""
echo "Next steps:"
echo "  1. Create a virtual environment  : python -m venv venv"
echo "  2. Activate it                   : source venv/bin/activate"
echo "                                     (Windows: venv\\Scripts\\activate)"
echo "  3. Install dependencies          : pip install -r requirements.txt"
echo "  4. Verify config                 : python config.py"
echo "  5. Launch dashboard              : python src/dashboard/app.py"
