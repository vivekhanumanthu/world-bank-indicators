#!/usr/bin/env bash
set -euo pipefail

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required. Install Miniconda/Anaconda first."
  exit 1
fi

conda env create -f environment.yml || conda env update -f environment.yml

echo "Environment ready: world-bank-wdi"
echo "Activate with: conda activate world-bank-wdi"
