#!/usr/bin/env bash
# run_pipeline.sh — Run the full ADMET pipeline end to end.
# Usage: bash run_pipeline.sh

set -e  # exit on first error

echo "=================================================="
echo "  ADMET Property Prediction Pipeline"
echo "=================================================="
echo ""

# Download data if it's missing (e.g. first-time clone without the CSVs)
if [ ! -f "data/solubility_aqsoldb.csv" ]; then
    echo "[0/6] Data not found — downloading..."
    python3 src/01_download_data.py
    echo ""
fi

echo "[1/6] Loading and exploring datasets..."
python3 src/02_load_explore.py

echo ""
echo "[2/6] Training solubility model (absorption)..."
python3 src/03_train_solubility.py

echo ""
echo "[3/6] Training hERG model (toxicity)..."
python3 src/04_train_herg.py

echo ""
echo "[4/6] Training clearance model (metabolism)..."
python3 src/05_train_clearance.py

echo ""
echo "[5/6] Running sanity-check predictions on known drugs..."
python3 src/06_predict_new_molecule.py

echo ""
echo "[6/6] Generating feature importance chart..."
python3 src/07_feature_importance_chart.py

echo ""
echo "=================================================="
echo "  Pipeline complete!"
echo "=================================================="
echo ""
echo "Outputs:"
echo "  Trained models  →  outputs/*.pkl"
echo "  Predictions     →  outputs/example_predictions.csv"
echo "  Figures         →  outputs/figures/"
echo ""
