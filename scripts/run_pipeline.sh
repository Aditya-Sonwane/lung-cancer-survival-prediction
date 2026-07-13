#!/usr/bin/env bash

set -euo pipefail

SKIP_DATA_GEN=false
SMOTE_FLAG=""
FAST_FLAG=""

for arg in "$@"; do
  case $arg in
    --skip-data-gen) SKIP_DATA_GEN=true ;;
    --smote) SMOTE_FLAG="--smote" ;;
    --fast) FAST_FLAG="--fast" ;;
  esac
done

echo "=== [1/6] Dataset ==="
if [ "$SKIP_DATA_GEN" = false ]; then
  python3 src/data/make_dataset.py --n 8000 --out data/raw/lung_cancer_data.csv
else
  echo "Skipping synthetic data generation (using existing data/raw/lung_cancer_data.csv)"
fi

echo "=== [2/6] EDA ==="
python3 -m src.data.eda

echo "=== [3/6] Preprocessing ==="
python3 -m src.data.preprocessing

echo "=== [4/6] Model training + hyperparameter tuning + MLflow logging ==="
python3 -m src.models.train $SMOTE_FLAG $FAST_FLAG

echo "=== [5/6] SHAP global explainability ==="
python3 -m src.explainability.shap_explainer

echo "=== [6/6] Unit tests ==="
python3 -m pytest tests/ -v

echo ""
echo "Pipeline complete."
echo "  - Best model:      models/best_model.joblib"
echo "  - Preprocessor:    models/preprocessor.joblib"
echo "  - Metadata:        models/model_metadata.json"
echo "  - EDA report:      docs/eda_report.md"
echo "  - Plots:           docs/images/"
echo ""
echo "Next steps:"
echo "  API:        uvicorn api.main:app --reload --port 8000"
echo "  Frontend:   streamlit run app/streamlit_app.py"
echo "  MLflow UI:  mlflow ui --backend-store-uri sqlite:///mlflow.db"
