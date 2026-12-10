# Melting Point Prediction

Machine learning models for predicting the melting points of small organic molecules. The pipeline covers data curation, data splitting, feature engineering (RDKit descriptors, MACCS keys, ECFP4 fingerprints, ChemBERTa-2 embeddings and graph embeddings), LightGBM model development and evaluation, and SHAP-based feature analysis.

## Repository Structure

| Folder | Description |
|---|---|
| `0_data/` | Source datasets; combined and curated melting-point dataset (see [0_data/README.md](0_data/README.md)) |
| `1_data_split/` | Train/validation/test split, stratified by low/high melting point |
| `2_feature_engineering/` | Molecular representations and feature filtering |
| `3_model_development/` | LightGBM hyperparameter optimization and training |
| `4_model_evaluation/` | Test-set evaluation |
| `5_feature_analysis/` | Gain- and SHAP-based feature importance |

Run the notebooks in folder order. Each folder writes its results to its own `outputs/` (or `models/`) folder.

## Models

LightGBM regression models are trained on different subsets of the data. Low melting point is below 250 °C, and high melting point is 250 °C or above.

- `LGB_All`: all compounds
- `LGB_L`: low melting point compounds
- `LGB_H`: high melting point compounds
- `LGB_L` (balanced run): low melting point compounds, undersampled to the size of the high melting point set
- `LGB_All` (balanced run): equal numbers of low and high melting point compounds

## Setup

```bash
conda env create -f environment.yml
conda activate melting_point
```

Key dependencies: rdkit, lightgbm, scikit-learn, scikit-optimize, shap, pytorch, transformers.
