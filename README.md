# Melting Point Prediction

LightGBM models for predicting the melting point (MP, °C) of small organic molecules. The project asks how models trained on low-MP and on high-MP compounds differ in accuracy and in the molecular features they rely on.

The data come from four published sources (Marimuthu 2025, Huang 2025, Tetko 2016/OCHEM and Austermeier 2025). They are combined and curated into **277,134 compounds**, each with a canonical isomeric SMILES and a consensus MP; see [0_data/README.md](0_data/README.md). Each compound is featurized with five representations: RDKit 2D descriptors, MACCS keys, ECFP4 bits, ChemBERTa-2 embeddings and graph-neural-network embeddings. Separate LightGBM models are trained for low-MP compounds, high-MP compounds and all compounds, and interpreted with gain importance and SHAP.

## Pipeline at a glance

Run the notebooks in this order. Each one finds the project root by itself, so it can be run from the repository root or from its own folder.

```
0_data/1_combine_data.ipynb                      → combined and curated four-source data
0_data/2_stereo_cleanup.ipynb                    → 0_data/outputs/combined_data.parquet (final dataset)
0_data/3_combined_data_analysis.ipynb            → descriptive analysis (optional)
1_data_split/data_split.ipynb                    → 60/20/20 train/validation/test + balanced lists
2_feature_engineering/feature_engineering.ipynb  → five representations, filtered feature set
3_model_development/model_development.ipynb      → tuned LightGBM models (run once per training variant)
4_model_evaluation/model_evaluation.ipynb        → test-set predictions and metrics
5_feature_analysis/feature_analysis.ipynb        → gain importance and SHAP
```

Stages 1–5 write to `<stage>/outputs/<SPLIT_SCHEME>/`, or `3_model_development/models/<SPLIT_SCHEME>/` for stage 3. Here `SPLIT_SCHEME = 'stereo_cleaned'`. Stages 3 and 4 have one subfolder per training variant (`full`, `balanced`).

## Repository layout

| Folder | What it does |
|---|---|
| `0_data/` | Source files, four-source combination and curation, stereo-duplicate clean-up, final dataset ([README](0_data/README.md)) |
| `1_data_split/` | Stratified 60/20/20 split by MP regime; balanced (undersampled) training and validation lists |
| `2_feature_engineering/` | Featurization (with a per-compound cache), missing-value, variance and correlation filters, mutual-information ranking |
| `3_model_development/` | Bayesian hyperparameter optimization and final refit of the LightGBM models |
| `4_model_evaluation/` | Test-set predictions and metrics for all models, overall and by MP regime |
| `5_feature_analysis/` | Gain importance, SHAP, representation-level importance, low- vs high-MP feature comparison |

## Key definitions

**MP regimes.** Low MP (L) is MP < 250 °C, and high MP (H) is MP ≥ 250 °C. The threshold is set in `data_split.ipynb` (`HIGH_MP_THRESHOLD_C`).

**Split.** The split is random and stratified by regime, with seed 2026. About 7.7% of compounds are high MP in every partition.

| Partition | Low MP | High MP | Total |
|---|---:|---:|---:|
| Train | 153,434 | 12,846 | 166,280 |
| Validation | 51,145 | 4,282 | 55,427 |
| Test | 51,145 | 4,282 | 55,427 |

**Models.**

| Model | Training variant | Trained on |
|---|---|---|
| L-MP (`LGB_L`) | `full` | low-MP compounds |
| H-MP (`LGB_H`) | `full` | high-MP compounds |
| All-MP (`LGB_All`) | `full` | all compounds |
| UL-MP (`LGB_L`) | `balanced` | low-MP compounds undersampled to the high-MP count in each partition (12,846 train + 4,282 validation) |
| BAL-MP (`LGB_All`) | `balanced` | the undersampled low-MP compounds plus all high-MP compounds (50:50) |

The balanced run's `LGB_H` is identical to the full run's. The undersampled lists are `1_data_split/outputs/<SPLIT_SCHEME>/balanced_train.csv` and `balanced_validation.csv`.

**Features.** There are 1,690 features. The filters are fitted on the training partition only:
- missing-value handling;
- a variance filter: 0.01 for binary features, near-zero for continuous ones;
- a greedy, target-guided Pearson correlation filter (|r| > 0.90), applied separately to binary and continuous features;
- mutual-information ranking, with the number of features K chosen on the validation set.

Every smaller K gave a higher validation RMSE, so all 1,690 filtered features were kept.

| Representation | Before filtering | After variance | After correlation (selected) |
|---|---:|---:|---:|
| RDKit 2D descriptors | 205 | 202 | 166 |
| MACCS keys | 167 | 141 | 120 |
| ECFP4 bits (radius 2, 2,048 bits, chirality) | 2,048 | 742 | 731 |
| ChemBERTa-2 (`DeepChem/ChemBERTa-77M-MTR`, mean-pooled, not fine-tuned) | 384 | 384 | 380 |
| Graph embeddings | 512 | 512 | 293 |

**Tuning and refit.**
- `skopt.BayesSearchCV`: 20 iterations, RMSE on the fixed validation set of the model's own regime, seed 2026.
- After tuning, each model is refit on train + validation.
- The test set is used only in stages 4 and 5.

### Test-set results

| Model | Evaluated on | N | RMSE (°C) | MAE (°C) | R² |
|---|---|---:|---:|---:|---:|
| L-MP | low-MP test | 51,145 | 33.5 | 25.8 | 0.60 |
| H-MP | high-MP test | 4,282 | 21.6 | 16.6 | 0.26 |
| All-MP | all test | 55,427 | 36.6 | 27.6 | 0.66 |
| UL-MP | low-MP test | 51,145 | 37.3 | 29.3 | 0.51 |
| BAL-MP | all test | 55,427 | 45.6 | 35.1 | 0.48 |

R² is computed against the mean MP of each evaluation subset. Full metrics, including each model on the other regime's compounds, are in `4_model_evaluation/outputs/<SPLIT_SCHEME>/{full,balanced}/evaluation_metrics.csv`.

## Stage details

### `0_data/`
See [0_data/README.md](0_data/README.md).
- `1_combine_data.ipynb` prepares Source 4 and combines and curates the four sources, giving 304,508 compounds.
- `2_stereo_cleanup.ipynb` resolves stereoisomer duplicates, giving **277,134** compounds. It writes:
  - `outputs/combined_data.parquet`;
  - an audit file;
  - the graph embeddings for the final compounds only.
- Later stages check the SHA-256 of `combined_data.parquet` and stop if it has changed.

### `1_data_split/`
`data_split.ipynb` writes `train/validation/test.parquet`, `split_manifest.csv` (each compound's partition), `split_summary.csv`, the balanced lists and two distribution figures.

### `2_feature_engineering/`
- `feature_representations.py`: the featurizers.
- `feature_engineering.ipynb`:
  - computes the RDKit, MACCS, ECFP4 and ChemBERTa-2 features once per compound and caches them in `outputs/representation_cache/`. **Do not delete this cache.** Rebuilding ChemBERTa-2 is slow;
  - loads the graph embeddings from `0_data/outputs/combined_data_graph_embeddings.csv.gz`;
  - applies the filters and the K selection.
- Outputs in `outputs/<SPLIT_SCHEME>/`:
  - `selected_features/{train,validation,test}_selected_features.parquet` and `selected_features.csv`;
  - filter audits (`nan_audit.csv`, `feature_missingness_audit.csv`, `correlation_filter_audit.csv`, `representation_filter_summary.csv`), `mutual_information_ranking.csv`, `k_validation_results.csv`;
  - `feature_engineering_config.json`, which records the settings, package versions and file hashes.

### `3_model_development/`
`model_development.ipynb` tunes and refits `LGB_L`, `LGB_H` and `LGB_All`. Set `TRAINING_VARIANT` to `'full'` or `'balanced'` and run once for each. It writes `models/<SPLIT_SCHEME>/<variant>/`:
- `best_model_*_train_plus_validation.joblib`, `best_params_*.json`, `model_metadata_*.json`;
- `trial_results_*.csv` and `development_summary_*.pkl` (default vs tuned validation metrics);
- a timestamped copy of each search under `hyperparameter_optimization/<run_id>/`.

### `4_model_evaluation/`
`model_evaluation.ipynb` loads the models of both variants and predicts the test set. Every model is evaluated on the low-MP, high-MP and full test sets, with RMSE by MP bin. It writes `outputs/<SPLIT_SCHEME>/<variant>/{predictions/, all_test_predictions.parquet, evaluation_metrics.csv, evaluation_config.json}`.

### `5_feature_analysis/`
`feature_analysis.ipynb` analyses the L-MP, H-MP, All-MP, UL-MP and BAL-MP models:
- gain importance;
- SHAP (`TreeExplainer`) on every compound of each model's test subset;
- importance by representation block;
- top-10/20 overlap between models;
- low- vs high-MP values of the top features.

Tables are written to `outputs/<SPLIT_SCHEME>/tables/`.

**Figures (stages 4 and 5):** figures are only displayed. Uncomment a figure's `fig.savefig(...)` line to save it under `outputs/<SPLIT_SCHEME>/figures/`.

## Setup

```bash
conda env create -f environment.yml
conda activate melting_point
python -m ipykernel install --user --name melting_point
```

The raw graph-embedding file (`0_data/input_datasets/graph_embeddings/`, about 1.4 GB) is marked for [Git LFS](https://git-lfs.com) in `.gitattributes`. It is needed only to rerun `0_data/2_stereo_cleanup.ipynb`. The later stages use the trimmed copy in `0_data/outputs/`.

The current results were produced with Python 3.11.13 and these package versions:

| Package | Version |
|---|---|
| pandas | 2.3.1 |
| NumPy | 2.3.1 |
| SciPy | 1.16.0 |
| scikit-learn | 1.7.1 |
| scikit-optimize | 0.10.2 |
| LightGBM | 4.6.0 |
| RDKit | 2025.03.6 |
| SHAP | 0.50.0 |
| PyTorch | 2.14.0 |
| transformers | 5.17.0 |
| PyArrow | 23.0.0 |
| Matplotlib | 3.10.5 |

## Notes

- **Graph embeddings** come from an external graph model that was **not** trained with MP labels, so they don't depend on this split. Details of how they were generated will be added.
- **Undersampling** in the balanced variant is done within each partition, with seed 2026. The test set is never undersampled.

## License

MIT; see [LICENSE](LICENSE).
