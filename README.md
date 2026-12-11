# Customer churn prediction (Kaggle Playground S6E3)

Predict the probability that a telecom customer churns, scored by ROC-AUC. A plain LightGBM baseline already reaches 0.916, so the work here is about validation and blending: which changes produce gains that also show up on the public leaderboard, and which ones are noise.

## Data

- Source: [Kaggle Playground Series S6E3](https://www.kaggle.com/competitions/playground-series-s6e3). The data is not included in the repo.
- Train: 594,194 rows, test: 254,655 rows, 19 features after dropping `id` (demographics, subscribed services, contract and billing fields).
- Churn rate: 22.52%. No missing values.

## Approach

- Validation: 5-fold stratified CV with one fixed split shared by every model. Out-of-fold (OOF) predictions are kept so models can be compared and blended on the same rows.
- Baseline: LightGBM on label-encoded raw features.
- Feature engineering: 13 features from the EDA (spend ratios, service counts, risk flags, tenure transforms). CV AUC moved by +0.00007, well inside the fold standard deviation of 0.00096, so they were dropped.
- Models: LightGBM, XGBoost and CatBoost (native categorical handling), plus a LightGBM tuned with Optuna (50 trials, each on a 200k-row subsample with 3-fold CV for speed).
- Blending: equal-weight average first, then weights optimised for OOF AUC with Nelder-Mead.

## Results

| Model | CV AUC | Public LB AUC |
|-------|--------|---------------|
| Baseline LightGBM | 0.91604 | 0.91373 |
| Ensemble (LGB + XGB + CatBoost), equal weights | 0.91653 | 0.91388 |
| + tuned LightGBM, equal weights | 0.91658 | 0.91394 |
| + tuned LightGBM, optimised weights (final) | 0.91665 | 0.91399 |

- The total gain from baseline to final is +0.0006 in CV and +0.0003 on the leaderboard. CV and leaderboard rank the four submissions in the same order.
- Most of the gain comes from mixing model families. Tuning lifted LightGBM on its own (OOF 0.91603 to 0.91636) but added only +0.00005 inside the blend.
- Target encoding and an MLP were also tried outside the notebook and did not improve on the tree models.

EDA findings:

- Contract type: month-to-month customers churn at 42.1%, two-year customers at 1.0%.
- Tenure: 49.4% churn in the first 12 months, 5.3% after 48 months.
- Fiber optic customers churn at 41.5% (DSL 10.3%), even though fiber is the premium plan.
- Churners pay higher monthly charges on average.

## Limitations and next steps

- The optimised blend weights are fitted and scored on the same OOF predictions, and one weight came out negative (LightGBM, -0.103). The last +0.00007 of CV gain is optimistic; fitting weights on held-out folds or constraining them to be non-negative would be cleaner.
- The Optuna subsample and sampler are not seeded, so the tuning step does not reproduce exactly.
- Feature engineering was only tested with LightGBM. CatBoost and XGBoost might respond differently.
- The data is synthetic, so segment-level findings (contract, fiber) describe this dataset and may not transfer to a real customer base.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost catboost optuna scipy
# put train.csv, test.csv and sample_submission.csv from Kaggle into data/
jupyter notebook eda_baseline_ensemble.ipynb
```

The notebook writes plots to `visuals/` and submission files to `data/`.

## Repository structure

```
kaggle-churn-prediction/
├── data/                         # Kaggle files go here (not tracked)
├── eda_baseline_ensemble.ipynb   # EDA, baseline, feature engineering, ensemble, tuning, blending
└── README.md
```

Yulia Vovk, Tokyo. [GitHub](https://github.com/yumilin92)
