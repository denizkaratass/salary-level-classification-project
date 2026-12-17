# Salary Level Classification on the Stack Overflow Developer Survey 2024

> **What drives a developer's salary?** We predict whether a developer earns a **Low**, **Medium** or **High**
> salary from their country, experience, role and the technologies they use, comparing a baseline
> **Perceptron**, a tuned **LightGBM** and a deep tabular **TabNet** model.

End-to-end tabular machine learning pipeline: data quality assessment, advanced missing value imputation,
synthetic data generation with two techniques, and a comparative study of three model families.

## Key results (test set, 4,570 respondents)

| Model | Macro F1 | Weighted F1 | ROC-AUC (OvR) | PR-AUC | F1 High |
|---|---|---|---|---|---|
| Perceptron (baseline) | 0.571 | 0.602 | 0.764 | 0.589 | 0.440 |
| **LightGBM + Optuna** | **0.744** | **0.761** | **0.904** | **0.819** | **0.675** |
| TabNet | 0.708 | 0.719 | 0.876 | 0.775 | 0.659 |
| LightGBM + SMOTENC (balanced class weights) | 0.747 | 0.760 | 0.901 | 0.810 | 0.691 |

* **What drives a developer's salary?** `country` (46 % of LightGBM's gain) and professional experience
  (`years_coding_pro`, `work_experience_years`) dominate; company size, role and employment type follow.
  TabNet's attention masks agree on the same top features.
* **Imputation:** MICE reconstructs hidden values best (RMSE 0.63 vs 1.02 for median/mode); downstream LightGBM
  scores are equal for all imputers (trees are robust to the fill method).
* **Synthetic data:** SMOTENC is more faithful on average (mean KS 0.08 vs 0.18), but it over-represents common
  categories (USA: 67 % of real vs 96 % of synthetic High earners). Its augmentation effect is very small: with the
  same class weights the High-class F1 rises by only about 0.003 (0.675 → 0.678 unweighted, 0.688 → 0.691 balanced),
  so the main models are trained on real data only. CTGAN can build a fully synthetic training set reaching **75 %** of the real-data Macro F1 (TSTR/TRTR).
* Errors of LightGBM and TabNet are almost only between neighbouring classes (Low↔High ≤ 3 %).

![Final metrics](figures/final_metrics.png)

---

## 1. Dataset

| | |
|---|---|
| Source | [Stack Overflow Developer Survey 2024](https://survey.stackoverflow.co/) (ODbL licence) |
| Raw size | 65,437 respondents × 114 columns, 185 countries |
| Used | 22,848 respondents with a plausible salary (1k–1M USD), 34 features |
| Target | `ConvertedCompYearly` (yearly salary in USD) → 3 classes by train percentiles |

| Class | Rule (learned on train only) | Share |
|---|---|---|
| Low | salary < P40 (≈ 54k USD) | 40 % |
| Medium | P40 ≤ salary < P85 | 45 % |
| **High** | salary ≥ P85 (≈ 142k USD) | **15 %** (minority) |

**Features (34):** 18 categorical (8 ordered + 10 nominal), 8 numeric, 8 binary language flags. Examples:
`country`, `years_coding_pro`, `dev_role`, `company_size`, `education_level`, `work_mode`, `industry`,
`n_languages`, `lang_python`, `uses_ai_tools`, `ai_sentiment`. The full mapping from survey questions to
readable names is in [`src/config.py`](src/config.py).

**Leakage prevention:** `CompTotal` (salary in local currency) and `Currency` are never used; the class
thresholds, rare-level grouping, imputers, encoders, scalers and synthetic generators are fitted on the
training split only; the test set is always 100 % real data.

## 2. Constraint compliance

| Constraint | Required | This project |
|---|---|---|
| Instances | ≥ 20,000 | **22,848** |
| Features | ≥ 20 | **34** |
| Categorical share | ≥ 30 % | **53 %** (18/34, plus 8 binary flags) |
| Missing values | ≥ 5 % NaN | **8.2 %**, natural (no injection) |
| Classes / imbalance | ≥ 3 classes or ≥ 1:3 | **3 classes** (40 / 45 / 15 %) |
| Advanced MVI | KNN / MICE vs baseline | KNNImputer and IterativeImputer vs median/mode |
| Synthetic data | 2 techniques | SMOTENC and CTGAN |
| Models | Perceptron, GBDT, TabNet | Perceptron, LightGBM + Optuna, TabNet |

## 3. Repository structure

```
├── notebooks/
│   ├── 01_data_quality.ipynb          # loading, cleaning, quality checks, Plot 1
│   ├── 02_mvi_preprocessing.ipynb     # split, MVI comparison, encoding & scaling
│   ├── 03_synthetic_data.ipynb        # SMOTENC & CTGAN, fidelity & utility, Plots 2-3
│   ├── 04_perceptron_lightgbm.ipynb   # Perceptron & LightGBM + Optuna, importance
│   └── 05_tabnet_comparison.ipynb     # TabNet, masks, Plots 4-6, final comparison
├── src/
│   ├── config.py        # paths, seed, selected columns, mappings
│   ├── data_prep.py     # loading, cleaning, feature engineering, anomaly checks
│   ├── preprocess.py    # split, target, MissingValueImputer, encoder
│   ├── evaluate.py      # metrics for the imbalanced 3-class problem
│   └── plot_features.py # charts of all 34 features (missing share, importance)
├── figures/             # all generated plots
├── results/             # metric tables (csv/json), predicted probabilities
├── data/raw/            # survey data (CSV zipped to stay under the GitHub file limit)
├── data/processed/      # intermediate outputs of the notebooks (clean, imputed, encoded, synthetic data)
└── requirements.txt
```

## 4. How to run

```bash
pip install -r requirements.txt
```

1. Unzip `data/raw/survey_results_public.csv.zip` into `data/raw/` (the CSV is zipped to stay under the
   GitHub file size limit). Original source: <https://survey.stackoverflow.co/>, ODbL licence.
2. Run the notebooks in order `01` → `05` (each one saves what the next one needs in `data/processed/`).
   The `data/processed/` files are also committed, so any single notebook can be run on its own without
   running the earlier ones first.

Approximate run times on a laptop CPU (i7, 32 GB): 01 < 1 min, 02 ≈ 15 min (KNN & MICE),
03 ≈ 12 min (CTGAN), 04 ≈ 16 min (Optuna), 05 ≈ 24 min (TabNet). Random seed: 42.

## 5. Methods

### 5.1 Data quality (notebook 01)
* duplicates removed, logical anomalies (e.g. professional coding years > total coding years,
  coding started before age 5) set to NaN and imputed instead of dropping rows
* IQR outliers reported but kept (high salaries form the High class)
* multi-select answers (`"Python;SQL;Java"`) turned into counts and 8 language flags

### 5.2 Missing value imputation (notebook 02)
Baseline (median/mode) vs **KNNImputer** (k = 5) vs **IterativeImputer (MICE)**. Nominal categories are one-hot
encoded before KNN/MICE and the imputed dummies are turned back into the most likely level. Evaluated with a
masking test (hide 10 % of known values) and with downstream 5-fold CV of LightGBM.

### 5.3 Synthetic data (notebook 03)
**SMOTENC** (interpolation for mixed data) and **CTGAN** (conditional GAN) generate new High-salary respondents.
Fidelity: Kolmogorov–Smirnov, Wasserstein distance, correlation-matrix similarity. Utility: TSTR vs TRTR and
augmentation of the real training set.

### 5.4 Models (notebooks 04-05)
* **Perceptron**: learning rate (`eta0`) × L2 penalty grid, epoch-by-epoch validation tracking, balanced class weights
* **LightGBM**: Optuna (TPE, 50 trials, median pruning) with stratified 5-fold CV on the training set
* **TabNet**: `n_d = n_a` ∈ {8, 16, 32} × `n_steps` ∈ {3, 5}, then `gamma` / `lambda_sparse`; early stopping
  on validation Macro F1; attention masks for interpretability

Metrics: Macro F1, Weighted F1, ROC-AUC (one-vs-rest), PR-AUC; accuracy only for reference.

## 6. Mandatory plots

| # | Plot | File |
|---|---|---|
| 1 | Missingness heatmap + dendrogram | [`fig1_missingness.png`](figures/fig1_missingness.png) |
| 2 | Real vs synthetic distributions (KDE) | [`fig2_real_vs_synthetic_kde.png`](figures/fig2_real_vs_synthetic_kde.png) |
| 3 | Correlation difference \|Corr_real − Corr_synth\| | [`fig3_correlation_difference.png`](figures/fig3_correlation_difference.png) |
| 4 | TabNet masks + GBDT feature importance | [`fig4_tabnet_masks_vs_gbdt_importance.png`](figures/fig4_tabnet_masks_vs_gbdt_importance.png) |
| 5 | ROC + Precision-Recall curves (3 models) | [`fig5_roc_pr_curves.png`](figures/fig5_roc_pr_curves.png) |
| 6 | Normalised confusion matrices (3 models) | [`fig6_confusion_matrices.png`](figures/fig6_confusion_matrices.png) |

Additional figures: salary distribution, MVI comparison, Perceptron learning-rate curves, Optuna history,
LightGBM importance, TabNet loss curves, categorical real-vs-synthetic shares, and all 34 features at a glance
([`all_features_overview.png`](figures/all_features_overview.png)).

### Plot 1 · Missingness
![Plot 1](figures/fig1_missingness.png)

### Plot 2 · Real vs synthetic distributions
![Plot 2](figures/fig2_real_vs_synthetic_kde.png)

### Plot 3 · Correlation difference
![Plot 3](figures/fig3_correlation_difference.png)

### Plot 4 · TabNet masks vs GBDT importance
![Plot 4](figures/fig4_tabnet_masks_vs_gbdt_importance.png)

### Plot 5 · ROC and PR curves
![Plot 5](figures/fig5_roc_pr_curves.png)

### Plot 6 · Confusion matrices
![Plot 6](figures/fig6_confusion_matrices.png)

## 7. Limitations
* Salaries are self-reported and converted to USD by Stack Overflow; purchasing power is not taken into account,
  which is why `country` is so dominant.
* Respondents of the survey are not a random sample of all developers (Stack Overflow users, mostly Europe & USA).
* Class thresholds (P40 / P85) are a design choice; other cut-offs would change the absolute scores.

## 8. Team roles

| Student | Role | Notebooks |
|---|---|---|
| 1 | Data Architect & Quality Specialist (presenter) | 01, 02, 03 |
| 2 | Classical & Tree-Based Model Specialist | 04 (+ preprocessing code in 01-02) |
| 3 | TabNet & Comparative Analytics Specialist | 05 (+ all diagnostic plots) |
