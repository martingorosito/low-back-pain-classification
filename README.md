# Low back pain classification

[![tests](https://github.com/martingorosito/low-back-pain-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/martingorosito/low-back-pain-classification/actions/workflows/tests.yml)

Classifying patients as **Normal** or **Abnormal** from 12 measurements of the shape and orientation
of the pelvis and spine, comparing a linear baseline, a random forest and the same small neural
network built in scikit-learn and in Keras/TensorFlow, and explaining the predictions with SHAP.

![Model comparison](figures/model_comparison.png)

## Key findings

- **All four models reach a cross-validated ROC AUC of about 0.93** with the six original UCI
  features. Logistic regression performs as well as the neural networks.
- **Six of the twelve columns look like noise.** The Kaggle version of the dataset adds six columns
  (`pelvic_slope` to `scoliosis_slope`) to the six of the original UCI dataset, without documenting
  where they come from. Their distributions are flat and the same for both classes, each has a
  univariate ROC AUC between 0.46 and 0.56, and **removing them improves every model** (by 0.01 ROC
  AUC for logistic regression and the random forest, and 0.06 for the Keras network).
- **The degree of spondylolisthesis dominates the predictions**: it alone separates the classes with
  a univariate ROC AUC of 0.87 and holds 43% of the random forest's SHAP importance. Lower pelvic
  radius and higher pelvic tilt also point to Abnormal.

## Results

10-fold stratified cross-validation repeated 3 times (mean ± SD over 30 folds). The positive class is
Abnormal: sensitivity is the share of Abnormal patients detected, specificity the share of Normal
patients detected.

| Features | Model | ROC AUC | Balanced accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|
| UCI 6 | Logistic Regression | 0.926 ± 0.047 | 0.814 ± 0.078 | 0.871 ± 0.069 | 0.757 ± 0.136 |
| UCI 6 | Random Forest | 0.926 ± 0.046 | 0.811 ± 0.072 | 0.902 ± 0.068 | 0.720 ± 0.147 |
| UCI 6 | MLP (scikit-learn) | 0.932 ± 0.045 | 0.831 ± 0.067 | 0.875 ± 0.070 | 0.787 ± 0.122 |
| UCI 6 | MLP (Keras) | **0.934 ± 0.039** | **0.837 ± 0.066** | 0.894 ± 0.062 | 0.780 ± 0.130 |
| All 12 | Logistic Regression | 0.917 ± 0.047 | 0.816 ± 0.075 | 0.879 ± 0.063 | 0.753 ± 0.133 |
| All 12 | Random Forest | 0.918 ± 0.050 | 0.788 ± 0.085 | 0.879 ± 0.066 | 0.697 ± 0.150 |
| All 12 | MLP (scikit-learn) | 0.907 ± 0.050 | 0.785 ± 0.082 | 0.876 ± 0.079 | 0.693 ± 0.141 |
| All 12 | MLP (Keras) | 0.877 ± 0.060 | 0.760 ± 0.091 | 0.851 ± 0.098 | 0.670 ± 0.166 |

The differences between models are small compared with the variation across folds: with 310
patients, no model is clearly better than logistic regression. Specificity is lower than sensitivity
for every model, since Normal patients are the minority class (one third of the data).

Out-of-fold SHAP values for the random forest on all 12 features (the six extra columns cluster near
zero at the bottom):

![SHAP values, random forest](figures/shap_random_forest.png)

All tables are in [`results/`](results) and all figures in [`figures/`](figures).

## Method

- **Data cleaning:** one patient has a degree of spondylolisthesis of 418, more than twice the next
  largest value (149). It is treated as a recording error, set to missing and imputed with the median
  of the training folds.
- **Models:** logistic regression, a random forest (500 trees), and a multi-layer perceptron with two
  hidden layers of 8 and 4 ReLU units built twice, with scikit-learn (`MLPClassifier`) and with
  Keras/TensorFlow. The Keras network stops early on the loss of a stratified validation split and
  keeps its best weights. The Keras model is wrapped in a scikit-learn estimator
  ([`src/lbp.py`](src/lbp.py)), so all four models go through the same cross-validation.
- **Evaluation:** imputation and scaling are part of each model's pipeline, so they are fitted on the
  training folds only. Folds are stratified and seeded, so the results are reproducible.
- **Explanations:** logistic regression coefficients on standardised features, and SHAP values for
  the random forest (TreeExplainer) and the Keras network (KernelExplainer), all computed out of
  fold, so each patient is explained by a model that did not see them during training.
- **Redundancy:** pelvic incidence is by definition the sum of pelvic tilt and sacral slope (checked
  in notebook 1). All three are kept, so their importances should be read together.

## Data

`data/Dataset_spine.csv` is the
[Lower Back Pain Symptoms Dataset](https://www.kaggle.com/datasets/sammy123/lower-back-pain-symptoms-dataset)
from Kaggle: 310 patients (210 Abnormal, 100 Normal). Its first six features and the class come from
the [Vertebral Column dataset](https://archive.ics.uci.edu/dataset/212/vertebral+column) of the UCI
Machine Learning Repository (CC BY 4.0). See [`data/README.md`](data/README.md) for sources and
licensing.

## Repository structure

```
├── data/
│   ├── Dataset_spine.csv              the dataset
│   └── README.md                      sources and licensing
├── notebooks/
│   ├── 01_exploration.ipynb           class balance, redundancy, outliers, univariate separation
│   ├── 02_model_comparison.ipynb      cross-validation of the four models on both feature sets
│   └── 03_explanations.ipynb          coefficients and out-of-fold SHAP values
├── src/
│   └── lbp.py                         data loading, models (incl. the Keras wrapper), evaluation
├── results/                           tables produced by the notebooks
├── figures/                           figures produced by the notebooks
├── requirements.txt
└── LICENSE
```

## How to run

Requires Python 3.10 or later.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the notebooks in order. On a laptop CPU, notebook 1 takes under a minute, notebook 2 about 40
minutes (mostly the Keras network) and notebook 3 about 5 minutes. The notebooks are committed with
their outputs, so the results can be read without running them.

## What I'd do next

- Tune the hyperparameters with nested cross-validation (the models here use sensible defaults).
- Calibrate the predicted probabilities and choose a decision threshold that balances sensitivity
  and specificity for a screening use case.
- Validate on an external dataset; 310 patients from a single source is too few to claim the models
  generalise.

## History

This project started in June 2022 as a single Keras notebook. It was rebuilt in December 2026: the
original had a SHAP explanation computed on unscaled data for a model trained on scaled data, a
saved checkpoint that was never loaded, no baseline model and unseeded, unstratified folds. The
original is in the git history.

## License

Code: MIT (see `LICENSE`). Data: see [`data/README.md`](data/README.md).
