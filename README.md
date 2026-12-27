# Model-Planning Protocol: Student Failure-Risk Experiment

Source code for the Data Analytics & Visualization (UCS024) assignment.

**Research question:** Can students at risk of failing an examination be identified using academic and behavioural information available before the examination?

All data is **synthetic**. This is a demonstration of the planning protocol, not a real student-risk assessment system.

## Files

| File | Purpose |
|---|---|
| `model_planning_colab.ipynb` | Notebook version: generates the data, fits both models, evaluates them and saves tables and figures |
| `model_planning_colab.py` | The same experiment as a Python script |
| `uncertainty_checks.py` | 95% confidence intervals and McNemar test from the test-set results |
| `README.md` | This file |

## Environment

The script's results were verified with Python 3.12.3 and these package versions:

```bash
pip install numpy==2.5.4 pandas==3.0.6 scikit-learn==1.9.1 matplotlib==3.11.2 ipython==9.19.1
```

`uncertainty_checks.py` uses only the Python standard library.

## How to run

**Google Colab:** upload `model_planning_colab.ipynb` and choose *Runtime > Run all*.

**Locally:**

```bash
python model_planning_colab.py
python uncertainty_checks.py
```

No dataset download is needed. The main experiment writes its outputs to `model_planning_outputs/` and creates `model_planning_outputs.zip`.

## Data

2,500 observations, generated with NumPy's `default_rng(42)`. N(mean, sd) denotes a normal distribution.

| Variable | How it is generated | Range after clipping |
|---|---|---|
| `attendance_pct` | N(82, 10) | 45 to 100 |
| `prior_score` | N(70, 13) | 20 to 100 |
| `study_hours_weekly` | Gamma(shape 2.4, scale 2.8) | 0 to 25 |
| `assignment_average` | 0.60 × prior score + 0.40 × N(74, 11) | 0 to 100 |
| `assignment_completion_pct` | 0.55 × attendance + 0.45 × N(80, 12) | 20 to 100 |
| `late_submissions` | Poisson(rate), where rate = 2.2 − 0.10 × study hours, limited to 0.4 to 2.2 | 0 to 8 |

The target `failed` (1 = fail, 0 = pass) is drawn from a Bernoulli distribution with probability 1 / (1 + exp(−z)), where

```
z = -0.15
    - 0.075 * (attendance - 80)
    - 0.070 * (prior_score - 65)
    - 0.180 * (study_hours - 6)
    - 0.045 * (assignment_average - 70)
    - 0.035 * (assignment_completion - 75)
    + 0.34  * (late_submissions - 1.5)
```

## Method

| Setting | Value |
|---|---|
| Train-test split | 75:25, stratified (1,875 / 625), seed 42 |
| Preprocessing | Median imputation and standardisation inside a pipeline (the generated data has no missing values) |
| Baseline | Most-frequent-class `DummyClassifier` |
| Model | Logistic regression (`lbfgs`, default L2 penalty, `max_iter=2000`) |
| Cross-validation | 5-fold stratified, training partition only |
| Decision threshold | 0.5 |
| Interpretation | Standardised coefficients; permutation importance on the test set (30 repeats, ROC-AUC) |

## Main results (held-out test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority-class baseline | 0.6432 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic regression | 0.8144 | 0.7512 | 0.7175 | 0.7339 | 0.8806 |

## Uncertainty checks

`uncertainty_checks.py` reports Wilson 95% intervals for accuracy, precision, recall and specificity, a Hanley-McNeil interval for ROC-AUC, and McNemar's test with continuity correction. It takes the confusion-matrix counts and ROC-AUC as fixed values at the top of the script, so update them if the experiment changes.

## Limitations

The observations are not from real students, and the outcome follows a logistic formula, which favours logistic regression. The results do not show real-world performance. Coefficients and feature importance describe associations, not causes.
