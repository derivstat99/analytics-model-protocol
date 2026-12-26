# ================================================================
# MODEL-PLANNING EXPERIMENT: STUDENT FAILURE-RISK CLASSIFICATION
# Self-contained Google Colab script
# ================================================================
# This experiment uses SYNTHETIC data. It is a demonstration of how
# a research question can be translated into a target, predictors,
# baseline, metrics, validation strategy, and interpretability plan.
# It is NOT a real student-risk assessment system.
#
# Run this entire cell in Google Colab. No file upload is required.
# Outputs are saved in ./model_planning_outputs and downloaded as a ZIP.
# ================================================================

# 1. Imports and reproducibility
import os
import json
import zipfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
    classification_report
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_SEED = 42
N_SAMPLES = 2500
TEST_SIZE = 0.25
N_SPLITS = 5
OUTPUT_DIR = Path("model_planning_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

np.random.seed(RANDOM_SEED)

# 2. Translate the research question into the six planning components
research_question = (
    "Can students at risk of failing an examination be identified "
    "using academic and behavioural information available before the examination?"
)

target_name = "failed"
feature_names = [
    "attendance_pct",
    "prior_score",
    "study_hours_weekly",
    "assignment_average",
    "assignment_completion_pct",
    "late_submissions",
]

planning_map = pd.DataFrame([
    ["Research question", research_question,
     "Defines the intended prediction task and the point at which a prediction is made."],
    ["Target variable", "failed (1 = fail, 0 = pass)",
     "A binary outcome makes this a classification problem."],
    ["Candidate predictors", ", ".join(feature_names),
     "All predictors are assumed to be available before the examination."],
    ["Baseline method", "Most-frequent-class DummyClassifier",
     "Provides a simple reference that does not use predictor information."],
    ["Evaluation metrics", "Recall, precision, F1, accuracy, ROC-AUC",
     "Recall reflects missed at-risk cases; precision reflects false alarms; F1 balances both."],
    ["Validation strategy", "Stratified 75:25 holdout; 5-fold stratified CV on training data",
     "Preserves class proportions and reserves an independent test partition."],
    ["Interpretability", "Standardised logistic coefficients; permutation importance",
     "Shows fitted associations and how much the model relies on each feature."],
], columns=["component", "decision", "justification"])

print("=" * 78)
print("MODEL-PLANNING EXPERIMENT")
print("=" * 78)
print("Research question:", research_question)
display(planning_map)

planning_map.to_csv(OUTPUT_DIR / "framework_mapping.csv", index=False)

# 3. Generate a documented synthetic dataset
# The following distributions and coefficients are simulation assumptions.
# They are not estimated from real student records or claimed as empirical facts.
rng = np.random.default_rng(RANDOM_SEED)

attendance = np.clip(rng.normal(82, 10, N_SAMPLES), 45, 100)
prior_score = np.clip(rng.normal(70, 13, N_SAMPLES), 20, 100)
study_hours = np.clip(rng.gamma(2.4, 2.8, N_SAMPLES), 0, 25)

assignment_average = np.clip(
    0.60 * prior_score + 0.40 * rng.normal(74, 11, N_SAMPLES), 0, 100
)
assignment_completion = np.clip(
    0.55 * attendance + 0.45 * rng.normal(80, 12, N_SAMPLES), 20, 100
)
late_rate = np.clip(2.2 - study_hours * 0.10, 0.4, 2.2)
late_submissions = np.clip(rng.poisson(late_rate), 0, 8)

# Logistic data-generating process: intentionally includes learnable signal.
logit = (
    -0.15
    - 0.075 * (attendance - 80)
    - 0.070 * (prior_score - 65)
    - 0.180 * (study_hours - 6)
    - 0.045 * (assignment_average - 70)
    - 0.035 * (assignment_completion - 75)
    + 0.34 * (late_submissions - 1.5)
)
probability_of_failure = 1 / (1 + np.exp(-logit))
failed = rng.binomial(1, probability_of_failure)

data = pd.DataFrame({
    "attendance_pct": attendance,
    "prior_score": prior_score,
    "study_hours_weekly": study_hours,
    "assignment_average": assignment_average,
    "assignment_completion_pct": assignment_completion,
    "late_submissions": late_submissions,
    "failed": failed,
})

X = data[feature_names]
y = data[target_name]

dataset_summary = {
    "data_type": "synthetic",
    "n_observations": int(len(data)),
    "n_predictors": int(len(feature_names)),
    "failure_prevalence": float(y.mean()),
    "random_seed": RANDOM_SEED,
    "warning": "Synthetic demonstration only; not real student data."
}
with open(OUTPUT_DIR / "dataset_summary.json", "w") as f:
    json.dump(dataset_summary, f, indent=2)

data.to_csv(OUTPUT_DIR / "synthetic_dataset.csv", index=False)

print("\nDATASET SUMMARY")
display(pd.DataFrame([dataset_summary]))
print("\nFirst five rows:")
display(data.head())

# Plot class distribution
class_counts = y.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Pass (0)", "Fail (1)"], [class_counts.get(0, 0), class_counts.get(1, 0)])
ax.set_title("Synthetic Target-Class Distribution")
ax.set_ylabel("Number of observations")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=180)
plt.show()

# 4. Split data before model fitting
# The held-out test set is not used for fitting or cross-validation.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=y
)

print(f"\nTraining observations: {len(X_train)}")
print(f"Test observations: {len(X_test)}")
print(f"Training failure prevalence: {y_train.mean():.3f}")
print(f"Test failure prevalence: {y_test.mean():.3f}")

# 5. Define the baseline and candidate model
baseline = DummyClassifier(strategy="most_frequent")

# Imputation and scaling are inside the pipeline. During CV, they are
# refitted using only the training fold, helping prevent data leakage.
logistic_model = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000, solver="lbfgs",
                                      random_state=RANDOM_SEED))
])

baseline.fit(X_train, y_train)
logistic_model.fit(X_train, y_train)

# 6. Evaluate on the held-out test set
def evaluate_model(model_name, estimator, X_eval, y_eval):
    predictions = estimator.predict(X_eval)
    probabilities = estimator.predict_proba(X_eval)[:, 1]
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_eval, predictions),
        "precision": precision_score(y_eval, predictions, zero_division=0),
        "recall": recall_score(y_eval, predictions, zero_division=0),
        "f1": f1_score(y_eval, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_eval, probabilities),
    }, predictions, probabilities

baseline_result, baseline_predictions, baseline_probabilities = evaluate_model(
    "Majority-class baseline", baseline, X_test, y_test
)
model_result, model_predictions, model_probabilities = evaluate_model(
    "Logistic regression", logistic_model, X_test, y_test
)

test_metrics = pd.DataFrame([baseline_result, model_result])
test_metrics.to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

print("\nHELD-OUT TEST METRICS")
display(test_metrics.round(4))

# 7. Five-fold stratified cross-validation on training data only
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

cv_results = cross_validate(
    logistic_model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
)

cv_summary = pd.DataFrame([
    {
        "metric": metric,
        "mean": np.mean(cv_results[f"test_{metric}"]),
        "std": np.std(cv_results[f"test_{metric}"], ddof=1),
    }
    for metric in scoring
])
cv_summary.to_csv(OUTPUT_DIR / "cross_validation_summary.csv", index=False)

print("\nFIVE-FOLD STRATIFIED CROSS-VALIDATION (TRAINING PARTITION ONLY)")
display(cv_summary.round(4))

# 8. Confusion matrix and classification report
cm = confusion_matrix(y_test, model_predictions, labels=[0, 1])
cm_df = pd.DataFrame(
    cm,
    index=["Actual pass", "Actual fail"],
    columns=["Predicted pass", "Predicted fail"]
)
cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

print("\nCONFUSION MATRIX")
display(cm_df)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test, model_predictions,
    target_names=["Pass", "Fail"],
    zero_division=0
))

fig, ax = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Pass", "Fail"]
).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Logistic Regression: Held-Out Test Set")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180)
plt.show()

# ROC curve
fig, ax = plt.subplots(figsize=(5.5, 4.5))
RocCurveDisplay.from_predictions(y_test, model_probabilities, ax=ax)
ax.plot([0, 1], [0, 1], "--", linewidth=1, label="Chance reference")
ax.set_title("ROC Curve: Logistic Regression")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=180)
plt.show()

# 9. Interpretability A: standardised logistic regression coefficients
fitted_coefficients = logistic_model.named_steps["classifier"].coef_[0]
coefficient_table = pd.DataFrame({
    "feature": feature_names,
    "standardised_coefficient": fitted_coefficients,
    "odds_ratio_per_one_sd": np.exp(fitted_coefficients),
})
coefficient_table["direction_of_association"] = np.where(
    coefficient_table["standardised_coefficient"] >= 0,
    "Positive association with predicted failure odds",
    "Negative association with predicted failure odds"
)
coefficient_table["absolute_coefficient"] = coefficient_table[
    "standardised_coefficient"
].abs()
coefficient_table = coefficient_table.sort_values(
    "absolute_coefficient", ascending=False
).drop(columns=["absolute_coefficient"])

coefficient_table.to_csv(OUTPUT_DIR / "coefficient_interpretation.csv", index=False)

print("\nSTANDARDISED LOGISTIC REGRESSION COEFFICIENTS")
display(coefficient_table.round(4))

# 10. Interpretability B: permutation importance on held-out test data
# Importance is the mean decrease in ROC-AUC after randomly permuting a feature.
permutation = permutation_importance(
    logistic_model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=30,
    random_state=RANDOM_SEED,
)

importance_table = pd.DataFrame({
    "feature": feature_names,
    "mean_auc_decrease": permutation.importances_mean,
    "std_auc_decrease": permutation.importances_std,
}).sort_values("mean_auc_decrease", ascending=False)

importance_table.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)

print("\nPERMUTATION IMPORTANCE")
display(importance_table.round(4))

plot_importance = importance_table.sort_values("mean_auc_decrease")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(
    plot_importance["feature"],
    plot_importance["mean_auc_decrease"],
    xerr=plot_importance["std_auc_decrease"],
    capsize=3
)
ax.set_title("Permutation Importance on Held-Out Test Data")
ax.set_xlabel("Mean decrease in ROC-AUC after permutation")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "permutation_importance.png", dpi=180)
plt.show()

# 11. Save a concise machine-readable run summary
summary = {
    "research_question": research_question,
    "data_type": "synthetic",
    "n_samples": int(N_SAMPLES),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "test_metrics": test_metrics.round(6).to_dict(orient="records"),
    "cross_validation": cv_summary.round(6).to_dict(orient="records"),
    "interpretation_note": (
        "Coefficients and permutation importance describe model associations/reliance, "
        "not causal effects. Synthetic results do not establish real-world validity."
    )
}
with open(OUTPUT_DIR / "experiment_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# 12. Create a ZIP of all outputs and offer download in Google Colab
zip_name = "model_planning_outputs.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file_path in OUTPUT_DIR.rglob("*"):
        if file_path.is_file():
            zipf.write(file_path, arcname=str(file_path))

print("\n" + "=" * 78)
print("EXPERIMENT COMPLETE")
print("=" * 78)
print(f"All output files are in: {OUTPUT_DIR.resolve()}")
print(f"Output archive created: {Path(zip_name).resolve()}")

# In Google Colab, automatically trigger download of the ZIP.
try:
    from google.colab import files
    files.download(zip_name)
except Exception:
    print("Not running in Google Colab. Download the ZIP from the current working directory.")
