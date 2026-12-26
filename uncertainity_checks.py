"""Recreates the confidence intervals and McNemar test from the test-set confusion matrix.
Standard library only. Run: python uncertainty_checks.py"""
from math import sqrt, erfc

TN, FP, FN, TP = 349, 53, 63, 160
AUC = 0.8806
Z = 1.96

def wilson(k, n):
    p = k / n
    d = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / d
    half = Z * sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return p, centre - half, centre + half

n = TN + FP + FN + TP
for name, k, m in [("Accuracy", TP + TN, n), ("Precision", TP, TP + FP),
                   ("Recall", TP, TP + FN), ("Specificity", TN, TN + FP)]:
    p, lo, hi = wilson(k, m)
    print(f"{name:12s} {p:.4f}  95% CI {lo:.3f} to {hi:.3f}")

# Hanley-McNeil standard error for ROC-AUC
pos, neg = TP + FN, TN + FP
q1, q2 = AUC / (2 - AUC), 2 * AUC ** 2 / (1 + AUC)
se = sqrt((AUC * (1 - AUC) + (pos - 1) * (q1 - AUC ** 2) + (neg - 1) * (q2 - AUC ** 2)) / (pos * neg))
print(f"{'ROC-AUC':12s} {AUC:.4f}  95% CI {AUC - Z * se:.3f} to {AUC + Z * se:.3f}")

# McNemar test against the always-pass baseline
b, c = FP, TP  # only baseline correct, only logistic regression correct
chi2 = (abs(b - c) - 1) ** 2 / (b + c)
print(f"McNemar chi-square = {chi2:.2f}, p = {erfc(sqrt(chi2 / 2)):.2e}")