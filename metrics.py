import numpy as np
from scipy.stats import norm
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, f1_score, cohen_kappa_score, accuracy_score
)
from statsmodels.stats.proportion import proportion_confint


# ====== AUC CI (DeLong近似/方差法) ======
def delong_auc_ci(y_true, y_score, alpha=0.95):
    from math import sqrt
    auc = roc_auc_score(y_true, y_score)
    y_true = np.array(y_true)
    m = np.sum(y_true)
    n = len(y_true) - m
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    auc_var = (auc * (1 - auc) + (m - 1) * (q1 - auc**2) + (n - 1) * (q2 - auc**2)) / (m * n)
    auc_std = sqrt(auc_var)
    z = norm.ppf(1 - (1 - alpha) / 2)
    lower = max(0, auc - z * auc_std)
    upper = min(1, auc + z * auc_std)
    return auc, lower, upper


# ====== 通用指标 CI ======
def metric_with_ci(y_true, y_score, metric="auc", alpha=0.95, threshold=0.5, method="wilson"):
    """
    metric: auc | sensitivity | specificity | ppv | npv | acc | f1 | kappa
    """
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # --- AUC ---
    if metric == "auc":
        val, lo, hi = delong_auc_ci(y_true, y_score, alpha)

    # --- Sensitivity ---
    elif metric == "sensitivity":
        val = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        lo, hi = proportion_confint(tp, tp + fn, alpha=1-alpha, method=method)

    # --- Specificity ---
    elif metric == "specificity":
        val = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        lo, hi = proportion_confint(tn, tn + fp, alpha=1-alpha, method=method)

    # --- PPV ---
    elif metric == "ppv":
        val = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        lo, hi = proportion_confint(tp, tp + fp, alpha=1-alpha, method=method)

    # --- NPV ---
    elif metric == "npv":
        val = tn / (tn + fn) if (tn + fn) > 0 else np.nan
        lo, hi = proportion_confint(tn, tn + fn, alpha=1-alpha, method=method)

    # --- Accuracy ---
    elif metric == "acc":
        val = accuracy_score(y_true, y_pred)
        lo, hi = proportion_confint(tp + tn, len(y_true), alpha=1-alpha, method=method)

    # --- F1 Score ---
    elif metric == "f1":
        val = f1_score(y_true, y_pred)
        # F1 没有标准的解析 CI，一般用 bootstrap，这里给 NaN 占位
        lo, hi = np.nan, np.nan

    # --- Kappa Value ---
    elif metric == "kappa":
        val = cohen_kappa_score(y_true, y_pred)
        # Kappa CI 一般用 bootstrap，这里给 NaN 占位
        lo, hi = np.nan, np.nan

    else:
        raise ValueError("Unsupported metric")

    return val, lo, hi
