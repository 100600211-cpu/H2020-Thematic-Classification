"""
Common evaluation code. EVERY model of the project is evaluated with these
functions, so that all the results are computed in the same way and can be
compared.

Convention: labels and predictions are always passed as EuroSciVoc codes
(the values of label_l2 / label_l1 in projects_labeled.csv), never as the
internal 0..K-1 indices of a network. Use to_index() / to_code() to convert.

Typical use:
    from evaluation_2 import load_label_maps, to_code, evaluate, save_predictions

    maps = load_label_maps("l2")
    y_pred = to_code(pred_indices, maps)            # network output -> codes
    res = evaluate(y_true, y_pred, maps)
    print(res["accuracy"], res["macro_f1"])
    save_predictions(ids, y_true, y_pred, "results/finetune_l2_test.csv")

For the final test evaluation, ask also for the bootstrap interval:
    res = evaluate(y_true, y_pred, maps, ci=True)
    lo, hi = res["ci"]["macro_f1"]
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

# Bootstrap settings, shared by every model so the intervals are comparable
N_BOOT = 1000
SEED = 42


# ---------------------------------------------------------------------------
# Class numbering
# ---------------------------------------------------------------------------
def load_label_maps(level, splits_dir="splits"):
    """
    level: "l2" (39 classes) or "l1" (6 classes).
    Returns a dict with:
        codes     list of EuroSciVoc codes; position = class index
        names     list of class names, same order
        code2idx  {code -> index}
    """
    with open(Path(splits_dir) / "label_maps.json") as f:
        m = json.load(f)[level]
    m["code2idx"] = {c: i for i, c in enumerate(m["codes"])}
    return m


def to_index(codes, maps):
    """EuroSciVoc codes -> class indices 0..K-1 (for training a network)."""
    return np.array([maps["code2idx"][int(c)] for c in codes])


def to_code(indices, maps):
    """Class indices 0..K-1 (network output) -> EuroSciVoc codes."""
    return np.array([maps["codes"][int(i)] for i in indices])


# ---------------------------------------------------------------------------
# Uncertainty of the test result
# ---------------------------------------------------------------------------
def bootstrap_ci(y_true, y_pred, maps, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    """
    Bootstrap interval (resampling the projects with replacement) of the
    macro-F1 and of the accuracy. Every class of the level is always included,
    exactly as in evaluate().

    Returns a dict:
        macro_f1   (low, high)
        accuracy   (low, high)
    """
    idx = maps["code2idx"]
    K = len(maps["codes"])
    t = np.array([idx[int(c)] for c in y_true])
    p = np.array([idx[int(c)] for c in y_pred])
    rng = np.random.default_rng(seed)
    n = len(t)
    f1s, accs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        cm = np.bincount(t[i] * K + p[i], minlength=K * K).reshape(K, K)
        tp = np.diag(cm)
        denom = cm.sum(0) + cm.sum(1)          # = 2*tp + fp + fn
        f1s.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0).mean())
        accs.append(tp.sum() / n)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"macro_f1": tuple(float(v) for v in np.percentile(f1s, q)),
            "accuracy": tuple(float(v) for v in np.percentile(accs, q))}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def evaluate(y_true, y_pred, maps, ci=False):
    """
    y_true, y_pred: EuroSciVoc codes.

    Every class of the level is always included (labels=maps["codes"]), even
    if the model never predicts it: such a class gets F1 = 0 and pulls the
    macro-F1 down, which is exactly what the macro-F1 is meant to show.

    ci: if True, also computes the bootstrap 95 % interval (use it for the
    final test evaluation; leave it False when tuning on validation).

    Returns a dict:
        accuracy     fraction of correct predictions
        macro_f1     mean of the per-class F1, every class with the same weight
        per_class    DataFrame: code, name, support, precision, recall, f1
        confusion    DataFrame: rows = true class, columns = predicted class
        ci           (only if ci=True) {"macro_f1": (lo, hi), "accuracy": (lo, hi)}
    """
    labels = maps["codes"]
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    per_class = pd.DataFrame({
        "code": labels, "name": maps["names"], "support": sup,
        "precision": prec, "recall": rec, "f1": f1,
    })
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels),
                      index=maps["names"], columns=maps["names"])
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion": cm,
    }
    if ci:
        out["ci"] = bootstrap_ci(y_true, y_pred, maps)
    return out


# ---------------------------------------------------------------------------
# Predictions on disk (for the comparison and the error analysis)
# ---------------------------------------------------------------------------
def save_predictions(project_ids, y_true, y_pred, path):
    """Saves one row per project: projectID, y_true, y_pred (EuroSciVoc codes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"projectID": project_ids, "y_true": y_true,
                  "y_pred": y_pred}).to_csv(path, index=False)


def load_predictions(path):
    return pd.read_csv(path)