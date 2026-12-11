"""
Phase 3 - TF-IDF + logistic regression (scikit-learn).

Reads the TF-IDF matrices built by rep_tfidf.py, chooses the hyperparameters
on the VALIDATION split only (macro-F1), and evaluates the chosen model ONCE on
the test split with the team's common evaluation code (evaluation_2.py).

Why logistic regression: it is the standard linear classifier for TF-IDF. It
works directly on the sparse matrix (no need to make it dense), it handles the
39 classes at once (multinomial), and its weights can be read as "which terms
push a project towards each class".

No StandardScaler here, unlike the embeddings scripts: every TF-IDF row is
already L2-normalised, and centring a sparse matrix would make it dense.

Hyperparameters searched:
    C             inverse regularisation strength (small C = simpler model)
    class_weight  None, or "balanced" (each class weighs the inverse of its
                  frequency, so the small classes count more in training)

Inputs:
    features/tfidf_{train,val,test}.npz and tfidf_*_ids.csv  (rep_tfidf.py)
    data/processed/projects_labeled.csv                      (data_prep.py)
    splits/label_maps.json                                   (make_label_maps.py)

Outputs (results/):
    logreg_tfidf_{level}_val.csv          one row per configuration tried
    logreg_tfidf_{level}_val_curve.png    validation curve (macro-F1 vs C)
    logreg_tfidf_{level}_test.json        chosen configuration + test metrics
    logreg_tfidf_{level}_test_por_clase.csv, ..._test_confusion.csv
    logreg_tfidf_{level}_top_terms.csv    highest-weight terms of each class
    tfidf_logreg_{level}_test.csv         predictions, for the team comparison

Usage (from the project folder, with evaluation_2.py in src/):
    python src/model_tfidf_logreg.py              # level 2 (39 classes)
    python src/model_tfidf_logreg.py --level l1   # level 1 (6 classes)
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from evaluation_2 import load_label_maps, evaluate, save_predictions

SEED = 42
C_GRID = [0.3, 1, 3, 10, 30, 100]
CLASS_WEIGHTS = [None, "balanced"]
SPLITS = ["train", "val", "test"]


def load_data(features_dir, data_dir, level):
    """X (sparse) and y (EuroSciVoc codes) of each split, rows aligned by projectID."""
    lab = pd.read_csv(data_dir / "processed" / "projects_labeled.csv",
                      usecols=["projectID", f"label_{level}"]
                      ).set_index("projectID")[f"label_{level}"]
    X, y, ids = {}, {}, {}
    for s in SPLITS:
        X[s] = sp.load_npz(features_dir / f"tfidf_{s}.npz").tocsr()
        ids[s] = pd.read_csv(features_dir / f"tfidf_{s}_ids.csv")["projectID"].values
        assert X[s].shape[0] == len(ids[s]), f"{s}: rows of X and ids differ"
        y[s] = lab.loc[ids[s]].values  # same order as the rows of X
    return X, y, ids


def fit(C, cw, X, y):
    return LogisticRegression(C=C, class_weight=cw, max_iter=3000,
                              random_state=SEED).fit(X, y)


def plot_val_curve(res, path, level):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    styles = {"None": ("#2a78d6", "no class weights"),
              "balanced": ("#d97a1e", "class_weight = balanced")}
    for cw, (color, label) in styles.items():
        r = res[res["class_weight"] == cw].sort_values("C")
        ax.semilogx(r["C"], r["f1_val"], "o-", color=color, lw=2,
                    label=f"{label}: validation")
        ax.semilogx(r["C"], r["f1_train"], "o--", color=color, lw=1,
                    alpha=0.6, label=f"{label}: train")
    best = res.loc[res["f1_val"].idxmax()]
    ax.axvline(best["C"], color="#52514e", ls=":", lw=1)
    ax.set_xlabel("C (inverse regularisation strength)")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"TF-IDF + logistic regression, {level}: validation curve",
                 loc="left", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_terms(clf, vec, maps, k=10):
    """The k terms with the largest weight for each class."""
    vocab = np.array(vec.get_feature_names_out())
    name = dict(zip(maps["codes"], maps["names"]))
    rows = []
    for code, w in zip(clf.classes_, clf.coef_):
        rows.append({"code": int(code), "name": name[int(code)],
                     "top_terms": ", ".join(vocab[np.argsort(w)[::-1][:k]])})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="l2", choices=["l2", "l1"])
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--features-dir", default="features", type=Path)
    ap.add_argument("--results-dir", default="results/tfidf", type=Path)
    args = ap.parse_args(argv)
    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    tag = f"logreg_tfidf_{args.level}"

    maps = load_label_maps(args.level, splits_dir=args.splits_dir)
    X, y, ids = load_data(args.features_dir, args.data_dir, args.level)
    print({s: X[s].shape for s in SPLITS}, "| classes:", len(maps["codes"]))

    # ---- 1. Hyperparameter search on validation -----------------------------
    rows = []
    for cw in CLASS_WEIGHTS:
        for C in C_GRID:
            t0 = time.time()
            clf = fit(C, cw, X["train"], y["train"])
            rv = evaluate(y["val"], clf.predict(X["val"]), maps)
            rt = evaluate(y["train"], clf.predict(X["train"]), maps)
            rows.append({"class_weight": str(cw), "C": C,
                         "f1_val": rv["macro_f1"], "acc_val": rv["accuracy"],
                         "f1_train": rt["macro_f1"], "acc_train": rt["accuracy"],
                         "seconds": round(time.time() - t0, 1)})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.sort_values("f1_val", ascending=False).to_csv(out / f"{tag}_val.csv", index=False)
    plot_val_curve(res, out / f"{tag}_val_curve.png", args.level)

    best = res.loc[res["f1_val"].idxmax()]
    best_C = float(best["C"])
    best_cw = None if best["class_weight"] == "None" else best["class_weight"]
    print(f"Chosen on validation: C={best_C}, class_weight={best_cw}, "
          f"macro-F1 val={best['f1_val']:.4f}")

    # ---- 2. Single evaluation on test ---------------------------------------
    clf = fit(best_C, best_cw, X["train"], y["train"])
    pred = clf.predict(X["test"])
    r = evaluate(y["test"], pred, maps, ci=True)
    lo, hi = r["ci"]["macro_f1"]
    alo, ahi = r["ci"]["accuracy"]
    print(f"TEST acc={r['accuracy']:.4f} IC95%=[{alo:.4f}, {ahi:.4f}] | "
          f"macro-F1={r['macro_f1']:.4f} IC95%=[{lo:.4f}, {hi:.4f}]")

    r["per_class"].to_csv(out / f"{tag}_test_por_clase.csv", index=False)
    r["confusion"].to_csv(out / f"{tag}_test_confusion.csv")
    save_predictions(ids["test"], y["test"], pred,
                     out / f"tfidf_logreg_{args.level}_test.csv")
    vec = joblib.load(args.features_dir / "tfidf_vectorizer.joblib")
    top_terms(clf, vec, maps).to_csv(out / f"{tag}_top_terms.csv", index=False)
    json.dump({"representation": "tfidf", "model": "logreg", "level": args.level,
               "C": best_C, "class_weight": str(best_cw),
               "f1_val": float(best["f1_val"]), "acc_val": float(best["acc_val"]),
               "accuracy": r["accuracy"], "ic95_acc": [alo, ahi],
               "macro_f1": r["macro_f1"], "ic95": [lo, hi]},
              open(out / f"{tag}_test.json", "w"), indent=2)


if __name__ == "__main__":
    main()
