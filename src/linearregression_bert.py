"""
Logistic regression on the frozen BERT embeddings (pooling chosen by pooling_bert.py).

Same protocol as the other models: StandardScaler fitted on train, C chosen on
the validation split with macro-F1, a single evaluation on the test split with
a 95 % bootstrap interval (evaluation_2.py). Run it once per label level.

Outputs (in <results-dir>):
    logreg_bert_<level>_val.csv          validation macro-F1 for every C
    logreg_bert_<level>_test.json        chosen C and test metrics with intervals
    logreg_bert_<level>_test_por_clase.csv, logreg_bert_<level>_test_confusion.csv
    bert_logreg_<level>_test.csv         test predictions (projectID, y_true, y_pred)

Usage:
    python src/linearregression_bert.py --level l2
    python src/linearregression_bert.py --level l1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluation_2 import evaluate, load_label_maps, save_predictions

SEED = 42
POOL = "mean"                      # chosen on validation by pooling_bert.py
C_GRID = [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 1.0]
SPLITS = ["train", "val", "test"]


def load_features(features_dir, data_dir, level, pool=POOL):
    """Standardised embeddings (scaler fitted on train) and labels of each split."""
    lab = pd.read_csv(Path(data_dir) / "processed" / "projects_labeled.csv"
                      ).set_index("projectID")[f"label_{level}"]
    ids = {s: pd.read_csv(Path(features_dir) / f"bert_{s}_ids.csv").iloc[:, 0].values for s in SPLITS}
    X = {s: np.load(Path(features_dir) / f"bert_{pool}_{s}.npy") for s in SPLITS}
    y = {s: lab.loc[ids[s]].values for s in SPLITS}
    sc = StandardScaler().fit(X["train"])
    X = {s: sc.transform(X[s]) for s in SPLITS}
    return X, y, ids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="l2", choices=["l2", "l1"])
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--features-dir", default="features", type=Path)
    ap.add_argument("--results-dir", default="results/bert", type=Path)
    args = ap.parse_args(argv)
    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    tag = f"logreg_bert_{args.level}"

    maps = load_label_maps(args.level, splits_dir=args.splits_dir)
    X, y, ids = load_features(args.features_dir, args.data_dir, args.level)

    # 1) Grid of C on validation
    rows = []
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(X["train"], y["train"])
        rv = evaluate(y["val"], clf.predict(X["val"]), maps)
        rt = evaluate(y["train"], clf.predict(X["train"]), maps)
        rows.append({"pool": POOL, "C": C, "f1_val": rv["macro_f1"],
                     "acc_val": rv["accuracy"], "f1_train": rt["macro_f1"]})
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / f"{tag}_val.csv", index=False)
    best = res.loc[res["f1_val"].idxmax()]
    best_C = float(best["C"])
    print("Chosen:", POOL, best_C)

    # 2) Single evaluation on test
    clf = LogisticRegression(C=best_C, max_iter=2000, random_state=SEED).fit(X["train"], y["train"])
    pt = clf.predict(X["test"])
    r = evaluate(y["test"], pt, maps, ci=True)
    lo, hi = r["ci"]["macro_f1"]
    print(f"TEST acc={r['accuracy']:.4f} F1 macro={r['macro_f1']:.4f} IC95%=[{lo:.4f}, {hi:.4f}]")

    r["per_class"].to_csv(out / f"{tag}_test_por_clase.csv", index=False)
    r["confusion"].to_csv(out / f"{tag}_test_confusion.csv")
    save_predictions(ids["test"], y["test"], pt, out / f"bert_logreg_{args.level}_test.csv")
    json.dump({"level": args.level, "pool": POOL, "C": best_C, "f1_val": float(best["f1_val"]),
               "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "ic95": [lo, hi],
               "ic95_acc": list(r["ci"]["accuracy"])},
              open(out / f"{tag}_test.json", "w"), indent=2)


if __name__ == "__main__":
    main()
