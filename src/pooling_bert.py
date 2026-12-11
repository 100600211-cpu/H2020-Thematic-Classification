"""
Choice of the pooling of the frozen BERT embeddings, on the VALIDATION split.

A logistic regression with a fixed C = 1.0 is trained on each pooling (mean,
max, and both concatenated) and compared by validation macro-F1. The test
split is not used. The chosen pooling is then fixed for every later model.

Outputs (in <results-dir>):
    pooling_bert_val.csv   validation macro-F1 of each pooling
    pooling_bert.json      chosen pooling

Usage:
    python src/pooling_bert.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluation_2 import evaluate, load_label_maps

C_FIXED = 1.0
POOLINGS = ["mean", "max", "mean_max"]


def load_pool(features_dir, pool, s):
    if pool == "mean_max":
        return np.hstack([np.load(features_dir / f"bert_mean_{s}.npy"),
                          np.load(features_dir / f"bert_max_{s}.npy")])
    return np.load(features_dir / f"bert_{pool}_{s}.npy")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--features-dir", default="features", type=Path)
    ap.add_argument("--results-dir", default="results/bert", type=Path)
    args = ap.parse_args(argv)
    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)

    maps = load_label_maps("l2", splits_dir=args.splits_dir)
    lab = pd.read_csv(args.data_dir / "processed" / "projects_labeled.csv"
                      ).set_index("projectID")["label_l2"]
    ids = {s: pd.read_csv(args.features_dir / f"bert_{s}_ids.csv").iloc[:, 0]
           for s in ["train", "val"]}
    y = {s: lab.loc[ids[s]].values for s in ids}

    rows = []
    for pool in POOLINGS:
        X = {s: load_pool(args.features_dir, pool, s) for s in ["train", "val"]}
        sc = StandardScaler().fit(X["train"])
        X = {s: sc.transform(X[s]) for s in X}
        clf = LogisticRegression(C=C_FIXED, max_iter=2000, random_state=0).fit(X["train"], y["train"])
        rv = evaluate(y["val"], clf.predict(X["val"]), maps)
        rows.append({"pool": pool, "dim": X["train"].shape[1], "C": C_FIXED,
                     "f1_val": rv["macro_f1"], "acc_val": rv["accuracy"]})
        print(rows[-1], flush=True)

    res = pd.DataFrame(rows).sort_values("f1_val", ascending=False)
    res.to_csv(out / "pooling_bert_val.csv", index=False)
    best = res.iloc[0]["pool"]
    json.dump({"pool": best, "C_fixed": C_FIXED}, open(out / "pooling_bert.json", "w"), indent=2)
    print("Chosen pooling:", best)
    return best


if __name__ == "__main__":
    main()
