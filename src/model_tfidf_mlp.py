"""
Phase 3 - TF-IDF + neural network (PyTorch), with the team's common MLP
(mlp_pipeline.run_mlp): same architecture grid, same training loop, same
early stopping and same evaluation as the other representations.

The one TF-IDF-specific step is a dimensionality reduction before the network.
The TF-IDF matrix has ~22,000 rows x ~21,000 columns and is >99% zeros. The
MLP works with dense tensors, so passing it as it is would mean ~1.9 GB for the
training split alone, and a first layer of 21,000 x 512 weights (~11 million
parameters) learnt from only 22,000 examples, which overfits easily.

So the TF-IDF vectors are projected onto their N_SVD main directions with a
truncated SVD (the PCA variant for sparse matrices; on TF-IDF this is the
classical "latent semantic analysis"). The SVD and the scaler are fitted on
the TRAINING split only and applied unchanged to validation and test.
With --svd 0 the full TF-IDF is used instead (needs several GB of RAM).

Inputs:
    features/tfidf_{train,val,test}.npz and tfidf_*_ids.csv  (rep_tfidf.py)
    data/processed/projects_labeled.csv                      (data_prep.py)
    splits/label_maps.json                                   (make_label_maps.py)

Outputs (results/), written by run_mlp:
    mlp_tfidf_svd{N}_{level}_val.csv, ..._curves.csv/.png, ..._test.json,
    ..._test_por_clase.csv, ..._test_confusion.csv
    tfidf_svd{N}_{level}_mlp_test.csv   predictions, for the team comparison
And from this script: tfidf_svd{N}_{level}_svd.json (variance kept).

Usage (from the project folder, with evaluation_2.py and mlp_pipeline.py in src/):
    python src/model_tfidf_mlp.py --quick    # small grid, to check it runs
    python src/model_tfidf_mlp.py            # full grid (level 2)
    python src/model_tfidf_mlp.py --level l1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from evaluation_2 import load_label_maps
from mlp_pipeline import run_mlp

SEED = 42
N_SVD = 500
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
        y[s] = lab.loc[ids[s]].values
    return X, y, ids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="l2", choices=["l2", "l1"])
    ap.add_argument("--svd", default=N_SVD, type=int,
                    help="SVD components before the network (0 = full TF-IDF)")
    ap.add_argument("--quick", action="store_true", help="small grid (GRID_QUICK)")
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--features-dir", default="features", type=Path)
    ap.add_argument("--results-dir", default="results/tfidf", type=Path)
    args = ap.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    maps = load_label_maps(args.level, splits_dir=args.splits_dir)
    X, y, ids = load_data(args.features_dir, args.data_dir, args.level)

    if args.svd > 0:
        name = f"tfidf_svd{args.svd}_{args.level}"
        svd = TruncatedSVD(n_components=args.svd, random_state=SEED)
        Z = {"train": svd.fit_transform(X["train"])}
        for s in ["val", "test"]:
            Z[s] = svd.transform(X[s])
        sc = StandardScaler().fit(Z["train"])
        X = {s: sc.transform(Z[s]).astype("float32") for s in SPLITS}
        kept = float(100 * svd.explained_variance_ratio_.sum())
        print(f"SVD: {args.svd} components keep {kept:.1f}% of the TF-IDF variance")
        json.dump({"n_components": args.svd, "explained_variance_pct": kept},
                  open(args.results_dir / f"{name}_svd.json", "w"), indent=2)
    else:
        name = f"tfidf_full_{args.level}"  # run_mlp makes it dense

    print({s: X[s].shape for s in SPLITS}, "| classes:", len(maps["codes"]))
    run_mlp(X["train"], y["train"], X["val"], y["val"], X["test"], y["test"], maps,
            name=name, ids_test=ids["test"], results_dir=args.results_dir,
            quick=args.quick, seed=SEED)


if __name__ == "__main__":
    main()
