"""
Neural network (PyTorch) on the Word2Vec document vectors, with the shared
pipeline of mlp_pipeline.py: the same grid of 48 configurations as for the
contextual embeddings, chosen on validation with macro-F1 and early stopping,
and a single evaluation on test with a 95 % bootstrap interval.

The inputs are standardised with a StandardScaler fitted on train, as the
assignment recommends for Word2Vec.

Outputs (in <results-dir>): mlp_w2v_<level>_val.csv, mlp_w2v_<level>_curves.csv/.png,
mlp_w2v_<level>_test.json, mlp_w2v_<level>_test_por_clase.csv,
mlp_w2v_<level>_test_confusion.csv and w2v_<level>_mlp_test.csv (predictions).

Usage (from the root of the repository):
    python src/run_word2vec_mlp.py --level l2
    python src/run_word2vec_mlp.py --level l1
"""

import argparse
from pathlib import Path

from evaluation_2 import load_label_maps
from logreg_word2vec import load_features
from mlp_pipeline import run_mlp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="l2", choices=["l2", "l1"])
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--features-dir", default="features", type=Path)
    ap.add_argument("--results-dir", default="results/word2vec", type=Path)
    args = ap.parse_args(argv)

    maps = load_label_maps(args.level, splits_dir=args.splits_dir)
    X, y, ids = load_features(args.features_dir, args.data_dir, args.level)
    print({s: X[s].shape for s in X}, "classes:", len(maps["codes"]), flush=True)
    run_mlp(X["train"], y["train"], X["val"], y["val"], X["test"], y["test"], maps,
            name=f"w2v_{args.level}", ids_test=ids["test"], results_dir=str(args.results_dir))


if __name__ == "__main__":
    main()
