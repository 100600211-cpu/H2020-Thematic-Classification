"""
Neural network (PyTorch) on the frozen BERT embeddings, with the shared pipeline
of mlp_pipeline.py: the same grid of 48 configurations as for Word2Vec and
TF-IDF, chosen on validation with macro-F1 and early stopping, and a single
evaluation on test with a 95 % bootstrap interval.

Outputs (in <results-dir>): mlp_bert_mean_<level>_val.csv, ..._curves.csv/.png,
mlp_bert_mean_<level>_test.json, ..._test_por_clase.csv, ..._test_confusion.csv
and bert_mean_<level>_mlp_test.csv (predictions).

Usage:
    python src/run_bert_mlp.py --level l2
    python src/run_bert_mlp.py --level l1
"""

import argparse
from pathlib import Path

from evaluation_2 import load_label_maps
from linearregression_bert import POOL, load_features
from mlp_pipeline import run_mlp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="l2", choices=["l2", "l1"])
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--features-dir", default="features", type=Path)
    ap.add_argument("--results-dir", default="results/bert", type=Path)
    args = ap.parse_args(argv)

    maps = load_label_maps(args.level, splits_dir=args.splits_dir)
    X, y, ids = load_features(args.features_dir, args.data_dir, args.level)
    print({s: X[s].shape for s in X}, "classes:", len(maps["codes"]), flush=True)
    return run_mlp(X["train"], y["train"], X["val"], y["val"], X["test"], y["test"], maps,
                   name=f"bert_{POOL}_{args.level}", ids_test=ids["test"],
                   results_dir=str(args.results_dir))


if __name__ == "__main__":
    main()
