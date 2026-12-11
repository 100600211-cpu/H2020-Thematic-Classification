"""
Phase 2 - TF-IDF representation.

Reads the lemmas produced by preprocess.py and the shared partition, and builds
one sparse TF-IDF matrix per split. The vectorizer (vocabulary and IDF weights)
is fitted on the TRAINING split only and then applied unchanged to validation
and test.

Outputs:
    features/tfidf_{train,val,test}.npz     sparse matrices (scipy CSR)
    features/tfidf_{train,val,test}_ids.csv projectID of each row, in order
    features/tfidf_vectorizer.joblib        fitted vectorizer
    figures/tfidf_*.png, figures/tfidf_numbers.json

Usage:
    python src/rep_tfidf.py --data-dir data
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 42

# Vocabulary pruning by document frequency (course slide 17; assignment A.2).
MIN_DF = 5      # drop terms in fewer than 5 training abstracts (typos, names)
MAX_DF = 0.5    # drop terms in more than 50% of them (corpus boilerplate)
NGRAMS = (1, 1) # unigrams; (1, 2) would add bigrams such as "machine learning"

# --- style (same as eda.py) -------------------------------------------------
SURFACE, INK2, GRID, BLUE, GREY = "#fcfcfb", "#52514e", "#e4e3df", "#2a78d6", "#c9c8c3"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def load(data_dir, splits_dir):
    lem = pd.read_csv(data_dir / "processed" / "lemmas.csv",
                      keep_default_na=False)          # empty string, not NaN
    lab = pd.read_csv(data_dir / "processed" / "projects_labeled.csv",
                      usecols=["projectID", "label_l1", "label_l1_name"])
    spl = pd.read_csv(splits_dir / "splits.csv")
    # Row order of every matrix = order of splits.csv within each split.
    return spl.merge(lem, on="projectID").merge(lab, on="projectID")


def build_vectorizer(min_df=MIN_DF, max_df=MAX_DF, ngrams=NGRAMS):
    # The text is already tokenized, lemmatized and lowercased by spaCy, so the
    # vectorizer only has to split on spaces.
    return TfidfVectorizer(
        tokenizer=str.split, preprocessor=None, lowercase=False,
        token_pattern=None, ngram_range=ngrams,
        min_df=min_df, max_df=max_df,
        sublinear_tf=True,   # 1 + log(count): a term repeated 10 times is not 10x as important
        norm="l2",           # unit-length rows: long and short abstracts are comparable
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--out-dir", default="features", type=Path)
    ap.add_argument("--fig-dir", default="figures", type=Path)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    df = load(args.data_dir, args.splits_dir)
    parts = {s: df[df["split"] == s] for s in ["train", "val", "test"]}

    # ---- 1. Fit on train, transform the three splits ------------------------
    vec = build_vectorizer()
    X = {"train": vec.fit_transform(parts["train"]["lemmas"])}
    for s in ["val", "test"]:
        X[s] = vec.transform(parts[s]["lemmas"])

    for s in X:
        sp.save_npz(args.out_dir / f"tfidf_{s}.npz", X[s].tocsr())
        parts[s][["projectID"]].to_csv(args.out_dir / f"tfidf_{s}_ids.csv",
                                       index=False)
    joblib.dump(vec, args.out_dir / "tfidf_vectorizer.joblib")

    # ---- 2. Diagnostics -----------------------------------------------------
    vocab = np.array(vec.get_feature_names_out())
    nums = {"min_df": MIN_DF, "max_df": MAX_DF, "ngram_range": list(NGRAMS),
            "vocab_size": int(len(vocab))}

    # Vocabulary before pruning, to report what min_df / max_df removed.
    full = build_vectorizer(min_df=1, max_df=1.0)
    full.fit(parts["train"]["lemmas"])
    df_counts = np.asarray(
        (full.transform(parts["train"]["lemmas"]) > 0).sum(axis=0)).ravel()
    n_train = X["train"].shape[0]
    nums["vocab_before_pruning"] = int(len(df_counts))
    nums["removed_rare"] = int((df_counts < MIN_DF).sum())
    nums["removed_common"] = int((df_counts > MAX_DF * n_train).sum())
    full_vocab = np.array(full.get_feature_names_out())
    nums["removed_common_terms"] = full_vocab[df_counts > MAX_DF * n_train].tolist()

    for s, M in X.items():
        nnz = np.diff(M.tocsr().indptr)          # non-zero terms per document
        nums[s] = {
            "shape": list(M.shape),
            "density_pct": 100 * M.nnz / (M.shape[0] * M.shape[1]),
            "terms_per_doc_median": float(np.median(nnz)),
            "empty_docs": int((nnz == 0).sum()),
        }

    idf = vec.idf_
    order = np.argsort(idf)
    nums["lowest_idf_terms"] = vocab[order[:15]].tolist()
    nums["highest_idf_terms"] = vocab[order[-15:]].tolist()

    # ---- 3. Figures ---------------------------------------------------------
    # 3a. Document frequency of every term, sorted, with the pruning thresholds.
    ranked = np.sort(df_counts)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.loglog(np.arange(1, len(ranked) + 1), ranked, color=BLUE, lw=2)
    ax.axhline(MIN_DF, color=INK2, ls="--", lw=1)
    ax.axhline(MAX_DF * n_train, color=INK2, ls="--", lw=1)
    ax.text(1.2, MIN_DF * 0.6, f"min_df = {MIN_DF}: rarer terms removed",
            color=INK2, fontsize=9, va="top")
    ax.text(len(ranked) * 0.02, MAX_DF * n_train * 0.75,
            f"max_df = {MAX_DF}: more common terms removed",
            color=INK2, fontsize=9, va="top")
    ax.set_xlabel("Term rank (by document frequency)")
    ax.set_ylabel("Training abstracts containing the term")
    ax.set_title("Vocabulary pruning by document frequency")
    fig.tight_layout()
    fig.savefig(args.fig_dir / "tfidf_doc_frequency.png", dpi=150)
    plt.close(fig)

    # 3b. Two-dimensional projection, one panel per level-1 class.
    # TruncatedSVD is the PCA variant that works on sparse matrices
    # (it does not centre the data, which would make the matrix dense).
    svd = TruncatedSVD(n_components=2, random_state=SEED)
    Z = svd.fit_transform(X["train"])
    lab = parts["train"]["label_l1_name"].values
    classes = pd.Series(lab).value_counts().index.tolist()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Z), size=min(6000, len(Z)), replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), classes):
        m = lab[idx] == c
        ax.scatter(Z[idx][~m, 0], Z[idx][~m, 1], s=3, color=GREY, alpha=0.4,
                   linewidths=0)
        ax.scatter(Z[idx][m, 0], Z[idx][m, 1], s=4, color=BLUE, alpha=0.7,
                   linewidths=0)
        ax.set_title(c, fontsize=10)
    fig.suptitle("TF-IDF of the training abstracts projected on 2 dimensions "
                 "(truncated SVD); each panel highlights one level-1 class",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(args.fig_dir / "tfidf_svd2d.png", dpi=150)
    plt.close(fig)
    nums["svd2_explained_variance_pct"] = float(
        100 * svd.explained_variance_ratio_.sum())

    with open(args.fig_dir / "tfidf_numbers.json", "w") as f:
        json.dump(nums, f, indent=2)
    print(json.dumps(nums, indent=2))


if __name__ == "__main__":
    main()
