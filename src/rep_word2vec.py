"""
Phase 2 - Word2Vec representation (assignment Section 4.2 and Appendix A.3).

Each abstract is represented as the average of the vectors of its words. The
input words are the lemmas written by preprocess.py, the same ones used by
TF-IDF, so the two sparse/dense representations start from the same tokens.

Two sources of word vectors are compared, as the assignment asks:
  * trained here: gensim Word2Vec (skip-gram) fitted on the TRAINING abstracts
    only, for a small grid of dimensions and window sizes;
  * pretrained: GloVe (glove-wiki-gigaword-300, through gensim.downloader).
and two ways of averaging the word vectors of a document:
  * mean: plain average;
  * tfidf: average weighted by the TF-IDF of each word, with the IDF fitted on
    the training abstracts.

Out-of-vocabulary words are skipped. A document with no word in the
vocabulary gets the zero vector; how often that happens is reported.

The configuration (source, dimension, window, averaging) and the C of the
logistic regression are chosen together on the VALIDATION split, with
macro-F1. The test split is not used here.

Outputs:
    <features>/w2v_{train,val,test}.npy        document vectors of the chosen configuration
    <features>/w2v_{train,val,test}_ids.csv    projectID of each row
    <features>/w2v.kv                          word vectors of the chosen configuration (only if trained here)
    <results>/w2v_selection_val.csv            validation macro-F1 of every configuration and C
    <results>/w2v_numbers.json                 vocabulary, OOV and neighbour figures for the README
    <fig-dir>/w2v_selection.png                validation macro-F1 by configuration

Usage (from the root of the repository):
    python src/preprocess.py --data-dir data      # if data/processed/lemmas.csv does not exist
    python src/rep_word2vec.py --data-dir data
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluation_2 import load_label_maps, evaluate

SEED = 42
SPLITS = ["train", "val", "test"]

# Word2Vec trained on our corpus (skip-gram, as in the course slides).
TRAINED_GRID = [dict(vector_size=d, window=w) for d in (100, 300) for w in (5, 10)]
MIN_COUNT = 5      # words seen fewer than 5 times in train get no vector
EPOCHS = 10        # the corpus is small (about 3.4 M training tokens), so more passes than gensim's default 5
PRETRAINED = "glove-wiki-gigaword-300"
AVERAGING = ["mean", "tfidf"]
C_GRID = [0.001, 0.01, 0.1, 1.0]

# Words used to inspect the trained vectors (nearest neighbours in the README).
PROBE_WORDS = ["vaccine", "photovoltaic", "quantum", "migration", "algorithm", "soil"]


def load(data_dir, splits_dir):
    lem = pd.read_csv(data_dir / "processed" / "lemmas.csv", keep_default_na=False)
    lab = pd.read_csv(data_dir / "processed" / "projects_labeled.csv", usecols=["projectID", "label_l2"])
    spl = pd.read_csv(splits_dir / "splits.csv")
    df = lab.merge(spl, on="projectID").merge(lem, on="projectID", how="left")
    df["lemmas"] = df["lemmas"].fillna("")
    df["tokens"] = df["lemmas"].str.split()
    return {s: df[df["split"] == s].reset_index(drop=True) for s in SPLITS}


def doc_vectors(token_lists, kv, idf=None):
    """Average (or TF-IDF-weighted average) of the vectors of the in-vocabulary words.
    Returns the matrix and the number of documents with no usable word."""
    dim = kv.vector_size
    Z = np.zeros((len(token_lists), dim), dtype=np.float32)
    empty = 0
    for i, toks in enumerate(token_lists):
        toks = [t for t in toks if t in kv.key_to_index]
        if idf is not None:
            toks = [t for t in toks if t in idf]
        if not toks:
            empty += 1
            continue
        V = kv[toks]
        if idf is None:
            Z[i] = V.mean(axis=0)
        else:
            w = np.array([idf[t] for t in toks], dtype=np.float32)   # counts x IDF = TF-IDF weight of each occurrence
            Z[i] = (w[:, None] * V).sum(axis=0) / w.sum()
    return Z, empty


def oov_stats(token_lists, kv):
    toks = [t for d in token_lists for t in d]
    types = set(toks)
    oov_tok = sum(t not in kv.key_to_index for t in toks) / max(len(toks), 1)
    oov_typ = sum(t not in kv.key_to_index for t in types) / max(len(types), 1)
    return {"tokens": len(toks), "types": len(types), "oov_token_rate": oov_tok, "oov_type_rate": oov_typ}


def select_C(Z, y, maps):
    """StandardScaler (fitted on train) + logistic regression for every C; validation macro-F1."""
    sc = StandardScaler().fit(Z["train"])
    Xtr, Xva = sc.transform(Z["train"]), sc.transform(Z["val"])
    rows = []
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(Xtr, y["train"])
        r = evaluate(y["val"], clf.predict(Xva), maps)
        rows.append({"C": C, "f1_val": r["macro_f1"], "acc_val": r["accuracy"]})
    return rows


def plot_selection(sel, order, path):
    """Best validation macro-F1 (over C) of every configuration and averaging, as dots."""
    g = sel.groupby(["config", "averaging"])["f1_val"].max().unstack().loc[order]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ys = np.arange(len(g))[::-1]
    for avg, col, mk in [("mean", "#4c72b0", "o"), ("tfidf", "#dd8452", "s")]:
        ax.scatter(g[avg], ys, color=col, marker=mk, s=60, label=f"{avg} average", zorder=3)
    for y0, (a, b) in zip(ys, g[["mean", "tfidf"]].values):
        ax.plot([a, b], [y0, y0], color="#bbbbbb", lw=1.5, zorder=2)
    labels = [c.replace("trained_d", "trained, d = ").replace("_w", ", window ").replace("glove_300", "pretrained GloVe, d = 300")
              for c in g.index]
    ax.set_yticks(ys, labels)
    ax.set_xlabel("validation macro-F1 (best C of the logistic regression)")
    ax.grid(axis="x", alpha=0.3); ax.legend(frameon=False, loc="center")
    ax.margins(x=0.08, y=0.12)
    ax.set_title("Word2Vec: choice of word vectors and averaging")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--features-dir", default="features", type=Path)
    ap.add_argument("--results-dir", default="results/word2vec", type=Path)
    ap.add_argument("--fig-dir", default="figures", type=Path)
    ap.add_argument("--workers", default=2, type=int)
    ap.add_argument("--no-pretrained", action="store_true", help="skip the GloVe comparison (no download)")
    args = ap.parse_args(argv)
    for d in (args.features_dir, args.results_dir, args.fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    maps = load_label_maps("l2", splits_dir=args.splits_dir)
    parts = load(args.data_dir, args.splits_dir)
    docs = {s: parts[s]["tokens"].tolist() for s in SPLITS}
    y = {s: parts[s]["label_l2"].values for s in SPLITS}
    print({s: len(docs[s]) for s in SPLITS}, flush=True)

    # IDF for the weighted average, fitted on train only (token pattern = our lemmas as they are)
    tf = TfidfVectorizer(analyzer=lambda d: d, lowercase=False, smooth_idf=True).fit(docs["train"])
    idf = dict(zip(tf.get_feature_names_out(), tf.idf_.astype(np.float32)))

    # ---- candidate word vectors
    candidates = []
    for cfg in TRAINED_GRID:
        t0 = time.time()
        m = Word2Vec(docs["train"], sg=1, min_count=MIN_COUNT, epochs=EPOCHS, workers=args.workers,
                     seed=SEED, **cfg)
        name = f"trained_d{cfg['vector_size']}_w{cfg['window']}"
        print(f"{name}: vocabulary {len(m.wv.key_to_index)}, {time.time() - t0:.0f} s", flush=True)
        candidates.append((name, "trained", cfg["vector_size"], cfg["window"], m.wv))
    if not args.no_pretrained:
        import gensim.downloader as api
        kv = api.load(PRETRAINED)
        candidates.append(("glove_300", "pretrained GloVe", 300, None, kv))

    # ---- selection on validation
    rows, cache = [], {}
    for name, source, dim, win, kv in candidates:
        for avg in AVERAGING:
            Z, empty = {}, {}
            for s in ("train", "val"):
                Z[s], empty[s] = doc_vectors(docs[s], kv, idf if avg == "tfidf" else None)
            for r in select_C(Z, y, maps):
                rows.append({"config": name, "source": source, "dim": dim, "window": win, "averaging": avg,
                             **r, "empty_train": empty["train"], "empty_val": empty["val"]})
                print(rows[-1], flush=True)
    sel = pd.DataFrame(rows)
    sel.to_csv(args.results_dir / "w2v_selection_val.csv", index=False)
    best = sel.loc[sel["f1_val"].idxmax()]
    print("Chosen:", best.to_dict(), flush=True)

    # ---- final document vectors of the chosen configuration
    kv = next(c[4] for c in candidates if c[0] == best["config"])
    use_idf = idf if best["averaging"] == "tfidf" else None
    numbers = {"chosen": {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                          for k, v in best.items()},
               "train_tokens": int(sum(len(d) for d in docs["train"])),
               "min_count": MIN_COUNT, "epochs": EPOCHS, "empty_docs": {}, "oov": {}}
    for s in SPLITS:
        Zs, numbers["empty_docs"][s] = doc_vectors(docs[s], kv, use_idf)
        np.save(args.features_dir / f"w2v_{s}.npy", Zs)
        parts[s][["projectID"]].to_csv(args.features_dir / f"w2v_{s}_ids.csv", index=False)
    if best["source"] == "trained":       # pretrained vectors are not copied: gensim.downloader keeps them
        kv.save(str(args.features_dir / "w2v.kv"))

    # OOV of every source (by split), to document how each one covers our vocabulary
    for name, source, dim, win, kvc in candidates:
        numbers["oov"][name] = {s: oov_stats(docs[s], kvc) for s in SPLITS}
        numbers["oov"][name]["vocabulary"] = len(kvc.key_to_index)
    # Nearest neighbours of a few domain words in the trained model with the same dimension
    trained = [c for c in candidates if c[1] == "trained"]
    ref = max(trained, key=lambda c: sel[sel["config"] == c[0]]["f1_val"].max())
    numbers["neighbours_model"] = ref[0]
    numbers["neighbours"] = {w: [t for t, _ in ref[4].most_similar(w, topn=6)]
                             for w in PROBE_WORDS if w in ref[4].key_to_index}
    json.dump(numbers, open(args.results_dir / "w2v_numbers.json", "w"), indent=2)

    plot_selection(sel, [c[0] for c in candidates], args.fig_dir / "w2v_selection.png")
    print("Done", flush=True)


if __name__ == "__main__":
    main()
