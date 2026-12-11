"""
Extension - Comparison of contextual embeddings (assignment Section 5:
"several Transformer models, including domain-specific ones (SciBERT and
similar), and the effect of that choice on the final performance").

Four encoders with THE SAME ARCHITECTURE (12 layers, 768 dimensions, ~110 M
parameters), so any difference comes only from how they were pretrained:

    bert      bert-base-uncased                 general text (books + Wikipedia, ~16 GB)
    roberta   roberta-base                      general text, ~10x more (~160 GB), no NSP
    scibert   allenai/scibert_scivocab_uncased  1.14 M scientific papers, its own vocabulary
    specter2  allenai/specter2_base             scientific papers, trained so that papers
                                                that cite each other get close vectors

Every encoder goes through exactly the protocol of the basic project
(Section 5 of the notebook), reusing its code:
    * frozen encoder, raw text truncated to 512 tokens (rep_contextual_bert.embed);
    * pooling chosen on VALIDATION with a logistic regression and C = 1
      (as pooling_bert.py), among mean, max, mean+max and the first token
      ([CLS]; SPECTER2 was trained to use it as the document vector);
    * logistic regression with the C grid of linearregression_bert.py and the
      neural network of mlp_pipeline.py, both chosen on validation;
    * the test split predicted once; same evaluation (evaluation_2.py) and the
      same paired tests (compare.py).

Reused results: frozen BERT with mean pooling is the basic project
(results/bert/); the RoBERTa level-2 results of the team (README 9.1) are
reused if mean pooling is chosen again (they are copied to results/extension/roberta/).

Analyses:
    * tokenization: how many pieces each tokenizer cuts the words into (a domain
      vocabulary should cut scientific terms less);
    * test results of every encoder x classifier x level, with paired tests;
    * where the choice matters: F1 by level-1 family;
    * effect on the final performance: distance to the fine-tuned BERT.

Outputs: features/<enc>_*.npy, results/extension/**, figures/ext_*.png

Usage:
    python src/extension_encoders.py --extract scibert      # needs a GPU
    python src/extension_encoders.py --models scibert
    python src/extension_encoders.py --analysis
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import compare
from evaluation_2 import evaluate, load_label_maps, save_predictions
from linearregression_bert import C_GRID
from mlp_pipeline import run_mlp

SEED = 42
SPLITS = ["train", "val", "test"]
LEVELS = ["l2", "l1"]
POOLS = ["mean", "max", "mean_max", "cls"]
C_POOL = 1.0
OUT = Path("results/extension")
FEAT = Path("features")

ENCODERS = {
    "bert": ("bert-base-uncased", "BERT", "general text, ~16 GB"),
    "roberta": ("roberta-base", "RoBERTa", "general text, ~160 GB"),
    "scibert": ("allenai/scibert_scivocab_uncased", "SciBERT", "scientific papers, own vocabulary"),
    "specter2": ("allenai/specter2_base", "SPECTER2", "scientific papers + citations"),
}
CLASSIFIERS = {"logreg": "LogReg", "mlp": "MLP"}
ENC_COLORS = {"bert": "#eb6834", "roberta": "#d9a21b", "scibert": "#2a78d6", "specter2": "#1baf7a"}


# ---------------------------------------------------------------------------
# 1. Feature extraction (GPU)
# ---------------------------------------------------------------------------
def feature_files(key):
    return [FEAT / f"{key}_{p}_{s}.npy" for p in ["mean", "max", "cls"] for s in SPLITS] + \
           [FEAT / f"{key}_{s}_ids.csv" for s in SPLITS]


def extract(key, data_dir="data", splits_dir="splits", test_n=None):
    """Embeddings of every split with the mean, max and first-token poolings.
    Only the files that are missing are written: the frozen BERT mean/max
    embeddings of the basic project are never overwritten."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    from rep_contextual_bert import embed, load_table

    name = ENCODERS[key][0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(dev).eval()
    if dev == "cuda":
        model.half()
    FEAT.mkdir(parents=True, exist_ok=True)
    df = load_table(data_dir, splits_dir)
    print("Model:", name, "| device:", dev, "| projects:", len(df), flush=True)
    for s in SPLITS:
        sub = df[df["split"] == s]
        if test_n:
            sub = sub.head(test_n)
        out = dict(zip(["mean", "max", "cls"], embed(sub["summary"].tolist(), tok, model, dev, with_cls=True)))
        for p, X in out.items():
            assert not np.isnan(X).any(), f"NaN in {key} {p} {s}"
            f = FEAT / f"{key}_{p}_{s}.npy"
            if not f.exists():
                np.save(f, X)
        ids = FEAT / f"{key}_{s}_ids.csv"
        if not ids.exists():
            sub[["projectID"]].to_csv(ids, index=False)
        print(s, out["mean"].shape, flush=True)


def load_X(key, pool, s):
    if pool == "mean_max":
        return np.hstack([np.load(FEAT / f"{key}_mean_{s}.npy"), np.load(FEAT / f"{key}_max_{s}.npy")])
    return np.load(FEAT / f"{key}_{pool}_{s}.npy")


def load_xy(key, pool, level, splits=SPLITS, data_dir="data"):
    """Standardised features (scaler fitted on train) and labels."""
    lab = pd.read_csv(Path(data_dir) / "processed" / "projects_labeled.csv"
                      ).set_index("projectID")[f"label_{level}"]
    ids = {s: pd.read_csv(FEAT / f"{key}_{s}_ids.csv").iloc[:, 0].values for s in splits}
    X = {s: load_X(key, pool, s) for s in splits}
    y = {s: lab.loc[ids[s]].values for s in splits}
    sc = StandardScaler().fit(X["train"])
    return {s: sc.transform(X[s]) for s in splits}, y, ids


# ---------------------------------------------------------------------------
# 2. Pooling, chosen on validation (as pooling_bert.py)
# ---------------------------------------------------------------------------
def choose_pooling(key, splits_dir="splits"):
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"pooling_{key}.json"
    if f.exists():
        return json.load(open(f))["pool"]
    maps = load_label_maps("l2", splits_dir=splits_dir)
    rows = []
    for pool in POOLS:
        X, y, _ = load_xy(key, pool, "l2", ["train", "val"])
        clf = LogisticRegression(C=C_POOL, max_iter=2000, random_state=0).fit(X["train"], y["train"])
        rv = evaluate(y["val"], clf.predict(X["val"]), maps)
        rows.append({"encoder": key, "pool": pool, "dim": X["train"].shape[1], "C": C_POOL,
                     "f1_val": rv["macro_f1"], "acc_val": rv["accuracy"]})
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows).sort_values("f1_val", ascending=False)
    res.to_csv(out / f"pooling_{key}_val.csv", index=False)
    best = res.iloc[0]["pool"]
    json.dump({"pool": best, "C_fixed": C_POOL}, open(f, "w"), indent=2)
    print(f"{key}: pooling chosen on validation = {best}")
    return best


# ---------------------------------------------------------------------------
# 3. Classifiers (same protocol as linearregression_bert.py / run_bert_mlp.py)
# ---------------------------------------------------------------------------
def result_files(key, pool, level, clf):
    """(test json, test predictions) of one encoder x pooling x level x classifier.
    Frozen BERT with mean pooling IS the basic project: its files are reused."""
    if key == "bert" and pool == "mean":
        if clf == "logreg":
            return Path(f"results/bert/logreg_bert_{level}_test.json"), Path(f"results/bert/bert_logreg_{level}_test.csv")
        return Path(f"results/bert/mlp_bert_mean_{level}_test.json"), Path(f"results/bert/bert_mean_{level}_mlp_test.csv")
    d = OUT / key
    if clf == "logreg":
        return d / f"logreg_{key}_{pool}_{level}_test.json", d / f"{key}_{pool}_logreg_{level}_test.csv"
    return d / f"mlp_{key}_{pool}_{level}_test.json", d / f"{key}_{pool}_{level}_mlp_test.csv"


def run_logreg(key, pool, level, splits_dir="splits"):
    out = OUT / key
    tag = f"logreg_{key}_{pool}_{level}"
    maps = load_label_maps(level, splits_dir=splits_dir)
    X, y, ids = load_xy(key, pool, level)
    rows = []
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(X["train"], y["train"])
        rv = evaluate(y["val"], clf.predict(X["val"]), maps)
        rt = evaluate(y["train"], clf.predict(X["train"]), maps)
        rows.append({"pool": pool, "C": C, "f1_val": rv["macro_f1"], "acc_val": rv["accuracy"], "f1_train": rt["macro_f1"]})
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / f"{tag}_val.csv", index=False)
    best = res.loc[res["f1_val"].idxmax()]
    clf = LogisticRegression(C=float(best["C"]), max_iter=2000, random_state=SEED).fit(X["train"], y["train"])
    pt = clf.predict(X["test"])
    r = evaluate(y["test"], pt, maps, ci=True)
    r["per_class"].to_csv(out / f"{tag}_test_por_clase.csv", index=False)
    r["confusion"].to_csv(out / f"{tag}_test_confusion.csv")
    jf, pf = result_files(key, pool, level, "logreg")
    save_predictions(ids["test"], y["test"], pt, pf)
    json.dump({"encoder": key, "level": level, "pool": pool, "C": float(best["C"]), "f1_val": float(best["f1_val"]),
               "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "ic95": list(r["ci"]["macro_f1"]),
               "ic95_acc": list(r["ci"]["accuracy"])}, open(jf, "w"), indent=2)
    print(f"TEST {tag}: acc {r['accuracy']:.4f} | macro-F1 {r['macro_f1']:.4f}")


def run_mlp_encoder(key, pool, level, splits_dir="splits"):
    maps = load_label_maps(level, splits_dir=splits_dir)
    X, y, ids = load_xy(key, pool, level)
    X = {s: v.astype("float32") for s, v in X.items()}
    run_mlp(X["train"], y["train"], X["val"], y["val"], X["test"], y["test"], maps,
            name=f"{key}_{pool}_{level}", ids_test=ids["test"], results_dir=str(OUT / key))


def missing_results(key):
    """True if any test result of this encoder is missing (pooling not chosen yet counts as missing)."""
    f = OUT / key / f"pooling_{key}.json"
    if not f.exists():
        return True
    pool = json.load(open(f))["pool"]
    return any(not result_files(key, pool, l, c)[0].exists() for l in LEVELS for c in CLASSIFIERS)


def run_models(key, recompute=False):
    pool = choose_pooling(key)
    for level in LEVELS:
        for clf in CLASSIFIERS:
            if recompute or not result_files(key, pool, level, clf)[0].exists():
                (run_logreg if clf == "logreg" else run_mlp_encoder)(key, pool, level)


def import_team_roberta(team_dir):
    """Copies the RoBERTa level-2 results of the team (mean pooling, README 9.1)
    to the names used here. They are used only if mean is chosen again."""
    src, d = Path(team_dir), OUT / "roberta"
    d.mkdir(parents=True, exist_ok=True)
    import shutil
    for a, b in [("roberta_logreg_l2_test.csv", "roberta_mean_logreg_l2_test.csv"),
                 ("logreg_roberta_val.csv", "logreg_roberta_mean_l2_val.csv"),
                 ("logreg_roberta_test_por_clase.csv", "logreg_roberta_mean_l2_test_por_clase.csv"),
                 ("logreg_roberta_test_confusion.csv", "logreg_roberta_mean_l2_test_confusion.csv")] + \
                [(f, f) for f in ["roberta_mean_l2_mlp_test.csv", "mlp_roberta_mean_l2_test.json",
                                  "mlp_roberta_mean_l2_val.csv", "mlp_roberta_mean_l2_curves.csv",
                                  "mlp_roberta_mean_l2_test_por_clase.csv", "mlp_roberta_mean_l2_test_confusion.csv"]]:
        shutil.copy(src / a, d / b)
    t = json.load(open(src / "logreg_roberta_test.json"))
    v = pd.read_csv(src / "logreg_roberta_val.csv")
    json.dump({"encoder": "roberta", "level": "l2", "pool": t["pool"], "C": t["C"],
               "f1_val": float(v.loc[v["C"] == t["C"], "f1_val"].iloc[0]),
               "accuracy": t["acc_test"], "macro_f1": t["f1_macro_test"], "ic95": t["ic95"],
               "ic95_acc": t.get("ic95_acc")}, open(d / "logreg_roberta_mean_l2_test.json", "w"), indent=2)


# ---------------------------------------------------------------------------
# 4. Analyses (CPU)
# ---------------------------------------------------------------------------
WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


def tokenization_stats(data_dir="data", splits_dir="splits", n_sample=5000, keys=None):
    """For each tokenizer: tokens per abstract, abstracts over 512 tokens, and how
    many words are cut into several pieces (on a sample of training abstracts)."""
    from transformers import AutoTokenizer
    lab = pd.read_csv(Path(data_dir) / "processed" / "projects_labeled.csv", usecols=["projectID", "summary"])
    spl = pd.read_csv(Path(splits_dir) / "splits.csv")
    texts = lab["summary"].tolist()
    train = lab.merge(spl, on="projectID").query("split == 'train'")["summary"]
    sample = train.sample(min(n_sample, len(train)), random_state=SEED).tolist()
    words = [WORD.findall(t) for t in sample]
    freq = pd.Series([w.lower() for ws in words for w in ws]).value_counts()
    common = [w for w in freq.index if len(w) >= 9 and freq[w] >= 40][:400]   # frequent long words
    rows, pieces = [], {}
    for key in keys or ENCODERS:
        name = ENCODERS[key][0]
        tok = AutoTokenizer.from_pretrained(name, add_prefix_space=True) if key == "roberta" else AutoTokenizer.from_pretrained(name)
        lens = np.array([len(x) for i in range(0, len(texts), 1000)
                         for x in tok(texts[i:i + 1000], add_special_tokens=True, truncation=False)["input_ids"]])
        enc = tok(words, is_split_into_words=True, add_special_tokens=False)
        n_words = n_split = n_pieces = 0
        for i in range(len(words)):
            c = pd.Series([w for w in enc.word_ids(i) if w is not None]).value_counts()
            n_words += len(c); n_split += int((c > 1).sum()); n_pieces += int(c.sum())
        pieces[ENCODERS[key][1]] = [len(tok(w if key != "roberta" else [w], is_split_into_words=key == "roberta",
                                            add_special_tokens=False)["input_ids"]) for w in common]
        rows.append({"encoder": ENCODERS[key][1], "model": name, "vocabulary": tok.vocab_size,
                     "tokens per abstract (median)": float(np.median(lens)),
                     "abstracts > 512 tokens": int((lens > 512).sum()),
                     "% words cut into pieces": 100 * n_split / n_words,
                     "pieces per word": n_pieces / n_words})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows).set_index("encoder").round(3)
    ex = pd.DataFrame(pieces, index=common)
    ex.index.name = "word"
    # examples: frequent long words where the tokenizers disagree most
    ex = ex[ex.max(axis=1) > ex.min(axis=1)]
    ex = ex.assign(spread=ex.max(axis=1) - ex.min(axis=1)).sort_values("spread", ascending=False).drop(columns="spread")
    return t, ex.head(20)


def enc_configs(clf):
    return {k: ("frozen encoder", CLASSIFIERS[clf], ENCODERS[k][1], None) for k in ENCODERS}


def load_preds(clf, level, keys=None):
    out = {}
    for k in keys or ENCODERS:
        f = OUT / k / f"pooling_{k}.json"
        if not f.exists():
            continue
        pf = result_files(k, json.load(open(f))["pool"], level, clf)[1]
        if pf.exists():
            out[k] = pd.read_csv(pf).sort_values("projectID").reset_index(drop=True)
    ref = next(iter(out.values()), None)
    for k, df in out.items():
        assert len(df) == len(ref) and (df["projectID"].values == ref["projectID"].values).all(), \
            f"{k}: its test predictions are not for the same projects as the others"
    return out


def summary_table():
    rows = []
    for k in ENCODERS:
        f = OUT / k / f"pooling_{k}.json"
        if not f.exists():
            continue
        pool = json.load(open(f))["pool"]
        for level in LEVELS:
            for c in CLASSIFIERS:
                jf = result_files(k, pool, level, c)[0]
                if not jf.exists():
                    continue
                d = json.load(open(jf))
                rows.append({"encoder": ENCODERS[k][1], "key": k, "pretraining": ENCODERS[k][2], "pooling": pool,
                             "classifier": CLASSIFIERS[c], "level": level,
                             "macro-F1 val": 100 * d["f1_val"], "accuracy": 100 * d["accuracy"],
                             "macro-F1": 100 * d["macro_f1"], "mF1 IC95 low": 100 * d["ic95"][0],
                             "mF1 IC95 high": 100 * d["ic95"][1]})
    return pd.DataFrame(rows).round(2)


def best_per_encoder(summary, level):
    """The classifier of each encoder chosen on VALIDATION (not on test)."""
    s = summary[summary["level"] == level]
    return s.loc[s.groupby("key")["macro-F1 val"].idxmax()].set_index("key")


def family_f1(summary, parent, names_l1, level="l2"):
    """Mean F1 of the level-2 classes of each level-1 family, for the best
    classifier of each encoder (chosen on validation)."""
    best = best_per_encoder(summary, level)
    maps = load_label_maps(level)
    out = {}
    for k, r in best.iterrows():
        clf = "logreg" if r["classifier"] == "LogReg" else "mlp"
        df = pd.read_csv(result_files(k, r["pooling"], level, clf)[1])
        pc = evaluate(df["y_true"].values, df["y_pred"].values, maps)["per_class"]
        pc["family"] = pc["code"].map(parent).map(names_l1)
        out[f"{ENCODERS[k][1]} ({r['classifier']})"] = 100 * pc.groupby("family")["f1"].mean()
    t = pd.DataFrame(out)
    t.insert(0, "classes", pc.groupby("family").size())
    return t.round(1)


def final_effect(summary):
    """Best frozen configuration of each encoder (chosen on validation) against
    TF-IDF and the fine-tuned BERT, at both levels."""
    rows = []
    for level in LEVELS:
        comp = pd.read_csv(f"results/comparison/comparison_{level}.csv", index_col=0)
        ft, tf = comp.loc["BERT fine-tuning", "macro-F1"], comp.loc["TF-IDF + LogReg", "macro-F1"]
        for k, r in best_per_encoder(summary, level).iterrows():
            rows.append({"level": level, "encoder": r["encoder"], "best frozen config": f"{r['pooling']} + {r['classifier']}",
                         "macro-F1": r["macro-F1"], "Δ vs TF-IDF + LogReg": r["macro-F1"] - tf,
                         "Δ vs BERT fine-tuning": r["macro-F1"] - ft})
    return pd.DataFrame(rows).round(2)


def plot_results(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, level in zip(axes, LEVELS):
        s = summary[summary["level"] == level]
        x = np.arange(len(CLASSIFIERS))
        keys = [k for k in ENCODERS if k in set(s["key"])]
        w = 0.8 / max(len(keys), 1)
        for i, k in enumerate(keys):
            r = s[s["key"] == k].set_index("classifier").reindex(list(CLASSIFIERS.values()))
            ax.bar(x + i * w, r["macro-F1"], w, color=ENC_COLORS[k], label=f"{ENCODERS[k][1]} ({r['pooling'].iloc[0]})")
            ax.errorbar(x + i * w, r["macro-F1"], yerr=[r["macro-F1"] - r["mF1 IC95 low"], r["mF1 IC95 high"] - r["macro-F1"]],
                        fmt="none", ecolor="#0b0b0b", capsize=3, lw=1)
            for xi, v in zip(x + i * w, r["macro-F1"]):
                ax.text(xi, v + 2.2, f"{v:.1f}", ha="center", fontsize=7)
        comp = pd.read_csv(f"results/comparison/comparison_{level}.csv", index_col=0)
        for name, ls in [("BERT fine-tuning", "--"), ("TF-IDF + LogReg", ":")]:
            ax.axhline(comp.loc[name, "macro-F1"], color="#52514e", ls=ls, lw=1)
            ax.text(x[-1] + 0.8, comp.loc[name, "macro-F1"], f" {name}", va="center", fontsize=8, color="#52514e")
        ax.set_xticks(x + w * (len(keys) - 1) / 2)
        ax.set_xticklabels(list(CLASSIFIERS.values()))
        ax.set_ylabel("macro-F1 (test)")
        ax.set_ylim(0, max(80 if level == "l1" else 55, s["mF1 IC95 high"].max() + 8))
        ax.set_title(f"Frozen encoders, {compare.LEVEL_NAME[level]}", loc="left", fontweight="bold", fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pooling(path):
    rows = [pd.read_csv(OUT / k / f"pooling_{k}_val.csv") for k in ENCODERS if (OUT / k / f"pooling_{k}_val.csv").exists()]
    t = pd.concat(rows).pivot(index="encoder", columns="pool", values="f1_val").reindex(columns=POOLS) * 100
    t = t.reindex([k for k in ENCODERS if k in t.index])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(POOLS))
    w = 0.8 / len(t)
    for i, (k, r) in enumerate(t.iterrows()):
        ax.bar(x + i * w, r.values, w, color=ENC_COLORS[k], label=ENCODERS[k][1])
    ax.set_xticks(x + w * (len(t) - 1) / 2)
    ax.set_xticklabels(["mean", "max", "mean + max", "first token ([CLS])"])
    ax.set_ylabel("macro-F1 validation (LogReg, C = 1)")
    ax.set_title("Pooling chosen on validation, level 2", loc="left", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return t.round(2)


def plot_family(fam, path):
    data = fam.drop(columns="classes")
    ref = data.iloc[:, [i for i, c in enumerate(data.columns) if c.startswith("BERT")][0]]
    delta = data.sub(ref, axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1]})
    for ax, M, title, cmap, lim in [(axes[0], data, "Mean F1 of the classes of each family (%)", "Blues", (0, 70)),
                                    (axes[1], delta, "Difference with frozen BERT (points)", "RdBu", None)]:
        if lim is None:
            m = np.nanmax(np.abs(M.values)); lim = (-m, m)
        im = ax.imshow(M.values, cmap=cmap, vmin=lim[0], vmax=lim[1], aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M.iat[i, j]:+.1f}" if cmap == "RdBu" else f"{M.iat[i, j]:.0f}",
                        ha="center", va="center", fontsize=8)
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=20, ha="right", fontsize=8)
        ax.set_yticks(range(M.shape[0])); ax.set_yticklabels([f"{f} ({n})" for f, n in zip(M.index, fam["classes"])], fontsize=8)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analysis(fig_dir="figures", tokenization=True):
    OUT.mkdir(parents=True, exist_ok=True)
    figs = Path(fig_dir)
    if tokenization or not (OUT / "tokenization.csv").exists():
        tok, ex = tokenization_stats()
        tok.to_csv(OUT / "tokenization.csv"); ex.to_csv(OUT / "tokenization_examples.csv")
    summary = summary_table()
    summary.to_csv(OUT / "summary.csv", index=False)
    plot_results(summary, figs / "ext_encoders_test.png")
    plot_pooling(figs / "ext_pooling.png")
    # paired tests between encoders, for each classifier and level
    for level in LEVELS:
        maps = load_label_maps(level)
        for clf in CLASSIFIERS:
            preds = load_preds(clf, level)
            if len(preds) >= 2:
                compare.pairwise_table(preds, maps, configs=enc_configs(clf)).to_csv(
                    OUT / f"pairwise_{clf}_{level}.csv", index=False)
    parent = compare.parent_map("data")
    names_l1 = dict(zip(*[load_label_maps("l1")[k] for k in ("codes", "names")]))
    fam = family_f1(summary, parent, names_l1)
    fam.to_csv(OUT / "family_f1_l2.csv")
    plot_family(fam, figs / "ext_family_f1.png")
    final_effect(summary).to_csv(OUT / "final_effect.csv", index=False)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", nargs="*", default=[], choices=list(ENCODERS))
    ap.add_argument("--models", nargs="*", default=[], choices=list(ENCODERS))
    ap.add_argument("--analysis", action="store_true")
    ap.add_argument("--test-n", type=int, default=None)
    args = ap.parse_args(argv)
    for k in args.extract:
        extract(k, test_n=args.test_n)
    for k in args.models:
        run_models(k)
    if args.analysis:
        analysis()


if __name__ == "__main__":
    main()
