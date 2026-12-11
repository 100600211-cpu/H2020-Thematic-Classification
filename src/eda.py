"""
Phase 1 - Exploratory analysis (Section 4.1 of the assignment).

Reads the raw files (for the general description) and the outputs of
data_prep.py (for everything about the target), and writes:
    figures/*.png         the figures used in the README
    figures/eda_numbers.json  every number quoted in the README

Text statistics (frequent / distinctive terms) are computed on the TRAINING
split only, so that nothing about the test set is looked at before modeling.

Usage:
    python src/eda.py --data-dir data
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

from data_prep import build_hierarchy, load_raw, parse_codes, SEED

# --- style ------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
# One fixed colour per level-1 root (identity), in a fixed order.
ROOT_ORDER = [23, 25, 21, 29, 27, 31]
ROOT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(out_dir / name, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--fig-dir", default="figures", type=Path)
    args = ap.parse_args(argv)
    out = args.fig_dir
    out.mkdir(parents=True, exist_ok=True)
    nums = {}

    projects, scivoc = load_raw(args.data_dir)
    code2path, names = build_hierarchy(scivoc)
    df = pd.read_csv(args.data_dir / "processed" / "projects_labeled.csv",
                     parse_dates=["startDate", "endDate"])
    splits = pd.read_csv(args.splits_dir / "splits.csv")
    df = df.merge(splits, on="projectID")
    root_color = dict(zip(ROOT_ORDER, ROOT_COLORS))

    # ------------------------------------------------------------------
    # 1. General description of the raw file
    # ------------------------------------------------------------------
    desc = pd.DataFrame({
        "dtype": projects.dtypes.astype(str),
        "missing": projects.isna().sum(),
        "missing_pct": (100 * projects.isna().mean()).round(1),
    })
    desc.to_csv(out / "table_variables.csv")
    nums["raw_rows"], nums["raw_cols"] = map(int, projects.shape)
    nums["missing"] = {k: int(v) for k, v in projects.isna().sum().items() if v}
    nums["dup_summaries"] = int(projects["summary"].duplicated().sum())
    nums["short_summaries_lt10w"] = int(
        (projects["summary"].str.split().str.len() < 10).sum())
    nums["scivoc_rows"] = int(len(scivoc))
    nums["scivoc_no_code"] = int(scivoc["code"].isna().sum())
    depth = scivoc["full_code"].str.strip("/").str.split("/").str.len()
    nums["scivoc_per_level"] = {int(k): int(v)
                                for k, v in depth.value_counts().sort_index().items()}

    # ------------------------------------------------------------------
    # 2. Target distribution
    # ------------------------------------------------------------------
    nums["kept"] = int(len(df))
    nums["n_classes_l2"] = int(df["label_l2"].nunique())
    nums["n_classes_l1"] = int(df["label_l1"].nunique())
    nums["split_sizes"] = {k: int(v) for k, v in df["split"].value_counts().items()}

    l2 = (df.groupby(["label_l2", "label_l2_name", "label_l1"])
            .size().rename("n").reset_index()
            .sort_values("n", ascending=True))
    l2["pct"] = 100 * l2["n"] / l2["n"].sum()
    l2.sort_values("n", ascending=False).to_csv(out / "table_classes_l2.csv",
                                                index=False)
    nums["l2_max"] = l2.iloc[-1][["label_l2_name", "n", "pct"]].to_dict()
    nums["l2_min"] = l2.iloc[0][["label_l2_name", "n", "pct"]].to_dict()
    nums["l2_imbalance_ratio"] = float(l2["n"].max() / l2["n"].min())
    nums["l2_classes_lt100"] = int((l2["n"] < 100).sum())
    top5 = l2.sort_values("n", ascending=False).head(5)["pct"].sum()
    nums["l2_top5_pct"] = float(top5)

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(l2["label_l2_name"], l2["n"],
            color=[root_color[r] for r in l2["label_l1"]], height=0.75)
    ax.set_xscale("log")
    ax.set_xlabel("Number of projects (log scale)")
    fig.suptitle("Level-2 classes, coloured by their level-1 root",
                 x=0.02, ha="left", fontweight="bold", fontsize=12)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ROOT_COLORS]
    ax.legend(handles, [names[r] for r in ROOT_ORDER], loc="lower right",
              frameon=False, fontsize=9)
    save(fig, out, "fig_classes_l2.png")

    l1 = df["label_l1"].value_counts()          # sorted by size
    l1_pct = 100 * l1 / l1.sum()
    nums["l1_dist"] = {names[k]: [int(l1[k]), round(float(l1_pct[k]), 1)]
                       for k in l1.index}
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh([names[r] for r in l1.index][::-1], l1.values[::-1],
            color=[root_color[r] for r in l1.index][::-1], height=0.7)
    for i, (v, p) in enumerate(zip(l1.values[::-1], l1_pct.values[::-1])):
        ax.text(v, i, f"  {v:,} ({p:.1f}%)", va="center", color=INK2, fontsize=9)
    ax.set_xlim(0, l1.max() * 1.3)
    ax.set_xlabel("Number of projects")
    ax.set_title("Level-1 classes")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_classes_l1.png")

    # ------------------------------------------------------------------
    # 3. Majority-class baseline (fitted on train, measured on test)
    # ------------------------------------------------------------------
    test = df[df["split"] == "test"]
    train = df[df["split"] == "train"]
    nums["baseline"] = {}
    for lvl in ["l2", "l1"]:
        y_te = test[f"label_{lvl}"]
        majority = train[f"label_{lvl}"].mode()[0]
        y_hat = np.full(len(y_te), majority)
        nums["baseline"][lvl] = {
            "majority_class": names[int(majority)],
            "accuracy": float(accuracy_score(y_te, y_hat)),
            "macro_f1": float(f1_score(y_te, y_hat, average="macro",
                                       zero_division=0)),
        }

    # ------------------------------------------------------------------
    # 4. Label ambiguity (the "ceiling" of Section 3)
    # ------------------------------------------------------------------
    codes = df["projectID"].map(
        dict(zip(projects["projectID"],
                 projects["euroSciVocCode"].apply(parse_codes))))

    def ambiguity(level_idx):
        unamb, changed = 0, 0
        for cs in codes:
            anc = [code2path[c][level_idx] for c in cs
                   if c in code2path and len(code2path[c]) >= 2]
            if len(set(anc)) == 1:
                unamb += 1
            counts = Counter(anc)
            top = max(counts.values())
            # majority rule, ties broken by first appearance
            maj = next(a for a in anc if counts[a] == top)
            changed += maj != anc[0]
        return 100 * unamb / len(codes), 100 * changed / len(codes)

    nums["ambiguity"] = {}
    for lvl, idx in [("l2", 1), ("l1", 0)]:
        u, c = ambiguity(idx)
        nums["ambiguity"][lvl] = {"unambiguous_pct": u, "majority_changes_pct": c}

    n_l2 = df["n_l2"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(n_l2.index.astype(str), n_l2.values, color=BLUE, width=0.7)
    for x, v in zip(n_l2.index.astype(str), n_l2.values):
        p = 100 * v / n_l2.sum()
        ax.text(x, v, f"{p:.0f}%" if p >= 1 else "<1%", ha="center",
                va="bottom", color=INK2, fontsize=9)
    ax.set_xlabel("Distinct level-2 categories in the same project")
    ax.set_ylabel("Projects")
    ax.set_title("How many level-2 areas each project touches")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig_ambiguity.png")

    # ------------------------------------------------------------------
    # 5. Basic statistics: summary length, year, country
    # ------------------------------------------------------------------
    w = df["summary_words"]
    nums["summary_words"] = {k: float(v) for k, v in w.describe().items()}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.hist(w.clip(upper=600), bins=60, color=BLUE)
    ax.axvline(w.median(), color=INK2, lw=1, ls="--")
    ax.text(w.median(), ax.get_ylim()[1] * 0.95,
            f"  median = {w.median():.0f} words", color=INK2, fontsize=9)
    ax.set_xlabel("Words per summary")
    ax.set_ylabel("Projects")
    ax.set_title("Summary length")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig_summary_length.png")

    yr = df["start_year"].dropna().astype(int).value_counts().sort_index()
    nums["per_year"] = {int(k): int(v) for k, v in yr.items()}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(yr.index.astype(str), yr.values, color=BLUE, width=0.7)
    ax.set_xlabel("Start year")
    ax.set_ylabel("Projects")
    ax.set_title("Projects per start year")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig_projects_per_year.png")

    ctry = df["coordinatorCountry"].value_counts()
    nums["n_coord_countries"] = int(len(ctry))
    nums["top_countries"] = {k: int(v) for k, v in ctry.head(5).items()}
    top = ctry.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(top.index, top.values, color=BLUE, height=0.7)
    ax.set_xlabel("Projects coordinated")
    ax.set_title("Top 20 coordinating countries")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_projects_per_country.png")

    # ------------------------------------------------------------------
    # 6. Preliminary text analysis (training split only)
    # ------------------------------------------------------------------
    token_pattern = r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b"   # words of >= 3 letters
    cv = CountVectorizer(lowercase=True, stop_words="english",
                         token_pattern=token_pattern, min_df=5)
    X = cv.fit_transform(train["summary"])
    vocab = np.array(cv.get_feature_names_out())
    freq = np.asarray(X.sum(axis=0)).ravel()
    docfreq = np.asarray((X > 0).sum(axis=0)).ravel() / X.shape[0]
    order = np.argsort(-freq)[:25]
    nums["top_terms"] = [[vocab[i], int(freq[i]), round(100 * docfreq[i], 1)]
                         for i in order]
    nums["vocab_size_min5"] = int(len(vocab))
    nums["terms_df_gt50pct"] = vocab[docfreq > 0.5].tolist()

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.barh(vocab[order][::-1], freq[order][::-1], color=BLUE, height=0.7)
    ax.set_xlabel("Occurrences in the training summaries")
    ax.set_title("Most frequent terms (English stopwords removed)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_top_terms.png")

    # Distinctive terms per level-1 class: highest mean TF-IDF in the class,
    # with max_df=0.5 so the corpus boilerplate ("project", "research") drops out.
    tv = TfidfVectorizer(lowercase=True, stop_words="english",
                         token_pattern=token_pattern, min_df=5, max_df=0.5,
                         sublinear_tf=True)
    T = tv.fit_transform(train["summary"])
    tvocab = np.array(tv.get_feature_names_out())
    distinct = {}
    for r in ROOT_ORDER:
        mask = (train["label_l1"] == r).values
        mean_in = np.asarray(T[mask].mean(axis=0)).ravel()
        mean_out = np.asarray(T[~mask].mean(axis=0)).ravel()
        score = mean_in - mean_out
        distinct[names[r]] = tvocab[np.argsort(-score)[:10]].tolist()
    nums["distinctive_terms_l1"] = distinct

    # One example title per level-1 class (random, reproducible).
    nums["examples_l1"] = {
        names[r]: train[train["label_l1"] == r]
        .sample(2, random_state=SEED)[["acronym", "title", "label_l2_name"]]
        .values.tolist()
        for r in ROOT_ORDER
    }

    # Word cloud (optional dependency).
    try:
        from wordcloud import WordCloud
        wc = WordCloud(width=1200, height=600, background_color=SURFACE,
                       colormap="Blues", random_state=SEED)
        wc.generate_from_frequencies(dict(zip(vocab, freq)))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        save(fig, out, "fig_wordcloud.png")
    except ImportError:
        print("wordcloud not installed: skipping fig_wordcloud.png "
              "(pip install wordcloud)")

    with open(out / "eda_numbers.json", "w") as f:
        json.dump(nums, f, indent=2, default=str)
    print(json.dumps(nums, indent=2, default=str))


if __name__ == "__main__":
    main()
