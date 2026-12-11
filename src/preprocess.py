"""
Phase 2 - Text preprocessing for the sparse representation (TF-IDF).

Follows the pipeline of the course slides (Text Vectorization I, slides 11-18):
    tokenization -> homogenization (lemmatization, lowercasing) -> cleaning
    (non-alphabetic tokens, stopwords, non-content words)

Removing very rare and very common terms (the last cleaning step) is NOT done
here: it depends on document frequencies, which must be computed on the
training split only. It is done by TfidfVectorizer in rep_tfidf.py.

spaCy is a pretrained tool that does not learn anything from our data, so it
can be applied to every project (train, validation and test) at once.

Output:
    <data-dir>/processed/lemmas.csv   projectID, lemmas (space-separated)

Usage:
    python -m spacy download en_core_web_md      # once
    python src/preprocess.py --data-dir data
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import spacy

SPACY_MODEL = "en_core_web_md"
# Keep only content words (course slide 18): nouns, verbs, adjectives, proper nouns.
VALID_POS = {"NOUN", "VERB", "ADJ", "PROPN"}
MIN_LEN = 3          # drop tokens of one or two letters ("et", "al", "eu")


def make_pipeline():
    # The parser and the named-entity recogniser are not needed for lemmas and
    # POS tags; disabling them makes the pipeline several times faster.
    return spacy.load(SPACY_MODEL, disable=["parser", "ner"])


def preprocess(texts, nlp, batch_size=256, n_process=1):
    """Yields, for each text, the list of its cleaned lemmas."""
    for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
        yield [
            tk.lemma_.lower() for tk in doc
            if tk.is_alpha                 # only alphabetic tokens
            and tk.pos_ in VALID_POS       # only content words
            and not tk.is_stop             # generic English stopwords
            and len(tk) >= MIN_LEN
        ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--n-process", default=1, type=int,
                    help="parallel processes for spaCy (e.g. 4)")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.data_dir / "processed" / "projects_labeled.csv",
                     usecols=["projectID", "summary"])
    nlp = make_pipeline()

    t0 = time.time()
    lemmas = list(preprocess(df["summary"].tolist(), nlp,
                             n_process=args.n_process))
    print(f"Processed {len(df)} abstracts in {time.time() - t0:.0f} s")

    out = pd.DataFrame({"projectID": df["projectID"],
                        "lemmas": [" ".join(l) for l in lemmas]})
    out.to_csv(args.data_dir / "processed" / "lemmas.csv", index=False)

    n = out["lemmas"].str.split().str.len()
    print(f"Lemmas per abstract: median {n.median():.0f}, "
          f"min {n.min()}, max {n.max()}; empty: {(n == 0).sum()}")


if __name__ == "__main__":
    main()
