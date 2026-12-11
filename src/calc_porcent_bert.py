"""
How many abstracts exceed the 512-token limit of BERT (bert-base-uncased tokenizer,
special tokens included). Only the tokenizer is needed, no GPU.

Output: <results-dir>/bert_token_lengths.json

Usage:
    python src/calc_porcent_bert.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

MODEL = "bert-base-uncased"
MAX_LEN = 512


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--results-dir", default="results/bert", type=Path)
    args = ap.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    texts = pd.read_csv(args.data_dir / "processed" / "projects_labeled.csv")["summary"].tolist()
    lens = []
    for i in range(0, len(texts), 512):
        enc = tok(texts[i:i + 512], truncation=False, add_special_tokens=True)
        lens.extend(len(ids) for ids in enc["input_ids"])
    lens = np.array(lens)

    out = {"model": MODEL, "n_abstracts": int(len(lens)), "median": float(np.median(lens)),
           "p95": float(np.percentile(lens, 95)), "max": int(lens.max()),
           "over_512": int((lens > MAX_LEN).sum()), "over_512_pct": float(100 * (lens > MAX_LEN).mean())}
    json.dump(out, open(args.results_dir / "bert_token_lengths.json", "w"), indent=2)
    print(f"Abstracts: {out['n_abstracts']} | median {out['median']:.0f} | p95 {out['p95']:.0f} | "
          f"max {out['max']} | >512 tokens: {out['over_512']} ({out['over_512_pct']:.2f}%)")
    return out


if __name__ == "__main__":
    main()
