"""
Phase 2 - Contextual embeddings from a frozen Transformer encoder (bert-base-uncased).

The encoder is used only as a feature extractor: its weights are never updated.
Each abstract (raw text, no preprocessing) is tokenized, truncated to 512
tokens, passed through BERT, and the token vectors of the last layer are turned
into one vector per document with two poolings:
    mean: average of the real tokens (padding excluded with the attention mask)
    max:  maximum of each dimension over the real tokens
The pooling is chosen later on validation (pooling_bert.py).

Needs a GPU in practice (about 15 minutes on a Colab T4; hours on a CPU).

Outputs (in <out-dir>):
    bert_mean_{train,val,test}.npy, bert_max_{train,val,test}.npy   (N x 768, float32)
    bert_{train,val,test}_ids.csv                                    projectID of each row

Usage:
    python src/rep_contextual_bert.py --data-dir data
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "bert-base-uncased"
MAX_LEN = 512
SPLITS = ["train", "val", "test"]


@torch.no_grad()
def embed(texts, tok, model, dev, bs=32, max_len=MAX_LEN, with_cls=False):
    """Mean and max pooling of the last hidden layer, one row per text.
    With with_cls=True it also returns the vector of the first token ([CLS] in
    BERT-like models, <s> in RoBERTa), used by the extension."""
    order = np.argsort([len(t) for t in texts])      # similar lengths together: less padding
    mean = np.zeros((len(texts), model.config.hidden_size), np.float32)
    mx = np.zeros_like(mean)
    cls = np.zeros_like(mean)
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(dev)
        h = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        mean[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
        mx[idx] = h.masked_fill(m == 0, -1e9).max(1).values.cpu().numpy()
        cls[idx] = h[:, 0, :].cpu().numpy()
    return (mean, mx, cls) if with_cls else (mean, mx)


def load_table(data_dir, splits_dir):
    """projectID, split and summary, in the order of splits.csv."""
    splits = pd.read_csv(Path(splits_dir) / "splits.csv")
    lab = pd.read_csv(Path(data_dir) / "processed" / "projects_labeled.csv",
                      usecols=["projectID", "summary"])
    df = splits.merge(lab, on="projectID", how="left")
    assert df["summary"].notna().all(), "Some projects have no summary"
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--out-dir", default="features", type=Path)
    ap.add_argument("--test-n", default=None, type=int,
                    help="only the first N projects of each split (quick check)")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(dev).eval()
    if dev == "cuda":
        model.half()

    df = load_table(args.data_dir, args.splits_dir)
    print("Model:", MODEL, "| device:", dev, "| projects:", len(df))
    for s in SPLITS:
        sub = df[df["split"] == s]
        if args.test_n:
            sub = sub.head(args.test_n)
        mean, mx = embed(sub["summary"].tolist(), tok, model, dev)
        assert not np.isnan(mean).any() and not np.isnan(mx).any()
        np.save(args.out_dir / f"bert_mean_{s}.npy", mean)
        np.save(args.out_dir / f"bert_max_{s}.npy", mx)
        sub[["projectID"]].to_csv(args.out_dir / f"bert_{s}_ids.csv", index=False)
        print(s, mean.shape)


if __name__ == "__main__":
    main()
