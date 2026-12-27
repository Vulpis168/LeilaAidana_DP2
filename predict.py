"""
predict.py  --  Score new URLs or new log blocks with the trained detectors.

This is the "handover tool" from Part 3. At the defence the instructor
gives new inputs and you run this live.

Usage
-----
URL detector:
    python predict.py --input new_urls.csv   --model models/cnn_url.pt  --output outputs/scored_urls.csv
Log detector:
    python predict.py --input new_blocks.csv  --model models/rnn_log.pt  --output outputs/scored_blocks.csv

Input format
------------
A CSV with EITHER:
  * a column named 'url'    -> the URL detector is used, or
  * a column named 'events' -> the log detector is used
    (events are the space-separated event IDs of one block, e.g. "E5 E22 E5 E11").
Any other columns are kept unchanged in the output.

Output
------
The same rows plus two new columns:
  * score  : model probability in [0, 1]
  * alert  : 1 if score >= saved validation threshold, else 0

The threshold, vocabulary, sequence length L and model hyper-parameters
all live inside the .pt checkpoint, so scoring here is identical to the
notebook that trained the model.
"""

import argparse

import pandas as pd
import torch

from dlc_lib import CharCNN, LogRNN, encode_url, encode_seq


def load_checkpoint(path: str) -> dict:
    # weights_only=False because the checkpoint also stores the vocab
    # (a plain Python dict) and config alongside the tensor weights.
    return torch.load(path, map_location="cpu", weights_only=False)


def score_urls(df: pd.DataFrame, ckpt: dict) -> pd.DataFrame:
    vocab, L, thr = ckpt["vocab"], ckpt["L"], ckpt["threshold"]
    cfg = ckpt["config"]
    model = CharCNN(vocab_size=len(vocab), **cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    X = torch.tensor([encode_url(u, vocab, L) for u in df["url"]],
                     dtype=torch.long)
    with torch.no_grad():
        probs = torch.sigmoid(model(X)).numpy()

    out = df.copy()
    out["score"] = probs
    out["alert"] = (probs >= thr).astype(int)
    return out


def score_logs(df: pd.DataFrame, ckpt: dict) -> pd.DataFrame:
    vocab, L, thr = ckpt["vocab"], ckpt["L"], ckpt["threshold"]
    cfg = ckpt["config"]
    model = LogRNN(vocab_size=len(vocab), **cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    enc = [encode_seq(str(s).split(), vocab, L) for s in df["events"]]
    X = torch.tensor([e[0] for e in enc], dtype=torch.long)
    lengths = torch.tensor([e[1] for e in enc], dtype=torch.long)
    with torch.no_grad():
        probs = torch.sigmoid(model(X, lengths)).numpy()

    out = df.copy()
    out["score"] = probs
    out["alert"] = (probs >= thr).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser(description="Score URLs or log blocks.")
    ap.add_argument("--input", required=True, help="input CSV")
    ap.add_argument("--model", required=True, help="checkpoint .pt")
    ap.add_argument("--output", required=True, help="output CSV")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    ckpt = load_checkpoint(args.model)

    # Decide the task from the checkpoint first, then sanity-check the columns.
    task = ckpt.get("task")
    if task == "url" or (task is None and "url" in df.columns):
        if "url" not in df.columns:
            raise SystemExit("URL model needs a 'url' column in the input CSV.")
        out = score_urls(df, ckpt)
    elif task == "log" or (task is None and "events" in df.columns):
        if "events" not in df.columns:
            raise SystemExit("Log model needs an 'events' column in the input CSV.")
        out = score_logs(df, ckpt)
    else:
        raise SystemExit("Could not match the model to the input columns "
                         "(need a 'url' or 'events' column).")

    out.to_csv(args.output, index=False)
    n_alert = int(out["alert"].sum())
    print(f"Scored {len(out)} rows -> {args.output}  "
          f"({n_alert} alerts, threshold={ckpt['threshold']:.3f})")
    # Show the first rows so the defence screenshot has something to point at.
    cols = [c for c in out.columns if c in ("url", "events", "score", "alert")]
    print(out[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
