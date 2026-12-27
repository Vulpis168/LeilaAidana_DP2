"""
dlc_lib.py  --  Shared code for DLC Assignment 2 (Operation Night Shift).

Why this file exists
--------------------
Both the notebooks (training) and predict.py (scoring at the defence)
need the *same* model classes and the *same* encoding rules. If the
encoder in predict.py differed from the one used in training by even
one character, every score would be wrong. Putting the shared pieces
here guarantees they stay identical.

What lives here:
  * normalise_url / build_char_vocab / encode_url   -> Part 1 (URLs)
  * CharCNN                                          -> Part 1 model
  * build_event_vocab / encode_seq                   -> Part 2 (logs)
  * LogRNN                                            -> Part 2 model

The training loop, metrics and plots stay in the notebooks on purpose,
so they are visible for the Appendix A screenshots and easy to defend.
"""

import re
from collections import Counter

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# =====================================================================
# Part 1 -- URL text handling
# =====================================================================

def normalise_url(u: str) -> str:
    """Lower-case a URL and strip the surface 'format' features:
    the scheme (http:// or https://), a leading 'www.' and a trailing '/'.

    Used by the 1.2 format check: if the baseline's score collapses after
    this, the model was leaning on those surface features (a shortcut).
    """
    u = str(u).strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    u = u.rstrip("/")
    return u


def build_char_vocab(urls, min_count: int = 1) -> dict:
    """Build a character -> index map from the TRAIN URLs only.

    Index 0 is reserved for padding and index 1 for unknown characters
    (any character seen at scoring time that was not in train). Real
    characters are numbered from 2 upwards.
    """
    counts = Counter()
    for u in urls:
        counts.update(str(u))
    vocab = {"<pad>": 0, "<unk>": 1}
    for ch, n in counts.items():
        if n >= min_count:
            vocab[ch] = len(vocab)
    return vocab


def encode_url(u: str, vocab: dict, L: int) -> list:
    """Turn one URL into a fixed-length list of L integer indices.

    Characters past position L are dropped (truncation); shorter URLs
    are right-padded with 0. Unknown characters map to 1.
    """
    idx = [vocab.get(ch, 1) for ch in str(u)[:L]]
    if len(idx) < L:
        idx = idx + [0] * (L - len(idx))
    return idx


class CharCNN(nn.Module):
    """Character-level CNN for phishing-URL detection.

    Embedding(V, 32) -> Conv1d(k=5, 128 filters) -> ReLU
      -> global max pool over time -> dropout -> Linear -> 1 logit.

    The convolution with kernel size 5 reads every window of 5 adjacent
    characters; a filter learns to react to a short pattern (e.g. "//bit"
    or "-log"). Global max pooling keeps, for each filter, the strongest
    response anywhere in the URL, so the position of the pattern does not
    matter -- only whether it appears.
    """

    def __init__(self, vocab_size: int, emb_dim: int = 32,
                 n_filters: int = 128, kernel_size: int = 5,
                 dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, n_filters, kernel_size)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):                 # x: (B, L) long
        e = self.emb(x)                   # (B, L, emb)
        e = e.transpose(1, 2)             # (B, emb, L)  Conv1d wants channels first
        c = torch.relu(self.conv(e))      # (B, filters, L-k+1)
        p = torch.max(c, dim=2).values    # (B, filters)  global max pool
        p = self.drop(p)
        return self.fc(p).squeeze(1)      # (B,) raw logits


# =====================================================================
# Part 2 -- log sequence handling
# =====================================================================

def build_event_vocab(seqs, min_count: int = 1) -> dict:
    """Build an event-ID -> index map from the TRAIN sequences only.
    Index 0 = padding, 1 = unknown event ID."""
    counts = Counter()
    for s in seqs:
        counts.update(s)
    vocab = {"<pad>": 0, "<unk>": 1}
    for ev, n in counts.items():
        if n >= min_count:
            vocab[ev] = len(vocab)
    return vocab


def encode_seq(seq, vocab: dict, L: int):
    """Encode one event sequence to L indices (first-L truncation + pad).

    Returns (indices, true_length). true_length is the number of real
    (non-pad) steps, capped at L and floored at 1; pack_padded_sequence
    needs it so the RNN ignores the padding.
    """
    idx = [vocab.get(e, 1) for e in list(seq)[:L]]
    true_len = max(1, len(idx))
    if len(idx) < L:
        idx = idx + [0] * (L - len(idx))
    return idx, true_len


class LogRNN(nn.Module):
    """LSTM (or GRU) over a block's event sequence.

    Embedding(E, 16) -> LSTM/GRU(64) with pack_padded_sequence
      -> last hidden state -> Linear -> 1 logit.

    pack_padded_sequence tells the RNN the true length of every sequence
    so it steps only over real events and never reads the zero padding;
    the hidden state we classify is therefore the state after the last
    *real* event, not after a run of padding.
    """

    def __init__(self, vocab_size: int, emb_dim: int = 16,
                 hidden: int = 64, cell: str = "lstm"):
        super().__init__()
        self.cell = cell.lower()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        rnn_cls = nn.LSTM if self.cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(emb_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, lengths):        # x: (B, L), lengths: (B,)
        e = self.emb(x)                   # (B, L, emb)
        packed = pack_padded_sequence(
            e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if self.cell == "lstm":
            h = h[0]                      # LSTM returns (h_n, c_n); keep h_n
        last = h[-1]                      # (B, hidden) last layer's hidden state
        return self.fc(last).squeeze(1)   # (B,) raw logits
